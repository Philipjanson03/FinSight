"""
FinSight Tokenizer  —  Phase 1 (Financial) + Phase 3 (Persian)
===============================================================
Reads raw datasets, tokenizes with the custom 64K byte-level BPE tokenizer
(finsight_tokenizer.json), writes .npy shards.

Run on laptop CPU overnight:
    python tokenize_finsight.py

Resume: safe to Ctrl+C and re-run at any time.
  - Completed datasets are skipped (each gets a .done marker file).
  - Naab is tracked file-by-file inside naab_progress.txt.
  - Already-written .npy shards are never overwritten.

Upload shards (not raw data) to cloud, then download on the training server:
    Phase 1  →  C:\\training_data\\finsight\\tokens\\phase1_financial\\  (~19 GB, 201 shards as built)
    Phase 3  →  C:\\training_data\\finsight\\tokens\\phase3_persian\\    (~76 GB, 817 shards as built)

Disk: the full run writes ~95 GiB of shards. The pre-flight check verifies
every dataset path and the free-space budget before any work starts, and the
whole console output is mirrored to tokens\\tokenize_run.log.
"""

import gc
import shutil
import sys
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
from tokenizers import Tokenizer

# Windows consoles often default to cp1252, which cannot print ✓ / ↩ / → and
# would crash the run at the first status line. Force UTF-8 (harmless elsewhere).
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class _Tee:
    """Mirror stdout to a log file so an unattended overnight run leaves a record."""
    def __init__(self, stream, logfile: Path):
        self._stream = stream
        self._log = open(logfile, "a", encoding="utf-8")

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()

    def flush(self):
        self._stream.flush()
        self._log.flush()

# ── CONFIG ────────────────────────────────────────────────────────────────────

# The tokenizer encodes in batches; 128 docs at a time is safe for 16 GB RAM.
# SEC filings can be 50 000+ words — they get their own smaller batch (FIX B).
HF_BATCH      = 128   # used for HuggingFace Arrow datasets and .txt line batches
PARQUET_BATCH = 4     # FIX B: SEC parquet docs are huge; 128 caused OOM / hangs

SHARD_SIZE = 50_000_000   # tokens per shard  →  ~100 MB on disk per file
VOCAB_CEILING = 64000     # every token id must be < this (and < uint16 ceiling 65536)

# Disk budget (as built 2026-06: 201 + 817 = 1018 shards ≈ 95 GiB total).
EXPECTED_SHARDS = 1018
SHARD_BYTES_EST = 100 * 1024 * 1024   # ~100 MiB per 50M-token uint16 shard

DATA_ROOT = Path(r"C:\training_data")
OUT_ROOT  = Path(r"C:\training_data\finsight\tokens")

# Load the custom 64K byte-level BPE tokenizer once (Rust-backed, fast).
# The EOT id is NEVER hardcoded — a past bug hardcoded 50256 and corrupted every
# document boundary once the vocab changed. Load it at runtime and assert it exists.
_TOKENIZER_PATH = Path(__file__).with_name("finsight_tokenizer.json")
enc = Tokenizer.from_file(str(_TOKENIZER_PATH))
EOT = enc.token_to_id("<|endoftext|>")
assert EOT is not None, f"<|endoftext|> missing from {_TOKENIZER_PATH}"
_VOCAB = enc.get_vocab_size()
assert _VOCAB <= VOCAB_CEILING, (
    f"tokenizer vocab {_VOCAB} exceeds uint16-safe ceiling {VOCAB_CEILING}")

# ── DATASET REGISTRY ─────────────────────────────────────────────────────────
# Each entry describes one dataset: where it lives, how to read it,
# which field holds the text, and which training phase it belongs to.

DATASETS = {
    "sujet_finance": {
        "path":   DATA_ROOT / "finsight" / "financial" / "sujet_finance",
        "format": "hf_disk",
        "field":  "inputs_combined",   # FIX A: was "sujet_combined" → user_prompt is null
        "phase":  1,
    },
    "finance_alpaca": {
        "path":   DATA_ROOT / "finsight" / "financial" / "finance_alpaca",
        "format": "hf_disk",
        "field":  "alpaca_combined",   # FIX C: the "text" column is EMPTY for every row;
                                       # real content is instruction + input + output.
        "phase":  1,
    },
    "financial_qa_10k": {
        "path":   DATA_ROOT / "finsight" / "financial" / "financial_qa_10k",
        "format": "hf_disk",
        "field":  "qa_combined",       # question + context + answer joined
        "phase":  1,
    },
    "financial_phrasebank": {
        "path":   DATA_ROOT / "finsight" / "financial" / "financial_phrasebank",
        "format": "hf_disk",
        "field":  "text",
        "phase":  1,
    },
    "sec": {
        "path":   DATA_ROOT / "SEC",
        "format": "parquet_dir",
        "field":  "text",              # columns: filename, id, year, cik, text, ...
        "phase":  1,
    },
    "naab": {
        "path":   DATA_ROOT / "finsight" / "persian" / "Naab" / "Train",
        "format": "txt_dir",
        "field":  None,                # plain text lines, no field lookup needed
        "phase":  3,
        "max_files": 60,               # 60 of 126 files. (The as-built run yielded
                                       # ~40.8B phase-3 tokens / 817 shards — GPT-2 BPE
                                       # byte-explodes Persian far past the old ~16B guess.)
                                       # 30 files satisfied Chinchilla (15.5B threshold) but
                                       # Persian needs more exposure to genuinely shift the
                                       # model's language distribution from English-heavy.
    },
    "parsinlu": {
        "path":   DATA_ROOT / "finsight" / "persian" / "parsinlu_en_fa",
        "format": "hf_disk",
        "field":  "translation_fa",    # translation dict → extract ["fa"] key
        "phase":  3,
    },
    "codal": {
        "path":   DATA_ROOT / "finsight" / "persian" / "codal",
        "format": "txt_files",         # ONE report per .txt file (collect_codal.py output)
        "field":  None,
        "phase":  3,                   # domestic Persian *financial* prose — the very corpus
                                       # the model is for; tiny next to Naab but high value.
    },
}

# ── TEXT EXTRACTION ───────────────────────────────────────────────────────────
# Each special field name maps to its own extraction logic.
# Anything not listed here falls through to a plain dict-key lookup.

def extract_text(row: dict, field: str) -> str:
    """Pull text out of one dataset row."""

    if field == "inputs_combined":
        # FIX A — Sujet Finance
        # The "user_prompt" column is None for most rows.
        # The full instruction text lives in "inputs". Join with the answer.
        parts = [
            str(row.get("inputs", "") or ""),
            str(row.get("answer",  "") or ""),
        ]
        return " ".join(p for p in parts if p.strip())

    if field == "alpaca_combined":
        # FIX C — Finance Alpaca
        # The "text" column is empty; the instruction-tuning content lives in
        # three separate columns. "input" is blank for most rows.
        parts = [
            str(row.get("instruction", "") or ""),
            str(row.get("input",       "") or ""),
            str(row.get("output",      "") or ""),
        ]
        return "\n".join(p for p in parts if p.strip())

    if field == "qa_combined":
        parts = [
            str(row.get("question", "") or ""),
            str(row.get("context",  "") or ""),
            str(row.get("answer",   "") or ""),
        ]
        return " ".join(p for p in parts if p.strip())

    if field == "translation_fa":
        # ParsiNLU stores {"en": "...", "fa": "..."} in one column.
        t = row.get("translation", {})
        return str(t.get("fa", "") or "") if isinstance(t, dict) else ""

    # Default: the field is a plain column name.
    return str(row.get(field, "") or "")


# ── SHARD WRITER ──────────────────────────────────────────────────────────────
# Accumulates tokens in RAM; flushes a .npy file every SHARD_SIZE tokens.
# Naming: phase1_financial_00000.npy, phase1_financial_00001.npy, ...
# The index is determined at construction time by counting existing shards,
# so re-running never overwrites completed shards.

class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str):
        """
        out_dir  – folder to write shards into (created if missing)
        prefix   – filename prefix, e.g. "phase1_financial"
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir     = out_dir
        self.prefix      = prefix
        self.buffer      = []
        self.token_count = 0   # tokens added in this run (does NOT include prior runs)
        self.total_docs  = 0

        # Find the highest existing shard index so we never overwrite.
        existing = sorted(out_dir.glob(f"{prefix}_*.npy"))
        self.shard_idx = len(existing)   # next shard to write
        if existing:
            tokens_on_disk = self.shard_idx * SHARD_SIZE
            print(f"  ↩  resuming — {self.shard_idx} shards already on disk "
                  f"({tokens_on_disk / 1e9:.2f}B tokens)")

    def add(self, tokens: list):
        """Append tokens to the buffer; flush complete shards automatically."""
        self.buffer.extend(tokens)
        self.token_count += len(tokens)
        while len(self.buffer) >= SHARD_SIZE:
            self._flush(SHARD_SIZE)

    def _flush(self, n: int):
        # Refuse to start a write the disk can't hold: stopping cleanly HERE keeps
        # every completed shard and every progress file valid for the next resume.
        free = shutil.disk_usage(self.out_dir.anchor).free
        if free < 2 * SHARD_BYTES_EST:
            raise RuntimeError(
                f"disk nearly full ({free / 2**30:.2f} GiB free) — stopping cleanly. "
                f"Free up space and re-run; completed shards resume automatically.")
        chunk = np.array(self.buffer[:n], dtype=np.uint16)
        # Defense-in-depth: every id must be a valid 64K-vocab token. (The
        # load-time vocab assert already guarantees this; a stray id >= 65536
        # would have raised OverflowError on the uint16 cast above.)
        if chunk.size and int(chunk.max()) >= VOCAB_CEILING:
            raise ValueError(
                f"token id {int(chunk.max())} >= vocab ceiling {VOCAB_CEILING}")
        path  = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.npy"
        np.save(path, chunk)
        print(f"\n  ✓ shard {self.shard_idx:05d}  |  {len(chunk):,} tokens  →  {path.name}")
        self.buffer    = self.buffer[n:]
        self.shard_idx += 1

    def finalize(self):
        """Write whatever remains in the buffer as a partial final shard."""
        if self.buffer:
            self._flush(len(self.buffer))


# ── TOKENISE HELPERS ─────────────────────────────────────────────────────────

def tokenise_batch(texts: list) -> list:
    """
    Encode a list of strings → flat list of int token ids.
    EOT is PREPENDED before every document (per finsight_migration_prompt.md
    Step 3): one EOT separates every adjacent pair of documents in the shard
    stream, and the stream opens with one. The id is loaded at runtime (never
    hardcoded). The tokenizer's own normalizer (NFKC, ك→ک ي→ی, kashida/diacritic
    strip, ZWNJ kept) and digit-isolation pre-tokenizer run inside encode_batch.
    """
    out = []
    for enc_out in enc.encode_batch(texts):
        out.append(EOT)
        out.extend(enc_out.ids)
    return out


def diagnostic(name: str, texts: list):
    """Print the first extracted text so zero-token bugs surface immediately."""
    if texts:
        sample = texts[0]
        preview = sample[:200].replace("\n", " ")
        print(f"\n  [DIAGNOSTIC] {name} — first text ({len(sample)} chars):")
        print(f"  '{preview}...'")


# ── DONE-MARKER HELPERS ───────────────────────────────────────────────────────
# A .done file is written after a dataset finishes.
# On re-run, any dataset that has one is skipped entirely.

def mark_done(out_dir: Path, name: str):
    (out_dir / f"{name}.done").write_text("done")

def is_done(out_dir: Path, name: str) -> bool:
    return (out_dir / f"{name}.done").exists()


# ── READERS ───────────────────────────────────────────────────────────────────

def _process_hf_split(dataset, field: str, writer: ShardWriter, label: str):
    """Tokenise one split of a HuggingFace dataset and feed it to the writer."""
    total   = len(dataset)
    batch   = []
    diag_ok = False

    for row in tqdm(dataset, total=total, desc=f"  {label}", unit="doc"):
        text = extract_text(row, field)
        if text.strip():
            batch.append(text)
        if len(batch) >= HF_BATCH:
            if not diag_ok:
                diagnostic(label, batch)
                diag_ok = True
            writer.add(tokenise_batch(batch))
            writer.total_docs += len(batch)
            batch = []

    if batch:
        if not diag_ok:
            diagnostic(label, batch)
        writer.add(tokenise_batch(batch))
        writer.total_docs += len(batch)


def read_hf_disk(cfg: dict, writer: ShardWriter, name: str):
    """
    HuggingFace Arrow dataset loaded with load_from_disk.

    Handles both single-split datasets (returns a Dataset) and multi-split
    datasets (returns a DatasetDict).  Without this check, iterating a
    DatasetDict yields the split *names* as strings, not rows — so the
    phrasebank validation split and all three parsinlu splits were silently
    dropped in the previous version.
    """
    from datasets import load_from_disk, DatasetDict

    path  = cfg["path"]
    field = cfg["field"]

    if not path.exists():
        print(f"  ⚠  {name}: path not found — {path}  (skipping)")
        return

    ds = load_from_disk(str(path))

    if isinstance(ds, DatasetDict):
        # Multi-split: process every split that was saved (train, validation, test…)
        splits = list(ds.keys())
        print(f"  splits: {splits}")
        for split in splits:
            print(f"  [{split}]  {len(ds[split]):,} rows")
            _process_hf_split(ds[split], field, writer, f"{name}/{split}")
    else:
        # Single split
        print(f"  rows: {len(ds):,}")
        _process_hf_split(ds, field, writer, name)


def read_parquet_dir(cfg: dict, writer: ShardWriter, name: str):
    """Directory of .parquet files (SEC filings)."""
    import pyarrow.parquet as pq

    path  = cfg["path"]
    field = cfg["field"]

    if not path.exists():
        print(f"  ⚠  {name}: path not found — {path}  (skipping)")
        return

    files = sorted(path.glob("*.parquet"))

    # File-level resume: SEC has 32 large files and no .done marker is written
    # until the whole dataset finishes.  Without this, a Ctrl+C mid-dataset
    # would re-read every file on the next run and emit DUPLICATE shards.
    progress_file = writer.out_dir / f"{name}_progress.txt"
    done_files: set = set()
    if progress_file.exists():
        done_files = set(progress_file.read_text(encoding="utf-8").splitlines())
        print(f"  ↩  resuming — {len(done_files)} parquet files already done")

    remaining = [f for f in files if f.name not in done_files]
    print(f"  {len(files)} parquet files ({len(remaining)} remaining)")

    diag_ok = False

    for pfile in tqdm(remaining, desc=f"  {name} files", unit="file"):
        try:
            pf = pq.ParquetFile(pfile)
            # FIX B: small batch size — SEC docs can be 50 000+ words each.
            # Using 128 caused ~6.4M tokens per tokenizer call → hangs / OOM.
            for batch_tbl in pf.iter_batches(batch_size=PARQUET_BATCH):
                texts = [str(t) for t in batch_tbl.column(field).to_pylist()
                         if t and str(t).strip()]
                if texts:
                    if not diag_ok:
                        diagnostic(name, texts)
                        diag_ok = True
                    writer.add(tokenise_batch(texts))
                    writer.total_docs += len(texts)

            # Mark this file done only after it is fully tokenised.
            with open(progress_file, "a", encoding="utf-8") as pf_:
                pf_.write(f"{pfile.name}\n")
        except RuntimeError:
            raise   # disk-full stop from ShardWriter — must abort the run, not "skip the file"
        except Exception as e:
            print(f"\n  ✗  error reading {pfile.name}: {e}  (skipping file)")


def read_txt_dir(cfg: dict, writer: ShardWriter, name: str):
    """
    Large plain-text files (Naab Persian — 126 × 1 GB on disk, capped at `max_files`).
    Streams line-by-line so RAM usage stays flat regardless of file size.
    Tracks progress per-file so a crashed run resumes from the right file.
    """
    base      = cfg["path"]
    max_files = cfg.get("max_files", 30)

    if not base.exists():
        print(f"  ⚠  {name}: path not found — {base}  (skipping)")
        return

    all_files = sorted(base.glob("*.txt"))[:max_files]
    print(f"  {len(all_files)} txt files (capped at {max_files})")

    # File-level resume: which files have already been fully processed?
    progress_file = writer.out_dir / f"{name}_progress.txt"   # = "naab_progress.txt" for naab
    done_files: set = set()
    if progress_file.exists():
        done_files = set(progress_file.read_text(encoding="utf-8").splitlines())
        print(f"  ↩  resuming — {len(done_files)} txt files already done")

    remaining = [f for f in all_files if f.name not in done_files]
    print(f"  {len(remaining)} files to process")

    for tf in tqdm(remaining, desc=f"  {name} files", unit="file"):
        batch   = []
        diag_ok = False
        try:
            with open(tf, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        batch.append(line)
                    if len(batch) >= HF_BATCH:
                        if not diag_ok:
                            diagnostic(tf.name, batch)
                            diag_ok = True
                        writer.add(tokenise_batch(batch))
                        writer.total_docs += len(batch)
                        batch = []
            if batch:
                writer.add(tokenise_batch(batch))
                writer.total_docs += len(batch)

            # Mark this file as done.
            with open(progress_file, "a", encoding="utf-8") as pf_:
                pf_.write(f"{tf.name}\n")

        except RuntimeError:
            raise   # disk-full stop from ShardWriter — must abort the run, not "skip the file"
        except Exception as e:
            print(f"\n  ✗  error on {tf.name}: {e}  (skipping file, will retry next run)")


def read_txt_files(cfg: dict, writer: ShardWriter, name: str):
    """
    Directory of small .txt files, ONE DOCUMENT PER FILE (the CODAL reports
    written by collect_codal.py).  Unlike txt_dir — where every LINE is a
    document — the whole file is a single document, so the EOT boundary matches
    the real report boundary.  Resume is file-level; a file's name is recorded
    in the progress file only AFTER its batch has been handed to the writer.
    """
    base = cfg["path"]

    if not base.exists():
        print(f"  ⚠  {name}: path not found — {base}  (skipping)")
        return

    all_files = sorted(base.glob("*.txt"))
    progress_file = writer.out_dir / f"{name}_progress.txt"
    done_files: set = set()
    if progress_file.exists():
        done_files = set(progress_file.read_text(encoding="utf-8").splitlines())
        print(f"  ↩  resuming — {len(done_files)} files already done")

    remaining = [f for f in all_files if f.name not in done_files]
    print(f"  {len(all_files)} txt files ({len(remaining)} remaining)")

    batch, batch_names, diag_ok = [], [], False

    def _flush_batch():
        nonlocal batch, batch_names, diag_ok
        if batch:
            if not diag_ok:
                diagnostic(name, batch)
                diag_ok = True
            writer.add(tokenise_batch(batch))
            writer.total_docs += len(batch)
        if batch_names:
            with open(progress_file, "a", encoding="utf-8") as pf_:
                pf_.write("".join(f"{n}\n" for n in batch_names))
        batch, batch_names = [], []

    for tf in tqdm(remaining, desc=f"  {name} files", unit="file"):
        try:
            text = tf.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError as e:
            print(f"\n  ✗  error reading {tf.name}: {e}  (skipping file, will retry next run)")
            continue
        if text:
            batch.append(text)
        batch_names.append(tf.name)   # empty files count as done too
        if len(batch) >= HF_BATCH:
            _flush_batch()
    _flush_batch()


# ── MAIN ──────────────────────────────────────────────────────────────────────

def preflight() -> bool:
    """Verify every dataset path and the disk budget BEFORE any work starts.

    Returns False (abort) when a dataset path is missing — running anyway would
    silently skip it. A tight disk is a WARNING only: shards already written
    survive an out-of-space stop, and a re-run resumes where it left off.
    """
    ok = True
    print("  Pre-flight:")
    for name, cfg in DATASETS.items():
        exists = cfg["path"].exists()
        print(f"    [{'ok' if exists else 'MISSING'}] {name:22s} {cfg['path']}")
        if not exists:
            ok = False

    existing = len(list(OUT_ROOT.glob("phase*/*.npy"))) if OUT_ROOT.exists() else 0
    needed   = max(EXPECTED_SHARDS - existing, 0) * SHARD_BYTES_EST
    free     = shutil.disk_usage(OUT_ROOT.anchor).free
    print(f"    shards on disk : {existing} of ~{EXPECTED_SHARDS}")
    print(f"    disk needed    : ~{needed / 2**30:.0f} GiB    free: {free / 2**30:.0f} GiB")
    if free < needed:
        print(f"    ⚠  free space is ~{(needed - free) / 2**30:.0f} GiB SHORT of the estimate.")
        print(f"       The run stops cleanly when the disk fills (completed shards are kept")
        print(f"       and a re-run resumes) — but free more space first for a clean night.")
    if not ok:
        print("\n  ✗  aborting: fix the MISSING dataset paths above and re-run.")
    return ok


def main():
    start = time.time()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, OUT_ROOT / "tokenize_run.log")
    print(f"\n  run started : {time.strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n" + "=" * 60)
    print("  FinSight Tokenizer")
    print("=" * 60)
    print(f"  Output root : {OUT_ROOT}")
    print(f"  Shard size  : {SHARD_SIZE // 1_000_000}M tokens  (~100 MB/shard)")
    print(f"  EOT token   : {EOT}")
    print("  Tip: Ctrl+C is safe — completed datasets won't re-run.\n")

    if not preflight():
        return

    # Group datasets by phase, preserving registry order.  All datasets in a
    # phase share ONE writer so their tokens pack into full 50M shards instead
    # of each dataset finalising its own tiny partial shard (the old behaviour
    # produced undersized shards like 00001=608K, 00002=316K).
    phases: dict = {}
    for name, cfg in DATASETS.items():
        phases.setdefault(cfg["phase"], []).append((name, cfg))

    for phase_num in sorted(phases):
        phase_name = "financial" if phase_num == 1 else "persian"
        out_dir    = OUT_ROOT / f"phase{phase_num}_{phase_name}"
        prefix     = f"phase{phase_num}_{phase_name}"

        print(f"\n{'═' * 60}")
        print(f"  PHASE {phase_num} ({phase_name})  →  {out_dir}")
        print(f"{'═' * 60}")

        # One writer for the whole phase; resumes from existing shards on disk.
        writer = ShardWriter(out_dir, prefix)

        for name, cfg in phases[phase_num]:
            print(f"\n{'─' * 60}")
            print(f"  [{name}]")
            print(f"{'─' * 60}")

            # Dataset-level resume: if this dataset finished before, skip it.
            if is_done(out_dir, name):
                print(f"  ✓  already done — skipping")
                continue

            docs_before = writer.total_docs
            toks_before = writer.token_count

            fmt = cfg["format"]
            if   fmt == "hf_disk":     read_hf_disk(cfg, writer, name)
            elif fmt == "parquet_dir": read_parquet_dir(cfg, writer, name)
            elif fmt == "txt_dir":     read_txt_dir(cfg, writer, name)
            elif fmt == "txt_files":   read_txt_files(cfg, writer, name)

            dtoks = writer.token_count - toks_before
            ddocs = writer.total_docs - docs_before
            print(f"\n  [{name}] done:")
            print(f"    tokens this dataset : {dtoks / 1e6:,.1f}M")
            print(f"    documents processed : {ddocs:,}")

            # Write the .done marker so this dataset is skipped on re-run —
            # but ONLY if it actually produced documents (or a file-level
            # progress marker shows earlier runs already covered it).  The old
            # unconditional mark_done() meant a missing path or a broken
            # 'field' still wrote .done, and the dataset was skipped FOREVER.
            resumed = (
                fmt in ("parquet_dir", "txt_dir", "txt_files")
                and (writer.out_dir / f"{name}_progress.txt").exists()
            )
            if ddocs > 0 or resumed:
                # Its tokens stay in the shared buffer and flush into a full shard.
                mark_done(out_dir, name)
            else:
                print(f"    ⚠  ZERO documents — .done NOT written; "
                      f"check the path/'field' for this dataset and re-run.")

            gc.collect()   # free memory before the next (potentially large) dataset

        # Flush whatever remains in the shared buffer as the final shard.
        writer.finalize()

        elapsed_m = (time.time() - start) / 60
        print(f"\n  PHASE {phase_num} done:")
        print(f"    tokens this run : {writer.token_count / 1e9:.3f}B")
        print(f"    shards on disk  : {writer.shard_idx}")
        print(f"    elapsed         : {elapsed_m:.0f} min")

    total_m = (time.time() - start) / 60
    print("\n" + "=" * 60)
    print(f"  All datasets done in {total_m:.0f} min")
    print(f"  Upload:  C:\\training_data\\finsight\\tokens\\  →  cloud storage")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
