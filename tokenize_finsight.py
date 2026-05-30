"""
FinSight Tokenizer - Phase 1 (Financial) + Phase 3 (Persian)
Reads raw datasets, tokenizes with tiktoken GPT-2 BPE, writes .npy shards.
Run on laptop CPU overnight. Upload shards to server.
"""
import numpy as np
import tiktoken
from pathlib import Path
import pyarrow.parquet as pq
from datasets import load_from_disk

# ---------------- CONFIG ----------------
TOKENIZER_BATCH = 128       # batch size for HF-disk / txt readers
PARQUET_BATCH = 4           # FIX B: small batch for SEC parquet (huge 50k+ word docs)
SHARD_SIZE = 50_000_000     # 50M tokens per shard
EOT = 50256                 # GPT-2 end-of-text token

DATA_ROOT = Path(r"C:\training_data")
OUT_ROOT = Path(r"C:\training_data\finsight\tokens")

enc = tiktoken.get_encoding("gpt2")

# ---------------- DATASET REGISTRY ----------------
DATASETS = {
    "sujet_finance": {
        "path": DATA_ROOT / "finsight" / "financial" / "sujet_finance",
        "format": "hf_disk",
        "text_field": "inputs_combined",   # FIX A: was "sujet_combined" (user_prompt was null)
        "phase": 1,
    },
    "finance_alpaca": {
        "path": DATA_ROOT / "finsight" / "financial" / "finance_alpaca",
        "format": "hf_disk",
        "text_field": "text",
        "phase": 1,
    },
    "financial_qa_10k": {
        "path": DATA_ROOT / "finsight" / "financial" / "financial_qa_10k",
        "format": "hf_disk",
        "text_field": "qa_combined",
        "phase": 1,
    },
    "financial_phrasebank": {
        "path": DATA_ROOT / "finsight" / "financial" / "financial_phrasebank",
        "format": "hf_disk",
        "text_field": "text",
        "phase": 1,
    },
    "sec": {
        "path": DATA_ROOT / "SEC",
        "format": "parquet_dir",
        "text_field": "text",
        "phase": 1,
    },
    "naab": {
        "path": DATA_ROOT / "finsight" / "persian" / "Naab" / "Train",
        "format": "txt_dir",
        "text_field": None,
        "phase": 3,
    },
    "parsinlu": {
        "path": DATA_ROOT / "finsight" / "persian" / "parsinlu_en_fa",
        "format": "hf_disk",
        "text_field": "translation_fa",
        "phase": 3,
    },
}

# ---------------- TEXT EXTRACTION ----------------
def extract_text(row, field):
    """Extract text from a dataset row based on the configured field."""
    if field == "inputs_combined":
        # FIX A: Sujet Finance keeps its instruction text in `inputs`, not `user_prompt`.
        # `user_prompt` is null for most rows, which produced 0 tokens.
        parts = [
            str(row.get("inputs", "") or ""),
            str(row.get("answer", "") or ""),
        ]
        return " ".join(p for p in parts if p.strip())

    if field == "qa_combined":
        parts = [
            str(row.get("question", "") or ""),
            str(row.get("context", "") or ""),
            str(row.get("answer", "") or ""),
        ]
        return " ".join(p for p in parts if p.strip())

    if field == "translation_fa":
        t = row.get("translation", {})
        if isinstance(t, dict):
            return str(t.get("fa", "") or "")
        return ""

    # Default: single text field
    return str(row.get(field, "") or "")


# ---------------- WRITER ----------------
class ShardWriter:
    def __init__(self, out_dir, phase_name):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.phase_name = phase_name
        self.buffer = []
        self.token_count = 0
        self.shard_idx = 0
        self.total_docs = 0

    def add(self, tokens):
        self.buffer.extend(tokens)
        self.token_count += len(tokens)
        while len(self.buffer) >= SHARD_SIZE:
            self._flush(SHARD_SIZE)

    def _flush(self, n):
        shard = np.array(self.buffer[:n], dtype=np.uint16)
        path = self.out_dir / f"{self.phase_name}_{self.shard_idx:05d}.npy"
        np.save(path, shard)
        print(f"  wrote {path.name} ({len(shard):,} tokens)")
        self.buffer = self.buffer[n:]
        self.shard_idx += 1

    def finalize(self):
        if self.buffer:
            self._flush(len(self.buffer))


# ---------------- TOKENIZE HELPERS ----------------
def tokenize_text(text):
    """Encode text to GPT-2 tokens with EOT appended."""
    if not text or not text.strip():
        return []
    tokens = enc.encode_ordinary(text)
    tokens.append(EOT)
    return tokens


def tokenize_batch(texts):
    """Batch-encode a list of texts."""
    out = []
    encoded = enc.encode_ordinary_batch(texts)
    for tokens in encoded:
        tokens.append(EOT)
        out.extend(tokens)
    return out


def _diagnostic_sample(name, batch):
    """FIX C: print the first extracted text so zero-token datasets are caught early."""
    if batch:
        sample = batch[0]
        print(f"  DIAGNOSTIC [{name}] first sample ({len(sample)} chars): {sample[:200]!r}...")


# ---------------- READERS ----------------
def read_hf_disk(cfg, writer, name):
    ds = load_from_disk(str(cfg["path"]))
    field = cfg["text_field"]
    batch = []
    shown = False
    for row in ds:
        text = extract_text(row, field)
        if text.strip():
            batch.append(text)
        if len(batch) >= TOKENIZER_BATCH:
            if not shown:
                _diagnostic_sample(name, batch)
                shown = True
            writer.add(tokenize_batch(batch))
            writer.total_docs += len(batch)
            batch = []
    if batch:
        if not shown:
            _diagnostic_sample(name, batch)
        writer.add(tokenize_batch(batch))
        writer.total_docs += len(batch)


def read_parquet_dir(cfg, writer, name):
    files = sorted(Path(cfg["path"]).glob("*.parquet"))
    field = cfg["text_field"]
    shown = False
    for pf in files:
        print(f"  reading {pf.name}")
        parquet_file = pq.ParquetFile(pf)
        # FIX B: PARQUET_BATCH (4) instead of TOKENIZER_BATCH (128). SEC filings can be
        # 50k+ words each; batching 128 of them produced ~6.4M tokens per call and hung.
        for batch_tbl in parquet_file.iter_batches(batch_size=PARQUET_BATCH):
            col = batch_tbl.column(field).to_pylist()
            texts = [str(t) for t in col if t and str(t).strip()]
            if texts and not shown:
                _diagnostic_sample(name, texts)
                shown = True
            if texts:
                writer.add(tokenize_batch(texts))
                writer.total_docs += len(texts)


def read_txt_dir(cfg, writer, name):
    files = sorted(Path(cfg["path"]).glob("*.txt"))[:30]  # cap at 30 files
    shown = False
    for tf in files:
        print(f"  reading {tf.name}")
        with open(tf, "r", encoding="utf-8", errors="ignore") as f:
            batch = []
            for line in f:
                if line.strip():
                    batch.append(line.strip())
                if len(batch) >= TOKENIZER_BATCH:
                    if not shown:
                        _diagnostic_sample(name, batch)
                        shown = True
                    writer.add(tokenize_batch(batch))
                    writer.total_docs += len(batch)
                    batch = []
            if batch:
                if not shown:
                    _diagnostic_sample(name, batch)
                    shown = True
                writer.add(tokenize_batch(batch))
                writer.total_docs += len(batch)


# ---------------- MAIN ----------------
def process_dataset(name, cfg):
    phase_name = f"phase{cfg['phase']}_{'financial' if cfg['phase'] == 1 else 'persian'}"
    out_dir = OUT_ROOT / phase_name
    writer = ShardWriter(out_dir, name)
    print(f"\n[{name}] phase {cfg['phase']} -> {out_dir}")

    fmt = cfg["format"]
    if fmt == "hf_disk":
        read_hf_disk(cfg, writer, name)
    elif fmt == "parquet_dir":
        read_parquet_dir(cfg, writer, name)
    elif fmt == "txt_dir":
        read_txt_dir(cfg, writer, name)

    writer.finalize()
    print(f"  [{name}] done: {writer.token_count:,} tokens, {writer.total_docs:,} docs")


def main():
    print("FinSight Tokenizer starting...")
    print(f"Output root: {OUT_ROOT}")
    for name, cfg in DATASETS.items():
        process_dataset(name, cfg)
    print("\nAll datasets tokenized.")


if __name__ == "__main__":
    main()
