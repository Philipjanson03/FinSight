"""
eval_tokenizer_compression.py  (READ-ONLY evaluator)
----------------------------------------------------
Measures compression (chars/token, higher = better) of the locked custom
tokenizer `finsight_tokenizer.json` versus GPT-2 tiktoken, per language.

This script NEVER writes a tokenizer file — it only loads and measures. It is
the counterpart to train_finsight_tokenizer.py (which builds the tokenizer).

It reports two things per language:
  1. Fixed sample sentences (EN + FA financial) — quick, deterministic.
  2. Real-corpus samples read straight from disk (SEC text for EN; Naab + CODAL
     for FA) — the numbers that matter, on held-out prose. Falls back to the
     fixed samples if a corpus path is missing.

Expected (pre-CODAL build): FA ≈ 3.95 vs GPT-2 0.88 ; EN ≈ 4.41 vs GPT-2 4.77.

    python eval_tokenizer_compression.py
"""
import os, glob, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from tokenizers import Tokenizer

TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "finsight_tokenizer.json")
DATA_ROOT = r"C:\training_data"
SAMPLE_CHARS = 300_000   # cap per corpus so the eval stays fast

# ----------------------------------------------------------------------
# Load tokenizers (read-only)
# ----------------------------------------------------------------------
new = Tokenizer.from_file(TOKENIZER_PATH)
print(f"loaded  {TOKENIZER_PATH}")
print(f"  vocab_size          = {new.get_vocab_size()}")
print(f"  <|endoftext|> id    = {new.token_to_id('<|endoftext|>')}")

try:
    import tiktoken
    gpt2 = tiktoken.get_encoding("gpt2")
except ImportError:
    gpt2 = None
    print("(tiktoken not installed — GPT-2 comparison column will be blank)")


def chars_per_token(text: str):
    """(new c/t, gpt2 c/t) for one blob of text. Higher = better compression."""
    n = len(text)
    if n == 0:
        return (0.0, 0.0)
    new_n = len(new.encode(text).ids)
    new_ct = n / new_n if new_n else 0.0
    if gpt2 is not None:
        g_n = len(gpt2.encode(text))
        g_ct = n / g_n if g_n else 0.0
    else:
        g_ct = 0.0
    return (new_ct, g_ct)


# ----------------------------------------------------------------------
# 1. Fixed sample sentences
# ----------------------------------------------------------------------
FIXED = {
    "EN financial": "The company reported Q3 revenue of $4,235.67 million, up 12.4% YoY.",
    "FA financial": "درآمد شرکت در سه‌ماهه سوم به ۴٬۲۳۵ میلیارد تومان رسید که ۱۲ درصد رشد داشت.",
}
print("\n--- fixed samples (chars/token, higher = better) ---")
print(f"{'sample':16s}  {'new':>6s}  {'gpt2':>6s}")
for name, txt in FIXED.items():
    ct_new, ct_gpt2 = chars_per_token(txt)
    print(f"{name:16s}  {ct_new:6.2f}  {ct_gpt2:6.2f}")


# ----------------------------------------------------------------------
# 2. Real-corpus samples (read straight from disk, no datasets lib needed)
# ----------------------------------------------------------------------
def read_txt_sample(folder: str, cap: int = SAMPLE_CHARS) -> str:
    buf = []
    total = 0
    for fp in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    buf.append(line)
                    total += len(line)
                    if total >= cap:
                        return "\n".join(buf)
        except OSError:
            continue
    return "\n".join(buf)


def read_sec_sample(cap: int = SAMPLE_CHARS) -> str:
    files = sorted(glob.glob(os.path.join(DATA_ROOT, "SEC", "*.parquet")))
    if not files:
        return ""
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(files[0])
        buf, total = [], 0
        for b in pf.iter_batches(batch_size=8, columns=["text"]):
            for t in b.column("text").to_pylist():
                if t:
                    buf.append(str(t))
                    total += len(str(t))
                    if total >= cap:
                        return "\n".join(buf)
        return "\n".join(buf)
    except Exception as e:
        print(f"  [SEC sample skipped: {type(e).__name__}: {e}]")
        return ""


corpora = {
    "EN  (SEC)":        ("en", read_sec_sample()),
    "FA  (Naab)":       ("fa", read_txt_sample(os.path.join(DATA_ROOT, r"finsight\persian\Naab\Train"))),
    "FA  (CODAL)":      ("fa", read_txt_sample(os.path.join(DATA_ROOT, r"finsight\persian\codal"))),
}

print("\n--- real corpus (chars/token, higher = better) ---")
print(f"{'corpus':14s}  {'chars':>9s}  {'new c/t':>8s}  {'gpt2 c/t':>9s}  {'x vs gpt2':>9s}")
for name, (lang, text) in corpora.items():
    if not text:
        print(f"{name:14s}  {'—':>9s}  (corpus path not found — skipped)")
        continue
    ct_new, ct_gpt2 = chars_per_token(text)
    ratio = (ct_new / ct_gpt2) if ct_gpt2 else 0.0
    print(f"{name:14s}  {len(text):9,d}  {ct_new:8.2f}  {ct_gpt2:9.2f}  {ratio:8.2f}x")

print("\n(reference: FA ≈ 3.95 vs gpt2 0.88 ; EN ≈ 4.41 vs gpt2 4.77)")
