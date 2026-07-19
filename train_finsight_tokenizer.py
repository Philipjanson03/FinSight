"""
train_finsight_tokenizer.py  (final — samples directly from your HF datasets)
-----------------------------------------------------------------------------
Builds a BALANCED English/Persian text stream from your actual datasets and
trains the custom byte-level BPE tokenizer on it. No .txt staging required.

Byte-level BPE + digit isolation + Persian normalization (keeps ZWNJ).
vocab 64k -> stays under uint16 ceiling (65,536), shards keep dtype=uint16.

Sources include SEC parquet (EN financial) AND the CODAL .txt corpus (FA
financial) so the tokenizer sees both financial registers symmetrically. The
raw-.txt branch of iter_text streams Naab and CODAL line-by-line.

Running this OVERWRITES OUTPUT_PATH (finsight_tokenizer.json) — that is the
Pouyan-triggered LOCK rebuild after the full CODAL collection. To validate on a
capped sample without touching the locked file, override via env:
    set FINSIGHT_TOK_OUT=finsight_tokenizer_TMP.json
    set FINSIGHT_TOK_CHARS=5000000
    python train_finsight_tokenizer.py
"""
import os, glob
from tokenizers import Tokenizer, Regex
from tokenizers.models import BPE
from tokenizers import normalizers, pre_tokenizers, decoders, trainers
from datasets import load_dataset, load_from_disk, DatasetDict

# ----------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------
VOCAB_SIZE = 64000
# OUTPUT_PATH defaults to the locked filename; override with FINSIGHT_TOK_OUT
# for a throwaway validation build so the locked tokenizer is never clobbered.
OUTPUT_PATH = os.environ.get("FINSIGHT_TOK_OUT", "finsight_tokenizer.json")
# Chars sampled PER LANGUAGE. Keep EN ~= FA so neither starves the vocab.
# Override with FINSIGHT_TOK_CHARS (e.g. 5_000_000) for a fast validation build.
TARGET_CHARS_PER_LANG = int(os.environ.get("FINSIGHT_TOK_CHARS", 300_000_000))

SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>", "<|pad|>"]

# Each source: real local path (load_from_disk / parquet dir / raw .txt dir),
# the text field(s) to read, and the language bucket. "read": "txt" marks a raw
# .txt directory streamed line-by-line (Naab, CODAL). parsinlu's 'translation'
# column is a {'en','fa'} dict — _field_text pulls the Persian ('fa') side.
SOURCES = [
    # --- English financial ---
    {"name": "sujet_finance",       "path": r"C:\training_data\finsight\financial\sujet_finance",        "fields": ["inputs", "answer"],               "lang": "en"},
    {"name": "finance_alpaca",      "path": r"C:\training_data\finsight\financial\finance_alpaca",       "fields": ["instruction", "input", "output"], "lang": "en"},
    {"name": "financial_qa_10k",    "path": r"C:\training_data\finsight\financial\financial_qa_10k",     "fields": ["question", "context", "answer"],  "lang": "en"},
    {"name": "financial_phrasebank","path": r"C:\training_data\finsight\financial\financial_phrasebank", "fields": ["text"],                           "lang": "en"},
    {"name": "SEC_edgar",           "path": r"C:\training_data\SEC",                                     "fields": ["text"],                           "lang": "en"},
    # --- Persian ---
    {"name": "naab",                "path": r"C:\training_data\finsight\persian\Naab\Train",             "fields": ["text"],    "read": "txt",         "lang": "fa"},
    # parsinlu is a TRANSLATION DatasetDict; the 'translation' column is a
    # {'en','fa'} dict — take ONLY the Persian side so EN doesn't pollute FA.
    {"name": "parsinlu",            "path": r"C:\training_data\finsight\persian\parsinlu_en_fa",         "fields": ["translation"],                    "lang": "fa"},
    # CODAL financial-Persian narrative (one report per .txt) — symmetry with SEC.
    {"name": "codal",               "path": r"C:\training_data\finsight\persian\codal",                  "fields": ["text"],    "read": "txt",         "lang": "fa"},
]

# ----------------------------------------------------------------------
# 1. BALANCED SAMPLING STREAM
# ----------------------------------------------------------------------
def _field_text(v):
    # parsinlu 'translation' -> Persian side; list-valued fields -> joined text.
    if isinstance(v, dict):
        return str(v.get("fa", "") or "")
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v if x)
    return str(v)

def iter_text(src):
    path = src["path"]

    # Raw-.txt branch (Naab, CODAL): stream every *.txt line-by-line so a 1 GB
    # Naab file never has to sit in RAM. Doc boundaries don't matter for vocab
    # training — the trainer only needs a stream of representative text.
    if src.get("read") == "txt":
        for fp in sorted(glob.glob(os.path.join(path, "*.txt"))):
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield line
        return

    pq = glob.glob(os.path.join(path, "*.parquet")) if os.path.isdir(path) else []
    if pq:
        ds = load_dataset("parquet", data_files=sorted(pq), split="train", streaming=True)
    else:
        try:
            ds = load_from_disk(path)
        except Exception:
            ds = load_dataset(path, split="train", streaming=True)
    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    for ex in ds:
        parts = [_field_text(ex[f]) for f in src["fields"] if ex.get(f)]
        parts = [p for p in parts if p.strip()]
        if parts:
            yield "\n".join(parts)

def balanced_corpus():
    by_lang = {}
    for s in SOURCES:
        by_lang.setdefault(s["lang"], []).append(s)
    grand_total = 0
    for lang, srcs in by_lang.items():
        budget_each = TARGET_CHARS_PER_LANG // len(srcs)
        for s in srcs:
            used = 0
            try:
                for txt in iter_text(s):
                    yield txt
                    used += len(txt)
                    if used >= budget_each:
                        break
            except Exception as e:
                print(f"  [SKIP] {s['name']}: {e}")
            grand_total += used
            print(f"  {s['name']:20s} ({lang})  ~{used:,} chars")
    print(f"  TOTAL sampled: ~{grand_total:,} chars")

# ----------------------------------------------------------------------
# 2. NORMALIZER / PRE-TOKENIZER / MODEL
# ----------------------------------------------------------------------
normalizer = normalizers.Sequence([
    normalizers.NFKC(),
    normalizers.Replace("ك", "ک"),                       # Arabic kaf -> Persian
    normalizers.Replace("ي", "ی"),                       # Arabic yeh -> Persian
    normalizers.Replace("ﻻ", "لا"),
    normalizers.Replace("ـ", ""),                   # strip kashida
    normalizers.Replace(Regex("[ً-ْ]"), ""),   # strip harakat
    # ZWNJ (U+200C) intentionally preserved.
])
pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Digits(individual_digits=True),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
])
tokenizer = Tokenizer(BPE(unk_token=None))
tokenizer.normalizer = normalizer
tokenizer.pre_tokenizer = pre_tokenizer
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True,
)

# ----------------------------------------------------------------------
# 3. TRAIN
# ----------------------------------------------------------------------
def main():
    print(f"Building balanced EN/FA stream and training ...")
    print(f"  OUTPUT_PATH           = {OUTPUT_PATH}")
    print(f"  TARGET_CHARS_PER_LANG = {TARGET_CHARS_PER_LANG:,}")
    tokenizer.train_from_iterator(balanced_corpus(), trainer=trainer)
    tokenizer.save(OUTPUT_PATH)
    final = tokenizer.get_vocab_size()
    eot = tokenizer.token_to_id("<|endoftext|>")
    print(f"Saved -> {OUTPUT_PATH}  (final vocab = {final}, <|endoftext|> id = {eot})")
    if final < 1000:
        print("!! WARNING: tiny vocab -> the stream was basically empty. "
              "Check SOURCES paths/columns above.")

    # -----------------------------------------------------------------
    # 4. SANITY CHECK vs GPT-2
    # -----------------------------------------------------------------
    try:
        import tiktoken
        gpt2 = tiktoken.get_encoding("gpt2")
        samples = {
            "EN financial": "The company reported Q3 revenue of $4,235.67 million, up 12.4% YoY.",
            "FA financial": "درآمد شرکت در سه‌ماهه سوم به ۴٬۲۳۵ میلیارد تومان رسید که ۱۲ درصد رشد داشت.",
        }
        print("\n--- tokens (lower = better) ---")
        for name, txt in samples.items():
            new_n = len(tokenizer.encode(txt).ids)
            old_n = len(gpt2.encode(txt))
            print(f"{name:14s}  new={new_n:3d}  gpt2={old_n:3d}  saved={100*(old_n-new_n)/old_n:5.1f}%")
    except ImportError:
        print("(install tiktoken to run the GPT-2 comparison)")


if __name__ == "__main__":
    main()
