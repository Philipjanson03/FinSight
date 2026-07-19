"""
collect_codal.py  (multi-sheet narrative extractor)
---------------------------------------------------
CODAL reports are MULTI-SHEET: each report is fetched sheet-by-sheet via &SheetId=N
(confirmed in codalpy: balance sheet = SheetId 0, income = 1, ... notes/board report/MD&A
on later sheets). The earlier version grabbed only the cover sheet (~600 chars). This walks
all sheets, accumulates Persian prose, and drops number tables -> full narrative per report.

REAL-RUN version (2026-07-03): MAX_LETTERS=5000, resumable (already-saved TracingNo
.txt files are skipped on re-run), console mirrored to codal_scrape.log, Ctrl+C-safe.
Output feeds tokenize_finsight.py: each saved .txt is ONE document (dataset "codal",
format "txt_files") and shards into phase3_persian together with everything else.
"""
import os, re, json, sys, time, html
from urllib.parse import urlparse, parse_qs
import requests, urllib3
urllib3.disable_warnings()
try:
    from curl_cffi import requests as cffi
    USE_CFFI = True
except ImportError:
    USE_CFFI = False

# Persian titles/symbols are printed below — force UTF-8 so a cp1252 Windows
# console can't crash the run on the first Persian character.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class _Tee:
    """Mirror stdout to a log file so an unattended scrape leaves a record."""
    def __init__(self, stream, logfile):
        self._stream = stream
        self._log = open(logfile, "a", encoding="utf-8")

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()

    def flush(self):
        self._stream.flush()
        self._log.flush()

# ===================== SCOPE ======================
SYMBOLS     = []                 # [] = all issuers
FROM_DATE   = "1401/01/01"       # narrowed from 1396 to cut full-run time (session_handoff rec)
TO_DATE     = "1404/12/29"
CATEGORY    = 1                  # financial-statement reports (their sheets carry the narrative)
LETTER_TYPE = -1

# Which letters to open. For the TEST keep all ن-۱۰ (10) + board report (11) + MD&A title.
# For the REAL run, tighten code 10 to annual only by requiring "سال مالی" (see wanted()).
ANNUAL_ONLY = False              # set True for the full run to skip interim statements
def wanted(code_n, title_norm):
    if "تفسیری" in title_norm:               # MD&A, any code
        return True
    if code_n == "11":                        # board activity report
        return True
    if code_n == "10":                        # financial statements
        return (not ANNUAL_ONLY) or ("سال مالی" in title_norm)
    return False

# ================== OUTPUT / LIMITS ===============
OUT_DIR         = r"C:\training_data\finsight\persian\codal"
MAX_LETTERS     = 5000           # target SAVED reports across the market
MAX_SHEETS      = 12             # most note content is in the first ~12 sheets
MIN_DOC_PERSIAN = 2000           # keep dense reports; drop repetitive statement-cover boilerplate
SLEEP           = 1.2

# ===================== TRANSPORT ==================
VERIFY_SSL = False
CONNECT_TIMEOUT, READ_TIMEOUT = 20, 60
RETRIES = 5
SEARCH_URL = "https://search.codal.ir/api/search/v2/q"
BASE_URL   = "https://www.codal.ir"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "fa,en;q=0.9",
           "Referer": "https://www.codal.ir/", "Origin": "https://www.codal.ir"}
_session = requests.Session(); _session.trust_env = False

_NORM = {"ك": "ک", "ي": "ی", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ؤ": "و"}
def norm(s):
    s = s or ""
    for a, b in _NORM.items():
        s = s.replace(a, b)
    return s
_PDIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
def code_num(code):
    m = re.search(r"\d+", (code or "").translate(_PDIGITS))
    return m.group() if m else ""

PERSIAN_RE = re.compile(r"[\u0600-\u06FF]")
TAG_RE     = re.compile(r"<[^>]+>")

def _get(url, params, use_cffi):
    if use_cffi:
        return cffi.get(url, params=params, headers=HEADERS, timeout=READ_TIMEOUT,
                        impersonate="chrome124", verify=VERIFY_SSL)
    return _session.get(url, params=params, headers=HEADERS,
                        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), verify=VERIFY_SSL)

def fetch(url, params=None, as_json=False):
    last = None
    for k in range(RETRIES):
        for use_cffi in ([False, True] if USE_CFFI else [False]):
            try:
                r = _get(url, params, use_cffi)
                if r.status_code in (429, 503):
                    time.sleep(min(int(r.headers.get("Retry-After", 6) or 6), 30))
                    last = requests.HTTPError(str(r.status_code)); continue
                r.raise_for_status()
                return r.json() if as_json else r.text
            except Exception as e:
                last = e
        time.sleep(1.5 * (k + 1))
    raise last

def build_params(symbol, page):
    return {"Symbol": symbol, "Category": CATEGORY, "PublisherType": 1, "LetterType": LETTER_TYPE,
            "Length": -1, "Audited": "true", "NotAudited": "true", "Mains": "true",
            "Childs": "false", "Consolidatable": "true", "NotConsolidatable": "true",
            "AuditorRef": -1, "CompanyState": 0, "CompanyType": -1, "PageNumber": page,
            "TracingNo": -1, "Publisher": "false", "IsNotAudited": "false",
            "FromDate": FROM_DATE, "ToDate": TO_DATE}

def iter_letters(symbol):
    page, fails, pages = 1, 0, None
    while True:
        try:
            data = fetch(SEARCH_URL, params=build_params(symbol, page), as_json=True)
            fails = 0
        except Exception as e:
            fails += 1
            print(f"  [page fail] {symbol or 'ALL'} p{page}: {type(e).__name__}")
            if fails >= 3:
                return
            page += 1; time.sleep(SLEEP); continue
        letters = data.get("Letters", []) or []
        for L in letters:
            yield L
        if pages is None:
            pages = int(data.get("Page", 1) or 1)
        if page >= pages or not letters:
            return
        page += 1; time.sleep(SLEEP)

def extract_datasource(text):
    m = re.search(r"var\s+datasource\s*=\s*", text)
    if not m or m.end() >= len(text) or text[m.end()] != "{":
        return None
    i = m.end(); depth = 0; in_str = False; esc = False; quote = ""
    for j in range(i, len(text)):
        c = text[j]
        if in_str:
            if esc: esc = False
            elif c == "\\": esc = True
            elif c == quote: in_str = False
        elif c in "\"'": in_str = True; quote = c
        elif c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return None

def collect_persian(obj, out):
    if isinstance(obj, str):
        s = re.sub(r"\s+", " ", TAG_RE.sub(" ", html.unescape(obj))).strip()
        if len(s) >= 25 and len(PERSIAN_RE.findall(s)) >= 10:
            out.append(s)
    elif isinstance(obj, dict):
        for v in obj.values(): collect_persian(v, out)
    elif isinstance(obj, list):
        for v in obj: collect_persian(v, out)

def report_text(letter_url):
    """Walk every sheet of a report (&SheetId=0,1,2,...) and accumulate Persian prose."""
    u = urlparse(letter_url)
    base = {k: v[0] for k, v in parse_qs(u.query).items()}
    path_url = f"{BASE_URL}{u.path}"
    blocks, seen, misses = [], set(), 0
    for sid in range(MAX_SHEETS):
        p = dict(base); p["SheetId"] = str(sid)
        try:
            page = fetch(path_url, params=p)
        except Exception:
            misses += 1
            if misses >= 2: break
            continue
        ds = extract_datasource(page)
        if not ds:
            misses += 1
            if misses >= 3: break       # stop after 3 consecutive empty sheets
            continue
        misses = 0
        if ds in seen:                  # duplicate sheet -> skip but KEEP scanning later sheets
            continue
        seen.add(ds)
        try:
            collect_persian(json.loads(ds), blocks)
        except Exception:
            pass
    return "\n".join(dict.fromkeys(blocks))

def letter_url(L):
    u = L.get("Url", "") or ""
    if u and not u.startswith("http"):
        u = BASE_URL + ("" if u.startswith("/") else "/") + u
    return u

def keep(L):
    return bool(L.get("HasHtml")) and wanted(code_num(L.get("LetterCode", "")), norm(L.get("Title", "")))

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, os.path.join(OUT_DIR, "codal_scrape.log"))
    print(f"\nrun started : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"HTTP client: requests{' + curl_cffi' if USE_CFFI else ''} | multi-sheet | max={MAX_LETTERS}")
    try:
        t = fetch(SEARCH_URL, params=build_params(SYMBOLS[0] if SYMBOLS else "", 1), as_json=True)
        print(f"connectivity OK -> {len(t.get('Letters', []))} letters, Page={t.get('Page')}\n")
    except Exception as e:
        print("CONNECTIVITY FAILED:", type(e).__name__, str(e)[:100]); return

    done = {f[:-4] for f in os.listdir(OUT_DIR) if f.endswith(".txt")}
    print(f"resume: {len(done)} reports already on disk\n")
    syms = SYMBOLS if SYMBOLS else [""]
    count, chars = 0, 0
    try:
        for sym in syms:
            if count >= MAX_LETTERS: break
            for L in iter_letters(sym):
                if count >= MAX_LETTERS: break
                if not keep(L): continue
                tno = str(L.get("TracingNo"))
                if tno in done: continue
                url = letter_url(L)
                if not url: continue
                body = report_text(url)
                fa = len(PERSIAN_RE.findall(body))
                title = (L.get("Title", "") or "")[:30]
                if fa < MIN_DOC_PERSIAN:
                    print(f"  -    {L.get('Symbol',''):8s} {title:30s} -> {len(body):>7,} chars  (skip)")
                    time.sleep(SLEEP); continue
                header = (f"# {L.get('Symbol','')} | {L.get('CompanyName','')} | "
                          f"{L.get('Title','')} | {L.get('PublishDateTime','')}")
                with open(os.path.join(OUT_DIR, f"{tno}.txt"), "w", encoding="utf-8") as f:
                    f.write(header + "\n\n" + body)
                done.add(tno); count += 1; chars += len(body)
                print(f"[{count:4d}] {L.get('Symbol',''):8s} {title:30s} -> {len(body):>7,} chars  (SAVE)")
                time.sleep(SLEEP)
    except KeyboardInterrupt:
        print("\n^C — stopped cleanly; saved reports are kept and the next run resumes.")
    print(f"\nDone. {count} new reports this run ({chars / 1e6:.1f}M chars) "
          f"-> {len(done)} total in {OUT_DIR}")
    print("Next: python tokenize_finsight.py  (the 'codal' dataset shards into phase3_persian)")

if __name__ == "__main__":
    main()