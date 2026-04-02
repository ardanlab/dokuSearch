#!/usr/bin/env python3
"""
DocSearch — Sistem Pencarian PDF Cerdas
========================================
AI Engine: BM25 + TF-IDF + Co-occurrence Semantic Graph (tanpa external AI)

Jalankan : python advanced.py
Browser  : http://localhost:8000

Struktur :
  advanced.py
  fileupload/        <- taruh PDF di sini, atau upload via web
  search_index.json  <- dibuat otomatis saat training
"""

import os, json, re, math, hashlib, threading, time, collections
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse, unquote

# ── Konfigurasi ────────────────────────────────────────────────────────────────
UPLOAD_DIR = "fileupload"
INDEX_FILE = "search_index.json"
HOST, PORT = "0.0.0.0", 8000

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Global State ───────────────────────────────────────────────────────────────
index_lock      = threading.Lock()
training_lock   = threading.Lock()
training_status = {"running": False, "progress": "", "done": False, "error": ""}

# ── Stopwords Bahasa Indonesia + Inggris ───────────────────────────────────────
STOPWORDS = set("""
yang dan di ke dari pada dengan untuk adalah ini itu ada akan juga
sudah atau tidak bisa dalam oleh karena seperti lebih telah dapat
jika maka sehingga namun tetapi harus setelah sebelum antara
kepada tentang sebagai saat ketika setiap selama bahwa
tersebut bagi agar atas bawah melalui terhadap berdasarkan
pasal ayat huruf angka nomor no nr hal halaman bab bagian
the a an is are was were be been being have has had do does did
will would could should may might shall can of to in for on with
at by from up about into through during before after above below
between out off over under again further then once here there when
where why how all both each few more most other some such than
too very just because if while although though since until
""".split())


# ══════════════════════════════════════════════════════════════════════════════
# EKSTRAKSI PDF
# ══════════════════════════════════════════════════════════════════════════════

def extract_pdf_text(filepath: str) -> list:
    pages = []

    # Coba pdfminer
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer
        for pnum, layout in enumerate(extract_pages(filepath), 1):
            texts = []
            for el in layout:
                if isinstance(el, LTTextContainer):
                    texts.append(el.get_text())
            pages.append({"page": pnum, "text": " ".join(texts).strip()})
        return pages
    except ImportError:
        pass
    except Exception as e:
        print(f"[pdfminer] {e}")

    # Coba PyPDF2
    try:
        import PyPDF2
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages, 1):
                pages.append({"page": i, "text": (page.extract_text() or "").strip()})
        return pages
    except ImportError:
        pass
    except Exception as e:
        print(f"[PyPDF2] {e}")

    # Fallback raw binary
    try:
        with open(filepath, "rb") as f:
            raw = f.read().decode("latin-1", errors="ignore")
        chunks = re.findall(r"BT(.*?)ET", raw, re.DOTALL)
        text   = re.sub(r"\s+", " ", " ".join(chunks)).strip()
        pages.append({"page": 1, "text": text or "[Tidak bisa membaca teks PDF]"})
    except Exception as e:
        pages.append({"page": 1, "text": f"[Error: {e}]"})

    return pages


def file_hash(filepath: str) -> str:
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# AI ENGINE — BUILT-IN (BM25 + Semantic Graph + Summarizer)
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str, remove_stop=True) -> list:
    tokens = re.findall(r'\b[a-zA-Z\u00C0-\u024F]{2,}\b', text.lower())
    if remove_stop:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def ngrams(tokens: list, n: int) -> list:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


class BM25:
    """Okapi BM25 — algoritma ranking dokumen paling akurat untuk full-text search."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b  = b
        self.corpus   = []
        self.doc_meta = []
        self.idf      = {}
        self.avgdl    = 0

    def fit(self, documents: list, meta: list):
        self.corpus   = documents
        self.doc_meta = meta
        self.avgdl    = sum(len(d) for d in documents) / max(len(documents), 1)
        N  = len(documents)
        df = collections.Counter()
        for doc in documents:
            for tok in set(doc):
                df[tok] += 1
        self.idf = {
            tok: math.log((N - freq + 0.5) / (freq + 0.5) + 1)
            for tok, freq in df.items()
        }

    def score(self, query_tokens: list, doc_tokens: list) -> float:
        dl = len(doc_tokens)
        tf = collections.Counter(doc_tokens)
        sc = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = self.idf.get(q, 0)
            f   = tf[q]
            num = f * (self.k1 + 1)
            den = f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
            sc += idf * num / max(den, 1e-9)
        return sc

    def search(self, query: str, top_n=15) -> list:
        qtoks = tokenize(query)
        if not qtoks or not self.corpus:
            return []
        results = []
        qbigrams = set(ngrams(qtoks, 2))
        for i, doc_tokens in enumerate(self.corpus):
            sc = self.score(qtoks, doc_tokens)
            # Bonus bigram match
            dbigrams = set(ngrams(doc_tokens, 2))
            sc += len(qbigrams & dbigrams) * 1.5
            if sc > 0:
                results.append((sc, self.doc_meta[i]))
        results.sort(key=lambda x: x[0], reverse=True)
        return [(round(sc, 4), m) for sc, m in results[:top_n]]


class SemanticGraph:
    """
    Co-occurrence graph: bangun hubungan antar kata dari seluruh corpus.
    Digunakan untuk query expansion — temukan kata terkait secara kontekstual.
    """

    def __init__(self, window=5):
        self.window = window
        self.cooc   = collections.defaultdict(collections.Counter)
        self.trained = False

    def fit(self, all_token_lists: list):
        for tokens in all_token_lists:
            for i, tok in enumerate(tokens):
                neighbors = tokens[max(0, i - self.window): i + self.window + 1]
                for other in neighbors:
                    if other != tok:
                        self.cooc[tok][other] += 1
        self.trained = True

    def expand_query(self, query_tokens: list, top_k=5) -> list:
        """Kembalikan kata-kata terkait dari query untuk memperluas pencarian."""
        if not self.trained:
            return []
        extra = collections.Counter()
        for tok in query_tokens:
            for related, count in self.cooc.get(tok, {}).items():
                if related not in query_tokens and related not in STOPWORDS:
                    extra[related] += count
        return [w for w, _ in extra.most_common(top_k)]


class SmartSummarizer:
    """
    Ringkasan extractive: pilih kalimat paling representatif
    berdasarkan skor frekuensi token + posisi + panjang.
    """

    def summarize(self, text: str, max_sentences=4) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if len(s.split()) >= 5]
        if not sentences:
            return text[:300]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        all_toks = tokenize(" ".join(sentences))
        freq     = collections.Counter(all_toks)
        total    = sum(freq.values()) or 1

        scored = []
        for i, sent in enumerate(sentences):
            toks = tokenize(sent)
            if not toks:
                continue
            f_score = sum(freq[t] / total for t in toks) / len(toks)
            p_score = 1.0 / (1 + i * 0.1)
            l_score = min(len(toks), 20) / 20
            scored.append((f_score * 0.5 + p_score * 0.3 + l_score * 0.2, i, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = sorted(scored[:max_sentences], key=lambda x: x[1])
        return " ".join(s for _, _, s in top)


class AnswerExtractor:
    """
    Susun jawaban naratif dari hasil BM25:
    identifikasi dokumen relevan, kutipan terbaik, ringkasan per dokumen.
    """

    def __init__(self, summarizer: SmartSummarizer):
        self.summarizer = summarizer

    def extract(self, query: str, bm25_results: list, index: dict) -> str:
        if not bm25_results:
            return "Tidak ditemukan konten yang relevan dengan pencarian Anda."

        query_tokens = set(tokenize(query))
        answers = []

        for score, meta in bm25_results[:3]:
            text = meta["text"]
            # Cari kalimat paling relevan
            sentences = re.split(r'(?<=[.!?])\s+', text)
            best_sent, best_sc = "", -1
            for sent in sentences:
                overlap = len(set(tokenize(sent)) & query_tokens)
                if overlap > best_sc:
                    best_sc   = overlap
                    best_sent = sent
            summary = self.summarizer.summarize(text, max_sentences=2)
            answers.append({
                "filename":     meta["filename"],
                "page":         meta["page"],
                "best_sentence": best_sent.strip(),
                "summary":      summary,
                "score":        score,
            })

        lines = [f"Ditemukan {len(bm25_results)} hasil relevan untuk \"{query}\":\n"]
        for i, a in enumerate(answers, 1):
            lines.append(f"[{i}] **{a['filename']}** — Halaman {a['page']}")
            if a["best_sentence"]:
                lines.append(f"   Kutipan: \"{a['best_sentence'][:220]}\"")
            if a["summary"]:
                lines.append(f"   Ringkasan: {a['summary'][:280]}")
            lines.append("")

        return "\n".join(lines)


# ── Objek AI global ─────────────────────────────────────────────────────────
bm25_engine      = BM25()
semantic_graph   = SemanticGraph()
summarizer_obj   = SmartSummarizer()
answer_extractor = AnswerExtractor(summarizer_obj)
engine_lock      = threading.Lock()


def rebuild_engine(index: dict):
    """Bangun ulang BM25 + Semantic Graph dari index."""
    docs, metas, all_tl = [], [], []
    for filename, doc in index.get("files", {}).items():
        for page in doc.get("pages", []):
            text = page.get("text", "")
            toks = tokenize(text)
            if not toks:
                continue
            docs.append(toks)
            metas.append({
                "filename":   filename,
                "page":       page["page"],
                "text":       text,
                "size":       doc.get("size", 0),
                "page_count": doc.get("page_count", 0),
                "word_count": doc.get("word_count", 0),
                "indexed_at": doc.get("indexed_at", ""),
                "summary":    doc.get("summary", ""),
            })
            all_tl.append(toks)

    with engine_lock:
        bm25_engine.fit(docs, metas)
        semantic_graph.fit(all_tl)


# ══════════════════════════════════════════════════════════════════════════════
# INDEX
# ══════════════════════════════════════════════════════════════════════════════

def load_index() -> dict:
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"files": {}, "built_at": ""}


def save_index(idx: dict):
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)


def train_all_files():
    global training_status
    with training_lock:
        if training_status["running"]:
            return
        training_status = {"running": True, "progress": "Memulai training...", "done": False, "error": ""}

    try:
        pdf_files = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
        if not pdf_files:
            training_status.update({"running": False, "done": True, "progress": "Tidak ada file PDF."})
            return

        with index_lock:
            index = load_index()

        summ = SmartSummarizer()

        for i, filename in enumerate(pdf_files):
            filepath = os.path.join(UPLOAD_DIR, filename)
            fhash    = file_hash(filepath)

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Membaca: {filename}..."

            existing = index["files"].get(filename, {})
            if existing.get("hash") == fhash and existing.get("pages"):
                training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Skip (tidak berubah): {filename}"
                time.sleep(0.2)
                continue

            pages     = extract_pdf_text(filepath)
            full_text = "\n".join(p["text"] for p in pages)

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Analisis AI: {filename}..."

            # Ringkasan & keyword otomatis (built-in AI)
            summary  = summ.summarize(full_text, max_sentences=4)
            all_toks = tokenize(full_text, remove_stop=False)
            top_kw   = [w for w, _ in collections.Counter(tokenize(full_text)).most_common(10)]

            entry = {
                "hash":         fhash,
                "filename":     filename,
                "pages":        pages,
                "full_text":    full_text,
                "summary":      summary,
                "top_keywords": top_kw,
                "size":         os.path.getsize(filepath),
                "indexed_at":   time.strftime("%Y-%m-%d %H:%M:%S"),
                "page_count":   len(pages),
                "word_count":   len(all_toks),
            }

            with index_lock:
                index["files"][filename] = entry
                index["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_index(index)

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Selesai: {filename}"

        training_status["progress"] = "Membangun AI engine (BM25 + Semantic Graph)..."
        with index_lock:
            snap = load_index()
        rebuild_engine(snap)

        training_status.update({
            "running": False, "done": True,
            "progress": f"Selesai! {len(pdf_files)} file diproses, AI engine siap."
        })

    except Exception as e:
        training_status.update({"running": False, "done": True, "error": str(e),
                                 "progress": "Error saat training."})


# ══════════════════════════════════════════════════════════════════════════════
# SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def _best_snippet(text: str, query_tokens: list, max_len=460) -> str:
    words  = text.split()
    if len(words) <= 60:
        return text[:max_len]
    qt_set = set(query_tokens)
    best_start, best_score, window = 0, 0, 60
    for i in range(len(words) - window + 1):
        sc = sum(1 for w in words[i:i+window] if w.lower() in qt_set)
        if sc > best_score:
            best_score, best_start = sc, i
    return " ".join(words[best_start: best_start + window])[:max_len]


def smart_search(query: str, top_n=12) -> dict:
    with index_lock:
        index = load_index()

    if not index.get("files"):
        return {"results": [], "ai_answer": "Belum ada file yang di-index.", "query": query, "expanded": []}

    qtoks = tokenize(query)
    with engine_lock:
        expanded = semantic_graph.expand_query(qtoks, top_k=4)

    expanded_query = query + " " + " ".join(expanded)

    with engine_lock:
        raw = bm25_engine.search(expanded_query, top_n=top_n * 2)

    # Deduplicate per (filename, page)
    seen = {}
    for score, meta in raw:
        key = (meta["filename"], meta["page"])
        if key not in seen or score > seen[key][0]:
            seen[key] = (score, meta)

    deduped = sorted(seen.values(), key=lambda x: x[0], reverse=True)[:top_n]

    results = []
    for score, meta in deduped:
        results.append({
            "filename":   meta["filename"],
            "page":       meta["page"],
            "snippet":    _best_snippet(meta["text"], qtoks),
            "score":      score,
            "size":       meta["size"],
            "word_count": meta["word_count"],
            "page_count": meta["page_count"],
            "indexed_at": meta["indexed_at"],
            "summary":    meta["summary"],
        })

    with engine_lock:
        ai_answer = answer_extractor.extract(query, deduped, index)

    return {"results": results, "ai_answer": ai_answer, "query": query, "expanded": expanded}


# ══════════════════════════════════════════════════════════════════════════════
# HTTP HANDLER
# ══════════════════════════════════════════════════════════════════════════════

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, html: str):
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path   = parsed.path

        if path in ("/", "/index.html"):
            self.send_html(HTML_PAGE)

        elif path == "/api/status":
            self.send_json(training_status)

        elif path == "/api/files":
            with index_lock:
                idx = load_index()
            files = [
                {
                    "filename":     fn,
                    "size":         doc.get("size", 0),
                    "page_count":   doc.get("page_count", 0),
                    "word_count":   doc.get("word_count", 0),
                    "indexed_at":   doc.get("indexed_at", ""),
                    "summary":      doc.get("summary", "")[:250],
                    "top_keywords": doc.get("top_keywords", []),
                }
                for fn, doc in idx.get("files", {}).items()
            ]
            disk  = {f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")}
            unidx = list(disk - set(idx.get("files", {}).keys()))
            self.send_json({"files": files, "unindexed": unidx, "built_at": idx.get("built_at", "")})

        elif path == "/api/search":
            qs    = parse_qs(parsed.query)
            query = qs.get("q", [""])[0].strip()
            if not query:
                self.send_json({"results": [], "ai_answer": "", "query": "", "expanded": []})
                return
            self.send_json(smart_search(query))

        elif path.startswith("/download/"):
            filename = os.path.basename(unquote(path[len("/download/"):]))
            filepath = os.path.join(UPLOAD_DIR, filename)
            if not os.path.exists(filepath):
                self.send_response(404); self.end_headers(); return
            with open(filepath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif path == "/api/train":
            if not training_status["running"]:
                threading.Thread(target=train_all_files, daemon=True).start()
            self.send_json({"started": True})

        elif path == "/api/delete":
            qs    = parse_qs(parsed.query)
            fname = os.path.basename(qs.get("file", [""])[0])
            deleted = False
            if fname:
                fp = os.path.join(UPLOAD_DIR, fname)
                if os.path.exists(fp):
                    os.remove(fp)
                    deleted = True
                with index_lock:
                    idx = load_index()
                    if fname in idx.get("files", {}):
                        del idx["files"][fname]
                        save_index(idx)
                rebuild_engine(load_index())
            self.send_json({"deleted": deleted})

        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path != "/api/upload":
            self.send_response(404); self.end_headers(); return

        ct = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ct:
            self.send_json({"error": "Perlu multipart/form-data"}, 400); return

        boundary = ct.split("boundary=")[-1].encode()
        length   = int(self.headers.get("Content-Length", 0))
        body     = self.rfile.read(length)

        parts    = body.split(b"--" + boundary)
        uploaded = []
        for part in parts:
            if b'filename="' not in part:
                continue
            header, _, data = part.partition(b"\r\n\r\n")
            data = data.rstrip(b"\r\n--")
            m = re.search(rb'filename="([^"]+)"', header)
            if not m:
                continue
            fname = os.path.basename(m.group(1).decode("utf-8", errors="replace"))
            if not fname.lower().endswith(".pdf"):
                continue
            with open(os.path.join(UPLOAD_DIR, fname), "wb") as f:
                f.write(data)
            uploaded.append(fname)

        if uploaded and not training_status["running"]:
            threading.Thread(target=train_all_files, daemon=True).start()

        self.send_json({"uploaded": uploaded, "training_started": bool(uploaded)})


# ══════════════════════════════════════════════════════════════════════════════
# HTML FRONTEND
# ══════════════════════════════════════════════════════════════════════════════

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocSearch — Pencarian Dokumen Cerdas</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#07090f;--surf:#0f1118;--card:#151922;--border:#1f2535;
  --accent:#5b8dee;--accent2:#9b6dff;--green:#3ecf8e;--warn:#f6a623;--red:#ef4444;
  --text:#dde3f0;--sub:#8892a4;
  --serif:'Syne',sans-serif;--sans:'Inter',sans-serif;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;font-size:14px;line-height:1.65}

.shell{display:grid;grid-template-columns:252px 1fr;min-height:100vh}

/* ─ Sidebar ─ */
.sidebar{
  background:var(--surf);border-right:1px solid var(--border);
  display:flex;flex-direction:column;
  position:sticky;top:0;height:100vh;overflow-y:auto;
}
.logo{padding:26px 18px 18px;border-bottom:1px solid var(--border)}
.logo h1{font-family:var(--serif);font-size:1.45rem;font-weight:800;letter-spacing:-.5px}
.logo h1 span{
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent
}
.logo p{font-size:10.5px;color:var(--sub);margin-top:3px}

.nav{padding:14px 10px 0}
.nav-lbl{font-size:9.5px;letter-spacing:1.8px;text-transform:uppercase;color:var(--sub);padding:0 8px 10px}
.navbtn{
  display:flex;align-items:center;gap:10px;width:100%;
  padding:9px 12px;border-radius:9px;border:none;
  background:transparent;color:var(--sub);
  font-family:var(--sans);font-size:13.5px;font-weight:500;
  cursor:pointer;transition:all .18s;text-align:left;
}
.navbtn:hover{background:var(--card);color:var(--text)}
.navbtn.on{background:rgba(91,141,238,.14);color:var(--accent)}
.navbtn .ico{font-size:15px;width:22px;text-align:center;flex-shrink:0}

.engine-box{
  margin:12px 10px 0;padding:12px 14px;
  background:linear-gradient(135deg,rgba(91,141,238,.1),rgba(155,109,255,.08));
  border:1px solid rgba(91,141,238,.22);border-radius:10px;
}
.eb-title{font-size:9.5px;letter-spacing:1px;text-transform:uppercase;color:var(--accent);font-weight:700;margin-bottom:7px}
.eb-row{font-size:11.5px;color:var(--sub);padding:2px 0;display:flex;align-items:center;gap:7px}
.eb-row::before{content:'';width:5px;height:5px;border-radius:50%;background:var(--green);flex-shrink:0}

.upload-wrap{padding:10px 10px 14px;margin-top:auto;border-top:1px solid var(--border)}
.dropzone{
  border:1.5px dashed var(--border);border-radius:10px;
  padding:18px 12px;text-align:center;cursor:pointer;
  transition:all .22s;position:relative;
}
.dropzone:hover,.dropzone.drag{border-color:var(--accent);background:rgba(91,141,238,.07)}
.dropzone input{position:absolute;inset:0;opacity:0;cursor:pointer}
.dz-ico{font-size:26px;margin-bottom:5px}
.dropzone strong{color:var(--accent);font-size:12.5px}
.dropzone p{font-size:11px;color:var(--sub);margin-top:2px}

.tbar{background:var(--card);border-radius:9px;padding:10px 12px;margin-top:8px;display:none}
.tbar.show{display:block}
.tbl{font-size:10px;color:var(--sub);margin-bottom:5px;letter-spacing:.3px}
.tbm{font-size:11px;color:var(--text);word-break:break-all;line-height:1.5}
.track{height:2px;background:var(--border);border-radius:2px;margin-top:8px;overflow:hidden}
.fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{width:20%;opacity:.7}50%{width:85%;opacity:1}}

/* ─ Main ─ */
.main{display:flex;flex-direction:column;min-height:100vh}
.topbar{
  padding:16px 28px;border-bottom:1px solid var(--border);
  display:flex;align-items:center;gap:12px;flex-shrink:0;
}
.topbar h2{font-family:var(--serif);font-size:1.15rem;font-weight:700}
.chip{font-size:10.5px;padding:3px 11px;border-radius:100px;font-weight:600}
.chip-blue{background:rgba(91,141,238,.18);color:var(--accent)}
.chip-green{background:rgba(62,207,142,.15);color:var(--green)}

.page{display:none;flex:1;padding:26px 28px;overflow-y:auto}
.page.on{display:block}

/* ─ Search Page ─ */
.hero{max-width:660px;margin:0 auto 24px;text-align:center;padding-top:8px}
.hero h2{font-family:var(--serif);font-size:2rem;font-weight:800;line-height:1.2;margin-bottom:7px}
.hero h2 em{
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;font-style:italic
}
.hero p{font-size:13px;color:var(--sub)}

.sbar{
  display:flex;max-width:660px;margin:0 auto 10px;
  background:var(--card);border:1.5px solid var(--border);
  border-radius:13px;overflow:hidden;transition:border-color .2s;
}
.sbar:focus-within{border-color:var(--accent)}
.sbar input{
  flex:1;padding:14px 18px;background:transparent;border:none;
  color:var(--text);font-family:var(--sans);font-size:14px;outline:none;
}
.sbar input::placeholder{color:var(--sub)}
.sbar button{
  padding:0 22px;
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  border:none;color:#fff;font-family:var(--serif);font-size:13px;font-weight:700;
  cursor:pointer;transition:opacity .2s;letter-spacing:.3px;
}
.sbar button:hover{opacity:.88}

.exp-row{max-width:660px;margin:0 auto 22px;display:flex;flex-wrap:wrap;gap:6px;min-height:20px;align-items:center}
.exp-lbl{font-size:11px;color:var(--sub)}
.exp-tag{
  font-size:11px;padding:3px 10px;border-radius:100px;
  background:rgba(155,109,255,.12);border:1px solid rgba(155,109,255,.25);color:var(--accent2);
}

.rmeta{font-size:11.5px;color:var(--sub);margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid var(--border)}

.ai-card{
  background:linear-gradient(135deg,rgba(91,141,238,.07),rgba(155,109,255,.07));
  border:1px solid rgba(91,141,238,.22);border-radius:13px;padding:20px;margin-bottom:18px;
}
.ai-head{
  font-size:9.5px;letter-spacing:1.2px;text-transform:uppercase;
  color:var(--accent);font-weight:700;margin-bottom:10px;
  display:flex;align-items:center;gap:8px;
}
.ai-dot{width:6px;height:6px;border-radius:50%;background:var(--accent);animation:blink 1.6s ease-in-out infinite;flex-shrink:0}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
.ai-body{font-size:13px;line-height:1.82;color:var(--text);white-space:pre-wrap}
.ai-body b{color:var(--text);font-weight:600}

.rcard{
  background:var(--card);border:1px solid var(--border);
  border-radius:12px;padding:16px 18px;margin-bottom:10px;
  transition:border-color .18s,transform .15s;
  animation:up .28s ease both;
}
.rcard:hover{border-color:rgba(91,141,238,.45);transform:translateY(-1px)}
@keyframes up{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}
.rc-top{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;margin-bottom:8px}
.rc-file{font-size:12.5px;font-weight:600;color:var(--accent);display:flex;align-items:center;gap:6px}
.rc-badges{display:flex;gap:6px;align-items:center;flex-shrink:0}
.bdg-pg{font-size:10.5px;padding:2px 9px;border-radius:100px;background:rgba(155,109,255,.15);color:var(--accent2)}
.bdg-sc{font-size:10px;color:var(--sub)}
.rc-snip{font-size:13px;color:var(--text);line-height:1.78;margin-bottom:10px}
.rc-snip mark{background:rgba(91,141,238,.22);color:var(--accent);border-radius:3px;padding:0 2px}
.rc-acts{display:flex;gap:7px}
.btn{
  display:inline-flex;align-items:center;gap:5px;
  padding:6px 13px;border-radius:7px;border:1px solid var(--border);
  background:transparent;color:var(--sub);font-size:12px;
  font-family:var(--sans);cursor:pointer;transition:all .18s;text-decoration:none;
}
.btn:hover{border-color:var(--accent);color:var(--accent);background:rgba(91,141,238,.08)}
.btn-dl{border-color:rgba(62,207,142,.4);color:var(--green)}
.btn-dl:hover{background:rgba(62,207,142,.1);border-color:var(--green);color:var(--green)}
.btn-red{border-color:rgba(239,68,68,.4);color:var(--red)}
.btn-red:hover{background:rgba(239,68,68,.08);border-color:var(--red);color:var(--red)}

.empty{text-align:center;padding:54px 20px;color:var(--sub)}
.empty .eico{font-size:42px;margin-bottom:10px}
.empty p{font-size:13px;max-width:280px;margin:0 auto}
.spin{display:inline-block;width:20px;height:20px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:rot .7s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}

/* ─ File List Page ─ */
.fgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(268px,1fr));gap:13px}
.fcard{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:17px}
.fc-h{display:flex;align-items:flex-start;gap:11px;margin-bottom:10px}
.fc-ico{font-size:26px;flex-shrink:0}
.fc-name{font-size:13px;font-weight:600;word-break:break-all}
.fc-meta{font-size:11px;color:var(--sub);margin-top:3px}
.fc-kw{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:10px}
.kw{font-size:10.5px;padding:2px 8px;border-radius:5px;background:rgba(91,141,238,.1);color:var(--accent);border:1px solid rgba(91,141,238,.18)}
.fc-sum{font-size:12px;color:var(--sub);line-height:1.6;margin-bottom:11px;border-left:2px solid var(--border);padding-left:9px}
.unwarn{
  background:rgba(246,166,35,.07);border:1px solid rgba(246,166,35,.25);
  border-radius:10px;padding:12px 16px;margin-bottom:18px;
  font-size:12.5px;color:var(--warn);
}

.toast{
  position:fixed;bottom:22px;right:22px;
  background:var(--card);border:1px solid var(--border);
  border-radius:10px;padding:11px 18px;font-size:13px;color:var(--text);
  transform:translateY(80px);opacity:0;transition:all .28s;
  z-index:999;box-shadow:0 8px 32px rgba(0,0,0,.5);
}
.toast.show{transform:none;opacity:1}

::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}
</style>
</head>
<body>
<div class="shell">

<!-- ─ SIDEBAR ─ -->
<aside class="sidebar">
  <div class="logo">
    <h1>Doc<span>Search</span></h1>
    <p>AI Pencarian Dokumen — 100% Offline</p>
  </div>

  <nav class="nav">
    <div class="nav-lbl">Menu Utama</div>
    <button class="navbtn on" id="nb-search" onclick="showPage('search')">
      <span class="ico">🔍</span> Pencarian
    </button>
    <button class="navbtn" id="nb-files" onclick="showPage('files')">
      <span class="ico">📂</span> Daftar File
    </button>
  </nav>

  <div class="engine-box">
    <div class="eb-title">⚙ AI Engine Built-in</div>
    <div class="eb-row">BM25 Ranking</div>
    <div class="eb-row">TF-IDF Scoring</div>
    <div class="eb-row">Co-occurrence Graph</div>
    <div class="eb-row">Query Expansion</div>
    <div class="eb-row">Extractive Summarizer</div>
    <div class="eb-row">Answer Extraction</div>
  </div>

  <div class="upload-wrap">
    <div class="dropzone" id="dz">
      <input type="file" id="fi" accept=".pdf" multiple>
      <div class="dz-ico">📎</div>
      <strong>Upload PDF</strong>
      <p>Drag & drop atau klik pilih file</p>
    </div>
    <div class="tbar" id="tb">
      <div class="tbl">⚙ Training AI sedang berjalan</div>
      <div class="tbm" id="tmsg">Memulai...</div>
      <div class="track"><div class="fill"></div></div>
    </div>
  </div>
</aside>

<!-- ─ MAIN ─ -->
<div class="main">
  <div class="topbar">
    <h2 id="ptitle">Pencarian</h2>
    <span class="chip chip-blue" id="fcbadge">0 file</span>
    <span class="chip chip-green" id="idxbadge" style="display:none"></span>
  </div>

  <!-- SEARCH PAGE -->
  <div class="page on" id="page-search">
    <div class="hero">
      <h2>Cari di <em>dokumen</em> kamu</h2>
      <p>Powered by BM25 + Semantic Graph — sepenuhnya offline, tanpa API eksternal</p>
    </div>
    <div class="sbar">
      <input type="text" id="si"
        placeholder="Contoh: aturan lalu lintas, kewajiban warga negara, cara memasak..."
        autocomplete="off">
      <button onclick="doSearch()">Cari</button>
    </div>
    <div class="exp-row" id="exptags"></div>
    <div id="results"></div>
  </div>

  <!-- FILES PAGE -->
  <div class="page" id="page-files">
    <div class="unwarn" id="unwarn" style="display:none"></div>
    <div class="fgrid" id="fgrid"></div>
    <div class="empty" id="fempty" style="display:none">
      <div class="eico">📁</div>
      <p>Belum ada file. Upload PDF lewat sidebar untuk mulai.</p>
    </div>
  </div>
</div>
</div>

<div class="toast" id="toast"></div>

<script>
let poll=null;

// ─ Nav ─────────────────────────────────────────────────────────────────────
function showPage(name){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('on'));
  document.querySelectorAll('.navbtn').forEach(b=>b.classList.remove('on'));
  document.getElementById('page-'+name).classList.add('on');
  document.getElementById('nb-'+name).classList.add('on');
  document.getElementById('ptitle').textContent=name==='search'?'Pencarian':'Daftar File';
  if(name==='files') loadFiles();
}

// ─ Toast ───────────────────────────────────────────────────────────────────
function toast(msg,ms=3200){
  const t=document.getElementById('toast');
  t.textContent=msg;t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'),ms);
}

// ─ Upload ──────────────────────────────────────────────────────────────────
const dz=document.getElementById('dz'),fi=document.getElementById('fi');
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('drag')});
dz.addEventListener('dragleave',()=>dz.classList.remove('drag'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('drag');upload(e.dataTransfer.files)});
fi.addEventListener('change',()=>upload(fi.files));

async function upload(files){
  if(!files||!files.length)return;
  const pdfs=Array.from(files).filter(f=>f.name.toLowerCase().endsWith('.pdf'));
  if(!pdfs.length){toast('Hanya file PDF yang didukung');return}
  const fd=new FormData();
  pdfs.forEach(f=>fd.append('files[]',f));
  toast(`Mengupload ${pdfs.length} file...`);
  try{
    const d=await(await fetch('/api/upload',{method:'POST',body:fd})).json();
    if(d.uploaded&&d.uploaded.length){
      toast(`${d.uploaded.length} file diupload — AI training dimulai`);
      startPoll();
    } else toast('Tidak ada file yang berhasil diupload');
  }catch(e){toast('Gagal upload: '+e.message)}
  fi.value='';
}

// ─ Training Poll ───────────────────────────────────────────────────────────
function startPoll(){
  if(poll)return;
  document.getElementById('tb').classList.add('show');
  poll=setInterval(checkStatus,1600);checkStatus();
}
async function checkStatus(){
  try{
    const d=await(await fetch('/api/status')).json();
    document.getElementById('tmsg').textContent=d.progress||'';
    if(!d.running&&d.done){
      clearInterval(poll);poll=null;
      setTimeout(()=>document.getElementById('tb').classList.remove('show'),2500);
      if(d.error) toast('Error: '+d.error);
      else toast('AI Engine siap digunakan!');
      refreshBadge();
    }
  }catch(e){}
}

// ─ Badge ───────────────────────────────────────────────────────────────────
async function refreshBadge(){
  try{
    const d=await(await fetch('/api/files')).json();
    document.getElementById('fcbadge').textContent=d.files.length+' file';
    const ib=document.getElementById('idxbadge');
    if(d.built_at){ib.style.display='';ib.textContent='Index: '+d.built_at}
  }catch(e){}
}

// ─ Search ──────────────────────────────────────────────────────────────────
document.getElementById('si').addEventListener('keydown',e=>{if(e.key==='Enter')doSearch()});

async function doSearch(){
  const q=document.getElementById('si').value.trim();
  if(!q)return;
  const cont=document.getElementById('results');
  document.getElementById('exptags').innerHTML='';
  cont.innerHTML=`<div class="empty"><div class="spin"></div><p style="margin-top:12px">AI sedang mencari dan menganalisis...</p></div>`;
  try{
    const d=await(await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
    renderResults(d);
  }catch(e){
    cont.innerHTML=`<div class="empty"><div class="eico">⚠️</div><p>Error: ${e.message}</p></div>`;
  }
}

function hl(text,q){
  const toks=q.trim().split(/\s+/).filter(Boolean);
  let out=text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  toks.forEach(t=>{
    const re=new RegExp(`(${t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')})`, 'gi');
    out=out.replace(re,'<mark>$1</mark>');
  });
  return out;
}
function fmtB(b){if(b<1024)return b+' B';if(b<1048576)return(b/1024).toFixed(1)+' KB';return(b/1048576).toFixed(1)+' MB'}

function renderResults(data){
  const cont=document.getElementById('results');
  const expt=document.getElementById('exptags');

  if(data.expanded&&data.expanded.length){
    expt.innerHTML=`<span class="exp-lbl">Kata terkait:</span>`
      +data.expanded.map(w=>`<span class="exp-tag">${w}</span>`).join('');
  }

  let html=`<div class="rmeta">
    Ditemukan <strong>${data.results.length}</strong> hasil untuk "<em>${data.query}</em>"
  </div>`;

  if(data.ai_answer){
    // Render markdown bold sederhana
    const fmt=data.ai_answer
      .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
      .replace(/\*\*(.*?)\*\*/g,'<b>$1</b>');
    html+=`<div class="ai-card">
      <div class="ai-head"><div class="ai-dot"></div>Analisis AI — Built-in Engine</div>
      <div class="ai-body">${fmt}</div>
    </div>`;
  }

  if(!data.results.length){
    html+=`<div class="empty"><div class="eico">🔍</div><p>Tidak ada hasil. Coba kata kunci lain atau upload lebih banyak file.</p></div>`;
  } else {
    data.results.forEach((r,i)=>{
      html+=`<div class="rcard" style="animation-delay:${i*.045}s">
        <div class="rc-top">
          <div class="rc-file">📄 ${r.filename}</div>
          <div class="rc-badges">
            <span class="bdg-pg">Halaman ${r.page}</span>
            <span class="bdg-sc">BM25: ${r.score}</span>
          </div>
        </div>
        <div class="rc-snip">...${hl(r.snippet,data.query)}...</div>
        <div class="rc-acts">
          <a class="btn btn-dl" href="/download/${encodeURIComponent(r.filename)}" download>⬇ Download PDF</a>
        </div>
      </div>`;
    });
  }
  cont.innerHTML=html;
}

// ─ File List ───────────────────────────────────────────────────────────────
async function loadFiles(){
  const grid=document.getElementById('fgrid');
  const emp=document.getElementById('fempty');
  const uw=document.getElementById('unwarn');
  grid.innerHTML=`<div class="empty"><div class="spin"></div></div>`;
  try{
    const d=await(await fetch('/api/files')).json();
    if(d.unindexed&&d.unindexed.length){
      uw.style.display='';
      uw.innerHTML=`⚠️ ${d.unindexed.length} file belum di-index: <em>${d.unindexed.join(', ')}</em>
        — <a href="#" style="color:var(--warn);text-decoration:underline" onclick="triggerTrain();return false">Mulai Training</a>`;
    } else uw.style.display='none';

    if(!d.files.length){grid.innerHTML='';emp.style.display='';return}
    emp.style.display='none';
    grid.innerHTML=d.files.map(f=>`
      <div class="fcard">
        <div class="fc-h">
          <div class="fc-ico">📄</div>
          <div>
            <div class="fc-name">${f.filename}</div>
            <div class="fc-meta">${f.page_count} halaman &middot; ${fmtB(f.size)} &middot; ${f.word_count.toLocaleString()} kata</div>
            <div class="fc-meta" style="margin-top:2px">🕐 ${f.indexed_at||'-'}</div>
          </div>
        </div>
        ${f.top_keywords&&f.top_keywords.length
          ?`<div class="fc-kw">${f.top_keywords.slice(0,6).map(k=>`<span class="kw">${k}</span>`).join('')}</div>`:''}
        ${f.summary
          ?`<div class="fc-sum">${f.summary.replace(/</g,'&lt;')}${f.summary.length>=250?'...':''}</div>`:''}
        <div class="rc-acts">
          <a class="btn btn-dl" href="/download/${encodeURIComponent(f.filename)}" download>⬇ Download</a>
          <button class="btn btn-red" onclick="delFile('${f.filename.replace(/'/g,"\\'")}')">🗑 Hapus</button>
        </div>
      </div>
    `).join('');
  }catch(e){grid.innerHTML=`<div class="empty"><div class="eico">⚠️</div><p>${e.message}</p></div>`}
}

async function delFile(fn){
  if(!confirm(`Hapus file "${fn}"?`))return;
  const d=await(await fetch(`/api/delete?file=${encodeURIComponent(fn)}`)).json();
  if(d.deleted){toast('File dihapus');loadFiles();refreshBadge();}
  else toast('Gagal menghapus file');
}

async function triggerTrain(){
  await fetch('/api/train');startPoll();toast('Training dimulai');
}

// ─ Init ────────────────────────────────────────────────────────────────────
refreshBadge();
fetch('/api/status').then(r=>r.json()).then(d=>{if(d.running)startPoll()});
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  DocSearch — AI Pencarian PDF (100% Built-in, Offline)")
    print("=" * 60)
    print(f"  Folder upload : {os.path.abspath(UPLOAD_DIR)}")
    print(f"  URL           : http://localhost:{PORT}")
    print(f"  AI Engine     : BM25 + TF-IDF + Co-occurrence Semantic Graph")
    print(f"  Offline       : Ya (tidak butuh API atau internet)")
    print("=" * 60)

    libs = []
    try: import pdfminer; libs.append("pdfminer.six [OK]")
    except: libs.append("pdfminer.six [tidak ada]")
    try: import PyPDF2; libs.append("PyPDF2 [OK]")
    except: libs.append("PyPDF2 [tidak ada]")
    print(f"  PDF libraries : {', '.join(libs)}")

    if not any("[OK]" in l for l in libs):
        print()
        print("  PERHATIAN: Install salah satu library PDF:")
        print("    pip install pdfminer.six")
        print("    atau: pip install PyPDF2")

    print()

    # Auto-train file yang sudah ada di folder upload
    existing = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    if existing:
        print(f"  Auto-training {len(existing)} file yang sudah ada di folder...")
        threading.Thread(target=train_all_files, daemon=True).start()
    else:
        print("  Belum ada file. Upload PDF via browser untuk memulai.")

    print(f"\n  Server berjalan di http://localhost:{PORT}")
    print("  Tekan Ctrl+C untuk berhenti.\n")

    server = HTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server dihentikan.")