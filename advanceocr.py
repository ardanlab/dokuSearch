#!/usr/bin/env python3
"""
DocSearch — Sistem Pencarian PDF Cerdas
========================================
AI Engine: BM25+ · TF-IDF · Co-occurrence Semantic Graph
         + Stemming Indonesia · Synonym Expansion · Phrase Boost
         + Position-aware Scoring · Multi-field Ranking
         + OCR (Tesseract, Bahasa Indonesia) untuk PDF berbasis gambar

Jalankan : python main.py
Browser  : http://localhost:8000

Dependensi OCR (opsional tapi direkomendasikan untuk PDF scan):
  pip install pytesseract pdf2image pillow
  Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
  Language pack: tesseract-ocr-ind (bahasa Indonesia)
"""

import os, json, re, math, hashlib, threading, time, collections
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse, unquote

# ── Konfigurasi ────────────────────────────────────────────────────────────────
UPLOAD_DIR = "fileupload"
INDEX_FILE = "search_index.json"
HOST, PORT = "0.0.0.0", 8000

# Ambang batas karakter per halaman — jika di bawah ini, halaman dianggap
# "kosong teks" dan akan di-OCR (berguna untuk PDF berbasis gambar/scan).
OCR_THRESHOLD = 80

# Path ke folder bin Poppler (Windows). Isi sesuai lokasi instalasi Poppler.
# Set None jika Poppler sudah ada di PATH sistem (Linux/Mac).
POPPLER_PATH = r"C:\poppler\Library\bin"

# Path ke tesseract.exe (Windows). Isi sesuai lokasi instalasi Tesseract.
# Set None jika Tesseract sudah ada di PATH sistem (Linux/Mac).
TESSERACT_PATH = r"C:\tesseract\tesseract.exe"

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Global State ───────────────────────────────────────────────────────────────
index_lock      = threading.Lock()
training_lock   = threading.Lock()
training_status = {"running": False, "progress": "", "done": False, "error": ""}

# ══════════════════════════════════════════════════════════════════════════════
# KAMUS BAHASA INDONESIA
# ══════════════════════════════════════════════════════════════════════════════

# Stopwords komprehensif Indonesia + Inggris
STOPWORDS = set("""
yang dan di ke dari pada dengan untuk adalah ini itu ada akan juga
sudah atau tidak bisa dalam oleh karena seperti lebih telah dapat
jika maka sehingga namun tetapi harus setelah sebelum antara
kepada tentang sebagai saat ketika setiap selama bahwa
tersebut bagi agar atas bawah melalui terhadap berdasarkan
pasal ayat huruf angka nomor no nr hal halaman bab bagian
saya kamu anda dia mereka kita kami kalian ia nya nya
ini itu sini situ sana sini begini begitu
ya tidak bukan belum sudah pernah selalu sering jarang
sangat amat sekali paling lebih kurang hampir cukup
pun lah kah toh deh dong kok sih nah
jadi lalu kemudian setelah lagi pula bahkan malah
ialah yakni yaitu misalnya contoh misal
per tiap masing setiap segala semua seluruh
ada ialah merupakan adalah termasuk
the a an is are was were be been being have has had do does did
will would could should may might shall can of to in for on with
at by from up about into through during before after above below
between out off over under again further then once here there when
where why how all both each few more most other some such than
too very just because if while although though since until
""".split())

# Imbuhan bahasa Indonesia untuk stemming sederhana
PREFIX_RULES = [
    # Awalan + alomorf
    ("meng", ""), ("meny", "s"), ("mem", ""), ("men", ""), ("me", ""),
    ("peng", ""), ("peny", "s"), ("pem", ""), ("pen", ""), ("pe", ""),
    ("ber", ""), ("be", ""),
    ("ter", ""), ("te", ""),
    ("ke", ""), ("se", ""),
    ("di", ""), ("ku", ""), ("kau", ""),
]
SUFFIX_RULES = ["kan", "an", "i", "nya", "lah", "kah", "ku", "mu"]

# Sinonim & padanan kata Indonesia — untuk query expansion
SYNONYM_MAP = {
    # Dokumen & teks
    "dokumen": ["berkas", "surat", "arsip", "file", "rekaman"],
    "surat": ["dokumen", "pesan", "nota", "korespondensi"],
    "laporan": ["laporan", "ringkasan", "rekap", "ikhtisar", "resume"],
    "data": ["informasi", "fakta", "angka", "rekaman"],
    "informasi": ["data", "keterangan", "penjelasan", "uraian"],
    # Orang & organisasi
    "perusahaan": ["badan", "instansi", "lembaga", "organisasi", "firma", "korporasi"],
    "pemerintah": ["negara", "instansi", "lembaga", "badan", "dinas"],
    "pegawai": ["karyawan", "staf", "pekerja", "tenaga kerja", "aparatur"],
    "pimpinan": ["direktur", "kepala", "manajer", "atasan", "ketua", "pejabat"],
    # Keuangan
    "biaya": ["harga", "tarif", "ongkos", "anggaran", "dana", "iuran"],
    "anggaran": ["biaya", "dana", "alokasi", "pendanaan", "pagu"],
    "pendapatan": ["pemasukan", "penghasilan", "revenue", "income"],
    "pengeluaran": ["biaya", "belanja", "pembayaran", "ongkos"],
    "pajak": ["retribusi", "pungutan", "bea", "iuran"],
    # Hukum & regulasi
    "peraturan": ["aturan", "regulasi", "ketentuan", "kebijakan", "pedoman"],
    "kebijakan": ["peraturan", "aturan", "kebijaksanaan", "strategi"],
    "hukum": ["hukum", "undang-undang", "peraturan", "regulasi", "kaidah"],
    "kontrak": ["perjanjian", "akad", "kesepakatan", "perikatan", "kontrak"],
    "sanksi": ["hukuman", "denda", "tindakan", "penalti"],
    # Proses & kegiatan
    "rapat": ["pertemuan", "diskusi", "musyawarah", "sidang", "forum"],
    "kegiatan": ["aktivitas", "program", "agenda", "acara", "rencana"],
    "pelaksanaan": ["implementasi", "penerapan", "realisasi", "eksekusi"],
    "pengajuan": ["permohonan", "permintaan", "proposal", "usulan"],
    # Waktu
    "tahunan": ["per tahun", "setiap tahun", "annual"],
    "bulanan": ["per bulan", "setiap bulan", "monthly"],
    "tanggal": ["tgl", "tertanggal", "tertanggal"],
    # Umum
    "cara": ["metode", "teknik", "prosedur", "langkah", "mekanisme"],
    "syarat": ["persyaratan", "ketentuan", "kriteria", "kualifikasi"],
    "hasil": ["output", "keluaran", "produk", "capaian", "luaran"],
    "tujuan": ["sasaran", "target", "goal", "maksud", "objektif"],
    "masalah": ["permasalahan", "kendala", "hambatan", "isu", "problematika"],
    "solusi": ["pemecahan", "penyelesaian", "jawaban", "cara"],
    "penting": ["krusial", "vital", "utama", "pokok", "esensial"],
    "baru": ["terbaru", "terkini", "mutakhir", "modern"],
    "baik": ["bagus", "layak", "optimal", "berkualitas"],
}

def build_reverse_synonym():
    rev = collections.defaultdict(set)
    for k, vals in SYNONYM_MAP.items():
        rev[k].add(k)
        for v in vals:
            rev[v].add(k)
            rev[v].update(vals)
    return {k: list(v - {k}) for k, v in rev.items()}

REVERSE_SYNONYM = build_reverse_synonym()


# ══════════════════════════════════════════════════════════════════════════════
# OCR HELPER — Tesseract Bahasa Indonesia
# ══════════════════════════════════════════════════════════════════════════════

def _check_ocr_available() -> tuple:
    """Periksa apakah library OCR tersedia. Kembalikan (pytesseract, pdf2image)."""
    pt, p2i = None, None
    try:
        import pytesseract as _pt
        # Set path ke tesseract.exe secara eksplisit (untuk Windows)
        if TESSERACT_PATH:
            _pt.pytesseract.tesseract_cmd = TESSERACT_PATH
        pt = _pt
    except ImportError:
        pass
    try:
        from pdf2image import convert_from_path as _cfp
        p2i = _cfp
    except ImportError:
        pass
    return pt, p2i


def _ocr_page_image(pil_image, pytesseract) -> str:
    """
    Jalankan OCR pada satu objek PIL.Image.
    Prioritas bahasa: Indonesia (ind) lalu fallback ke English (eng).
    Tesseract config: mode halaman = otomatis (PSM 3), OEM LSTM.
    """
    custom_cfg = r"--oem 1 --psm 3"

    # Coba dengan bahasa Indonesia terlebih dahulu
    try:
        text = pytesseract.image_to_string(
            pil_image,
            lang="ind+eng",          # Indonesia utama, Inggris sebagai pendukung
            config=custom_cfg
        )
        return fix_pdf_text(text)
    except pytesseract.TesseractError:
        pass

    # Fallback: hanya Inggris jika language pack Indonesia tidak ada
    try:
        text = pytesseract.image_to_string(
            pil_image,
            lang="eng",
            config=custom_cfg
        )
        return fix_pdf_text(text)
    except Exception:
        return ""


def ocr_pdf(filepath: str, pytesseract, convert_from_path) -> list:
    """
    Konversi seluruh halaman PDF ke gambar lalu OCR satu per satu.
    Digunakan sebagai fallback penuh ketika pdfminer/PyPDF2 gagal total,
    atau dipanggil per-halaman dari extract_pdf_text untuk halaman kosong.

    Returns: list of {"page": N, "text": str}
    """
    pages = []
    try:
        # DPI 300 memberikan keseimbangan baik antara akurasi OCR dan kecepatan
        images = convert_from_path(filepath, dpi=300, poppler_path=POPPLER_PATH)
        for pnum, img in enumerate(images, 1):
            text = _ocr_page_image(img, pytesseract)
            pages.append({"page": pnum, "text": text.strip()})
    except Exception as e:
        print(f"[OCR] Gagal konversi PDF ke gambar: {e}")
    return pages


def ocr_single_page(filepath: str, page_number: int,
                    pytesseract, convert_from_path) -> str:
    """
    OCR satu halaman tertentu dari PDF (berbasis nomor halaman, 1-indexed).
    Digunakan untuk melengkapi halaman yang teksnya kurang (di bawah threshold).
    """
    try:
        images = convert_from_path(
            filepath,
            dpi=300,
            first_page=page_number,
            last_page=page_number,
            poppler_path=POPPLER_PATH
        )
        if images:
            return _ocr_page_image(images[0], pytesseract).strip()
    except Exception as e:
        print(f"[OCR] Gagal OCR halaman {page_number}: {e}")
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# EKSTRAKSI PDF (dengan OCR fallback per-halaman)
# ══════════════════════════════════════════════════════════════════════════════

def extract_pdf_text(filepath: str) -> list:
    """
    Ekstrak teks dari PDF dengan pipeline bertingkat:

    1. pdfminer.six  — ekstraksi teks vektor terbaik
    2. PyPDF2        — fallback jika pdfminer tidak tersedia/gagal
    3. Raw binary    — fallback minimal (jarang dipakai)

    Setelah tahap 1/2/3, setiap halaman diperiksa:
    - Jika teks halaman < OCR_THRESHOLD karakter → halaman dianggap berbasis
      gambar, lalu di-OCR menggunakan Tesseract (bahasa Indonesia).
    - Jika SEMUA halaman gagal mendapat teks → OCR dijalankan untuk seluruh PDF.

    Library OCR diinisialisasi sekali dan hanya saat diperlukan.
    """
    pages = []
    pytesseract, convert_from_path = _check_ocr_available()
    ocr_available = bool(pytesseract and convert_from_path)

    # ── Tahap 1: pdfminer ──────────────────────────────────────────────────
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer
        for pnum, layout in enumerate(extract_pages(filepath), 1):
            texts = []
            for el in layout:
                if isinstance(el, LTTextContainer):
                    t = fix_pdf_text(el.get_text())
                    texts.append(t)
            page_text = " ".join(texts).strip()
            pages.append({"page": pnum, "text": page_text})

        # Per-halaman OCR untuk halaman yang teksnya sangat sedikit
        if ocr_available:
            for i, pg in enumerate(pages):
                if len(pg["text"]) < OCR_THRESHOLD:
                    print(f"[OCR] Halaman {pg['page']} teks pendek "
                          f"({len(pg['text'])} kar) → OCR...")
                    ocr_text = ocr_single_page(
                        filepath, pg["page"], pytesseract, convert_from_path
                    )
                    if ocr_text:
                        # Gabungkan teks asli (jika ada) dengan hasil OCR
                        combined = (pg["text"] + " " + ocr_text).strip()
                        pages[i]["text"] = combined
                        pages[i]["ocr"] = True

        return pages

    except ImportError:
        pass
    except Exception as e:
        print(f"[pdfminer] {e}")

    # ── Tahap 2: PyPDF2 ────────────────────────────────────────────────────
    try:
        import PyPDF2
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages, 1):
                raw = page.extract_text() or ""
                pages.append({"page": i, "text": fix_pdf_text(raw).strip()})

        if ocr_available:
            for i, pg in enumerate(pages):
                if len(pg["text"]) < OCR_THRESHOLD:
                    print(f"[OCR] Halaman {pg['page']} (PyPDF2) teks pendek → OCR...")
                    ocr_text = ocr_single_page(
                        filepath, pg["page"], pytesseract, convert_from_path
                    )
                    if ocr_text:
                        combined = (pg["text"] + " " + ocr_text).strip()
                        pages[i]["text"] = combined
                        pages[i]["ocr"] = True

        return pages

    except ImportError:
        pass
    except Exception as e:
        print(f"[PyPDF2] {e}")

    # ── Tahap 3: OCR penuh (jika semua metode teks gagal) ─────────────────
    if ocr_available:
        print(f"[OCR] Tidak ada library teks PDF — OCR penuh untuk: {filepath}")
        ocr_pages = ocr_pdf(filepath, pytesseract, convert_from_path)
        if ocr_pages:
            return ocr_pages

    # ── Tahap 4: Raw binary fallback ───────────────────────────────────────
    try:
        with open(filepath, "rb") as f:
            raw = f.read().decode("latin-1", errors="ignore")
        chunks = re.findall(r"BT(.*?)ET", raw, re.DOTALL)
        text   = re.sub(r"\s+", " ", " ".join(chunks)).strip()
        pages.append({"page": 1, "text": text or "[Tidak bisa membaca teks PDF]"})
    except Exception as e:
        pages.append({"page": 1, "text": f"[Error: {e}]"})

    return pages


def fix_pdf_text(text: str) -> str:
    """Perbaiki artefak umum pada teks hasil ekstraksi PDF."""
    if not text:
        return text
    # Gabungkan kata yang terpotong di akhir baris (mis. "da-\nta")
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    # Ganti newline tunggal dengan spasi, tapi jaga paragraf ganda
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # Perbaiki spasi berlebih
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # Perbaiki karakter yang sering rusak pada PDF Indonesia
    replacements = {
        '\x00': '', '\uf0b7': '•', '\uf0d8': '◊',
        '\u2019': "'", '\u2018': "'", '\u201c': '"', '\u201d': '"',
        '\u2013': '-', '\u2014': '-',
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text.strip()


def file_hash(filepath: str) -> str:
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# STEMMER INDONESIA (Algoritma Nazief-Adriani disederhanakan)
# ══════════════════════════════════════════════════════════════════════════════

# Kamus kata dasar — kata-kata umum yang TIDAK perlu di-stem
BASE_WORDS = set("""
anak air alam alat alam arah atur
badan baru batas bagi buat buku bukti
cara cari cerita cukup
dalam data dasar daya dukung
faktor form
guna
hal hasil hak harga hidup
ini itu
jalan jenis jual jadwal jumlah
kerja kota kualitas keadaan kondisi kini
laporan lain lokasi langkah
maka masalah manfaat mata modal
nama nilai
orang oleh
pihak proses pola program pasang pasar
rencana ruang rata
sarana sistem sosial sumber sampai standar
tata tugas tingkat teknis tempat tujuan
unit utama unsur uraian
waktu warga wilayah
""".split())

_stem_cache = {}

def stem_id(word: str) -> str:
    """Stemmer sederhana bahasa Indonesia."""
    if word in _stem_cache:
        return _stem_cache[word]

    original = word
    if len(word) <= 3 or word in BASE_WORDS:
        return word

    # Strip suffix
    stemmed = word
    for suf in SUFFIX_RULES:
        if stemmed.endswith(suf) and len(stemmed) - len(suf) >= 3:
            stemmed = stemmed[:-len(suf)]
            break

    # Strip prefix
    for pref, replace in PREFIX_RULES:
        if stemmed.startswith(pref) and len(stemmed) - len(pref) + len(replace) >= 3:
            candidate = replace + stemmed[len(pref):]
            if len(candidate) >= 3:
                stemmed = candidate
                break

    result = stemmed if len(stemmed) >= 3 else original
    _stem_cache[original] = result
    return result


# ══════════════════════════════════════════════════════════════════════════════
# TOKENIZER
# ══════════════════════════════════════════════════════════════════════════════

def normalize_text(text: str) -> str:
    """Normalisasi teks Indonesia sebelum tokenisasi."""
    text = text.lower()
    # Pertahankan tanda hubung dalam kata majemuk
    text = re.sub(r'(\w)-(\w)', r'\1_\2', text)
    # Hapus angka berdiri sendiri tapi pertahankan alfanumerik
    text = re.sub(r'\b\d{1,2}\b', ' ', text)   # angka 1-2 digit berdiri sendiri
    # Normalisasi tanda baca
    text = re.sub(r'[^\w\s_]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def tokenize(text: str, remove_stop=True, do_stem=True) -> list:
    """Tokenisasi dengan stemming dan filter stopwords."""
    norm = normalize_text(text)
    # Pulihkan tanda hubung
    norm = norm.replace('_', '-')
    tokens = re.findall(r'\b[a-z\u00C0-\u024F][a-z\u00C0-\u024F\-]{1,}\b', norm)

    result = []
    for t in tokens:
        # Hapus tanda hubung untuk pemrosesan
        t_clean = t.replace('-', '')
        if len(t_clean) < 2:
            continue
        if remove_stop and t_clean in STOPWORDS:
            continue
        if do_stem:
            t_clean = stem_id(t_clean)
        if len(t_clean) >= 2 and (not remove_stop or t_clean not in STOPWORDS):
            result.append(t_clean)

    return result


def tokenize_phrases(text: str) -> list:
    """Ekstrak frasa (n-gram 2-3 kata) yang bermakna."""
    tokens = tokenize(text, remove_stop=True, do_stem=False)
    bi  = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
    tri = [f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}" for i in range(len(tokens)-2)]
    return tokens + bi + tri


def ngrams(tokens: list, n: int) -> list:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


# ══════════════════════════════════════════════════════════════════════════════
# BM25+ (Peningkatan dari BM25 standar)
# ══════════════════════════════════════════════════════════════════════════════

class BM25Plus:
    """
    BM25+ — versi lebih akurat dari BM25 standar.
    Menambahkan lower-bound δ untuk mencegah IDF negatif
    dan memberi penghargaan pada dokumen yang mengandung term lebih banyak.
    """

    def __init__(self, k1=1.5, b=0.75, delta=0.5):
        self.k1    = k1
        self.b     = b
        self.delta = delta  # BM25+ lower bound
        self.corpus   = []
        self.doc_meta = []
        self.idf      = {}
        self.avgdl    = 0
        self.N        = 0

    def fit(self, documents: list, meta: list):
        self.corpus   = documents
        self.doc_meta = meta
        self.N        = len(documents)
        self.avgdl    = sum(len(d) for d in documents) / max(self.N, 1)

        df = collections.Counter()
        for doc in documents:
            for tok in set(doc):
                df[tok] += 1

        self.idf = {}
        for tok, freq in df.items():
            # Robertson-Spärck Jones IDF
            self.idf[tok] = math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))

    def score(self, query_tokens: list, doc_tokens: list) -> float:
        dl = len(doc_tokens)
        tf = collections.Counter(doc_tokens)
        sc = 0.0
        for q in query_tokens:
            if q not in self.idf:
                continue
            f   = tf.get(q, 0)
            idf = self.idf[q]
            # BM25+ formula
            num = f * (self.k1 + 1)
            den = f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
            sc += idf * (self.delta + num / max(den, 1e-9))
        return sc

    def search(self, query_tokens: list, stemmed_tokens: list, top_n=15) -> list:
        if not query_tokens or not self.corpus:
            return []

        # Phrase bonus — bigram exact match
        qbigrams = set(ngrams(query_tokens, 2))
        qtrigrams = set(ngrams(query_tokens, 3))

        results = []
        for i, doc_tokens in enumerate(self.corpus):
            sc = self.score(query_tokens, doc_tokens)

            # Bonus untuk stem yang cocok
            if stemmed_tokens:
                sc += self.score(stemmed_tokens, doc_tokens) * 0.4

            # Phrase matching bonus
            dbigrams  = set(ngrams(doc_tokens, 2))
            dtrigrams = set(ngrams(doc_tokens, 3))
            sc += len(qbigrams  & dbigrams)  * 2.5
            sc += len(qtrigrams & dtrigrams) * 4.0

            if sc > 0:
                results.append((sc, self.doc_meta[i]))

        results.sort(key=lambda x: x[0], reverse=True)
        return [(round(sc, 4), m) for sc, m in results[:top_n]]


# ══════════════════════════════════════════════════════════════════════════════
# SEMANTIC GRAPH + QUERY EXPANSION
# ══════════════════════════════════════════════════════════════════════════════

class SemanticGraph:
    """
    Co-occurrence graph dengan pembobotan jarak:
    kata yang berdekatan mendapat bobot lebih tinggi.
    Dikombinasikan dengan kamus sinonim Indonesia.
    """

    def __init__(self, window=8):
        self.window  = window
        self.cooc    = collections.defaultdict(collections.Counter)
        self.trained = False

    def fit(self, all_token_lists: list):
        for tokens in all_token_lists:
            n = len(tokens)
            for i, tok in enumerate(tokens):
                start = max(0, i - self.window)
                end   = min(n, i + self.window + 1)
                for j in range(start, end):
                    if j == i:
                        continue
                    other  = tokens[j]
                    # Bobot berbanding terbalik dengan jarak
                    weight = 1.0 / (abs(j - i) + 1)
                    self.cooc[tok][other] += weight
        self.trained = True

    def expand_query(self, query_tokens: list, top_k=6) -> list:
        """Perluas query dengan kata terkait dari corpus + sinonim kamus."""
        extra = collections.Counter()

        # Co-occurrence dari corpus
        if self.trained:
            for tok in query_tokens:
                for related, weight in self.cooc.get(tok, {}).items():
                    if related not in query_tokens and related not in STOPWORDS:
                        extra[related] += weight

        # Sinonim dari kamus (prioritas tinggi)
        synonym_words = []
        for tok in query_tokens:
            # Cek sinonim langsung
            syns = REVERSE_SYNONYM.get(tok, [])
            synonym_words.extend(syns[:3])
            # Cek stem dari sinonim
            tok_stem = stem_id(tok)
            syns2 = REVERSE_SYNONYM.get(tok_stem, [])
            synonym_words.extend(syns2[:2])

        # Gabungkan hasil
        cooc_top = [w for w, _ in extra.most_common(top_k)]
        combined = list(dict.fromkeys(synonym_words + cooc_top))
        return combined[:top_k + 3]


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARIZER EXTRACTIVE (diperbaiki untuk Bahasa Indonesia)
# ══════════════════════════════════════════════════════════════════════════════

class SmartSummarizer:
    """
    Ringkasan extractive berbasis:
    - TF-IDF lokal per dokumen
    - Posisi kalimat (awal & akhir lebih penting)
    - Panjang kalimat optimal
    - Kepadatan kata kunci
    """

    # Frasa penanda kalimat penting dalam dokumen Indonesia
    IMPORTANT_MARKERS = re.compile(
        r'\b(bertujuan|berfungsi|berisi|memuat|menjelaskan|menerangkan|'
        r'menyatakan|menetapkan|mengatur|dimaksud|dimaksudkan|'
        r'terdiri dari|meliputi|mencakup|antara lain|'
        r'kesimpulan|ringkasan|pokok|inti|penting|utama|'
        r'harus|wajib|dilarang|diperbolehkan|diatur)\b',
        re.I
    )

    def summarize(self, text: str, max_sentences=4) -> str:
        # Pisahkan kalimat (termasuk pola kalimat Indonesia)
        sentences = re.split(r'(?<=[.!?;])\s+(?=[A-Z\u00C0-\u024F])', text.strip())
        sentences = [s.strip() for s in sentences if len(s.split()) >= 6]

        if not sentences:
            # Fallback: ambil 300 karakter pertama yang bermakna
            clean = re.sub(r'\s+', ' ', text).strip()
            return clean[:300] + ('...' if len(clean) > 300 else '')

        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        # TF-IDF lokal
        all_toks = tokenize(" ".join(sentences))
        freq     = collections.Counter(all_toks)
        total    = max(sum(freq.values()), 1)
        n_sents  = len(sentences)

        scored = []
        for i, sent in enumerate(sentences):
            toks   = tokenize(sent)
            if not toks:
                continue

            # Skor TF-IDF
            tfidf = sum(freq[t] / total * math.log(n_sents / max(
                sum(1 for s in sentences if t in s), 1) + 1)
                for t in toks) / len(toks)

            # Skor posisi: kalimat pertama & terakhir lebih penting
            pos = i / max(n_sents - 1, 1)
            pos_score = 1.0 - 0.4 * abs(pos - 0.0)  # favorit awal
            if i >= n_sents - 2:
                pos_score += 0.2  # bonus kalimat akhir

            # Skor panjang optimal (15–35 kata)
            nw = len(toks)
            len_score = min(nw, 35) / 35 if nw <= 35 else 35 / nw

            # Bonus kata penanda penting
            marker_bonus = 0.3 if self.IMPORTANT_MARKERS.search(sent) else 0.0

            final = tfidf * 0.45 + pos_score * 0.25 + len_score * 0.15 + marker_bonus * 0.15
            scored.append((final, i, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = sorted(scored[:max_sentences], key=lambda x: x[1])
        return " ".join(s for _, _, s in top)


# ══════════════════════════════════════════════════════════════════════════════
# ANSWER EXTRACTOR (Ditingkatkan)
# ══════════════════════════════════════════════════════════════════════════════

class AnswerExtractor:

    def __init__(self, summarizer: SmartSummarizer):
        self.summarizer = summarizer

    def extract(self, query: str, bm25_results: list, index: dict) -> str:
        if not bm25_results:
            return "Tidak ditemukan konten yang relevan dengan pencarian Anda."

        query_tokens = set(tokenize(query, do_stem=True))
        query_raw    = set(tokenize(query, do_stem=False))

        # Kelompokkan hasil per dokumen
        by_doc = collections.defaultdict(list)
        for score, meta in bm25_results:
            by_doc[meta["filename"]].append((score, meta))

        answers = []
        for fn, items in list(by_doc.items())[:3]:
            items.sort(key=lambda x: x[0], reverse=True)
            best_score = items[0][0]
            best_meta  = items[0][1]
            all_pages  = [m["page"] for _, m in items]

            # Cari kalimat terbaik dari semua halaman relevan
            best_sent, best_sc = "", -1
            best_context       = ""
            for _, meta in items[:3]:
                sentences = re.split(r'(?<=[.!?])\s+', meta["text"])
                for j, sent in enumerate(sentences):
                    stoks   = set(tokenize(sent, do_stem=True))
                    stoks_r = set(tokenize(sent, do_stem=False))
                    overlap = len((query_tokens | query_raw) & (stoks | stoks_r))
                    if overlap > best_sc:
                        best_sc   = overlap
                        best_sent = sent.strip()
                        # Ambil konteks kalimat sekitar
                        ctx_start = max(0, j-1)
                        ctx_end   = min(len(sentences), j+2)
                        best_context = " ".join(sentences[ctx_start:ctx_end]).strip()

            summary = self.summarizer.summarize(best_meta["text"], max_sentences=2)

            answers.append({
                "filename"    : fn,
                "pages"       : all_pages,
                "best_sentence": best_sent,
                "context"     : best_context,
                "summary"     : summary,
                "score"       : best_score,
                "page_count"  : best_meta.get("page_count", 0),
                "word_count"  : best_meta.get("word_count", 0),
            })

        # Susun narasi jawaban
        lines = [f"Ditemukan {len(bm25_results)} hasil relevan untuk \"{query}\":\n"]

        for i, a in enumerate(answers, 1):
            pg_str = (", ".join(f"Hal. {p}" for p in sorted(set(a['pages']))[:4]))
            lines.append(f"[{i}] **{a['filename']}** ({pg_str})")

            if a["context"] and len(a["context"]) > 20:
                ctx = a["context"][:320]
                lines.append(f"   ❝ {ctx}{'...' if len(a['context']) > 320 else ''}")

            if a["summary"] and len(a["summary"]) > 20:
                lines.append(f"   📋 {a['summary'][:280]}")

            lines.append("")

        return "\n".join(lines)


# ── Objek AI global ─────────────────────────────────────────────────────────
bm25_engine      = BM25Plus()
semantic_graph   = SemanticGraph()
summarizer_obj   = SmartSummarizer()
answer_extractor = AnswerExtractor(summarizer_obj)
engine_lock      = threading.Lock()


def rebuild_engine(index: dict):
    docs, metas, all_tl = [], [], []
    for filename, doc in index.get("files", {}).items():
        for page in doc.get("pages", []):
            text = page.get("text", "")
            toks = tokenize(text, do_stem=True)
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

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Ekstraksi teks + OCR (jika perlu): {filename}..."
            pages     = extract_pdf_text(filepath)
            full_text = "\n".join(p["text"] for p in pages)

            # Hitung berapa halaman yang melalui OCR
            ocr_count = sum(1 for p in pages if p.get("ocr"))
            if ocr_count:
                training_status["progress"] = (
                    f"[{i+1}/{len(pdf_files)}] OCR selesai ({ocr_count} hal diproses): {filename}..."
                )

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Analisis AI (BM25+, Stemming, Sinonim): {filename}..."

            summary  = summ.summarize(full_text, max_sentences=4)

            # Top keyword menggunakan stemming untuk deduplication
            raw_toks  = tokenize(full_text, remove_stop=True, do_stem=False)
            stem_toks = tokenize(full_text, remove_stop=True, do_stem=True)
            stem_freq = collections.Counter(stem_toks)

            # Kembalikan ke bentuk asli untuk display
            raw_to_stem = {}
            for r in raw_toks:
                s = stem_id(r)
                raw_to_stem.setdefault(s, []).append(r)

            top_kw = []
            for stem, _ in stem_freq.most_common(15):
                candidates = raw_to_stem.get(stem, [stem])
                display    = max(candidates, key=lambda w: (len(w), candidates.count(w)))
                if display not in top_kw:
                    top_kw.append(display)
                if len(top_kw) >= 10:
                    break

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
                "word_count":   len(raw_toks),
                "ocr_pages":    ocr_count,
            }

            with index_lock:
                index["files"][filename] = entry
                index["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_index(index)

            training_status["progress"] = f"[{i+1}/{len(pdf_files)}] Selesai: {filename}"

        training_status["progress"] = "Membangun AI engine (BM25+ · Stemming · Semantic Graph)..."
        with index_lock:
            snap = load_index()
        rebuild_engine(snap)

        training_status.update({
            "running": False, "done": True,
            "progress": f"Selesai! {len(pdf_files)} file diproses — AI engine siap."
        })

    except Exception as e:
        import traceback
        training_status.update({
            "running": False, "done": True,
            "error": str(e),
            "progress": f"Error: {e}"
        })
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# SEARCH
# ══════════════════════════════════════════════════════════════════════════════

def _best_snippet(text: str, query_tokens: list, max_len=480) -> str:
    """Cari penggalan teks yang paling relevan dengan query."""
    words = text.split()
    if len(words) <= 70:
        return text[:max_len]

    qt_set  = set(query_tokens)
    window  = 70
    best_start, best_score = 0, 0

    for i in range(len(words) - window + 1):
        chunk = words[i:i+window]
        sc    = sum(1 for w in chunk if stem_id(w.lower().strip('.,;:')) in qt_set)
        # Bonus untuk kata yang muncul di awal window
        sc   += sum(0.5 for w in chunk[:15] if stem_id(w.lower().strip('.,;:')) in qt_set)
        if sc > best_score:
            best_score, best_start = sc, i

    snippet = " ".join(words[best_start: best_start + window])
    return snippet[:max_len]


def smart_search(query: str, top_n=12) -> dict:
    with index_lock:
        index = load_index()

    if not index.get("files"):
        return {"results": [], "ai_answer": "Belum ada file yang di-index.", "query": query, "expanded": []}

    # Tokenisasi query dengan dan tanpa stemming
    qtoks_raw  = tokenize(query, remove_stop=True, do_stem=False)
    qtoks_stem = tokenize(query, remove_stop=True, do_stem=True)

    # Query expansion: sinonim + co-occurrence
    with engine_lock:
        expanded = semantic_graph.expand_query(qtoks_stem, top_k=5)

    # Gabungkan semua token untuk pencarian
    all_qtoks = list(dict.fromkeys(qtoks_stem + [stem_id(e) for e in expanded]))

    with engine_lock:
        raw = bm25_engine.search(all_qtoks, qtoks_stem, top_n=top_n * 2)

    # Deduplicate per (filename, page) — simpan skor tertinggi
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
            "snippet":    _best_snippet(meta["text"], qtoks_stem),
            "score":      score,
            "size":       meta["size"],
            "word_count": meta["word_count"],
            "page_count": meta["page_count"],
            "indexed_at": meta["indexed_at"],
            "summary":    meta["summary"],
        })

    with engine_lock:
        ai_answer = answer_extractor.extract(query, deduped, index)

    return {
        "results":  results,
        "ai_answer": ai_answer,
        "query":    query,
        "expanded": expanded[:6],
        "qtoks":    qtoks_raw,
    }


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
                    "ocr_pages":    doc.get("ocr_pages", 0),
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
                self.send_json({"results": [], "ai_answer": "", "query": "", "expanded": [], "qtoks": []})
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
# HTML FRONTEND — Desain Diperbarui
# ══════════════════════════════════════════════════════════════════════════════

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocSearch — Pencarian Dokumen Cerdas</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --bg:      #05070e;
  --surf:    #0a0d18;
  --card:    #0e1220;
  --card2:   #121729;
  --border:  #1c2236;
  --border2: #222a42;
  --accent:  #4f8ef7;
  --accent2: #8b6cf7;
  --accent3: #3ecf8e;
  --warn:    #f59e0b;
  --red:     #f04e4e;
  --text:    #e2e8f5;
  --text2:   #9ba8c4;
  --text3:   #606a84;
  --font:    'Plus Jakarta Sans', sans-serif;
  --mono:    'JetBrains Mono', monospace;
  --r:       10px;
  --rlg:     14px;
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--font);
  font-size: 13.5px;
  line-height: 1.65;
  min-height: 100vh;
}

/* ─ Layout ─────────────────────────────────────── */
.shell {
  display: grid;
  grid-template-columns: 240px 1fr;
  min-height: 100vh;
}

/* ─ Sidebar ──────────────────────────────────────*/
.sidebar {
  background: var(--surf);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
  overflow-x: hidden;
}
.logo {
  padding: 22px 16px 16px;
  border-bottom: 1px solid var(--border);
}
.logo-mark {
  display: flex;
  align-items: center;
  gap: 9px;
  margin-bottom: 4px;
}
.logo-icon {
  width: 32px; height: 32px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 16px; flex-shrink: 0;
}
.logo h1 {
  font-size: 1.25rem;
  font-weight: 800;
  letter-spacing: -.4px;
  color: var(--text);
}
.logo p {
  font-size: 10.5px;
  color: var(--text3);
  letter-spacing: .2px;
}

.nav { padding: 12px 8px 0; }
.nav-label {
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 1.6px;
  text-transform: uppercase;
  color: var(--text3);
  padding: 0 8px 8px;
}
.navbtn {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  padding: 9px 10px;
  border-radius: var(--r);
  border: none;
  background: transparent;
  color: var(--text2);
  font-family: var(--font);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all .16s;
  text-align: left;
  position: relative;
}
.navbtn:hover { background: var(--card); color: var(--text); }
.navbtn.on {
  background: rgba(79,142,247,.12);
  color: var(--accent);
  font-weight: 600;
}
.navbtn.on::before {
  content: '';
  position: absolute;
  left: 0; top: 20%; bottom: 20%;
  width: 2.5px;
  background: var(--accent);
  border-radius: 0 3px 3px 0;
}
.navbtn .ico { font-size: 14px; width: 20px; text-align: center; flex-shrink: 0; }

/* Engine badge */
.engine-box {
  margin: 10px 8px 0;
  padding: 11px 13px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r);
}
.eb-title {
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 1.4px;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 9px;
}
.eb-item {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  color: var(--text2);
  padding: 3px 0;
}
.eb-dot {
  width: 4px; height: 4px;
  border-radius: 50%;
  background: var(--accent3);
  flex-shrink: 0;
}
.eb-tag {
  margin-left: auto;
  font-size: 9px;
  padding: 1px 6px;
  border-radius: 4px;
  background: rgba(79,142,247,.15);
  color: var(--accent);
  font-weight: 600;
}

/* Upload */
.upload-wrap {
  margin-top: auto;
  padding: 10px 8px 14px;
  border-top: 1px solid var(--border);
}
.dropzone {
  border: 1.5px dashed var(--border2);
  border-radius: var(--r);
  padding: 16px 12px;
  text-align: center;
  cursor: pointer;
  transition: all .2s;
  position: relative;
  background: transparent;
}
.dropzone:hover, .dropzone.drag {
  border-color: var(--accent);
  background: rgba(79,142,247,.06);
}
.dropzone input {
  position: absolute; inset: 0; opacity: 0; cursor: pointer;
}
.dz-icon { font-size: 22px; margin-bottom: 4px; }
.dz-strong { color: var(--accent); font-size: 12px; font-weight: 600; }
.dz-sub { font-size: 10.5px; color: var(--text3); margin-top: 2px; }

.tbar {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r);
  padding: 10px 12px;
  margin-top: 8px;
  display: none;
}
.tbar.show { display: block; }
.tbl { font-size: 10px; color: var(--accent); font-weight: 600; margin-bottom: 5px; letter-spacing: .3px; }
.tbm { font-size: 11px; color: var(--text2); line-height: 1.5; word-break: break-all; }
.track { height: 2px; background: var(--border); border-radius: 2px; margin-top: 8px; overflow: hidden; }
.fill {
  height: 100%;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  animation: indeterminate 2s ease-in-out infinite;
}
@keyframes indeterminate {
  0%   { width: 5%; margin-left: 0; }
  50%  { width: 60%; margin-left: 20%; }
  100% { width: 5%; margin-left: 95%; }
}

/* ─ Main ─────────────────────────────────────────*/
.main { display: flex; flex-direction: column; min-height: 100vh; }
.topbar {
  padding: 14px 26px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
  background: var(--surf);
}
.topbar h2 { font-size: 1rem; font-weight: 700; letter-spacing: -.2px; }
.chip {
  font-size: 10px;
  padding: 3px 10px;
  border-radius: 100px;
  font-weight: 700;
  letter-spacing: .3px;
}
.chip-blue  { background: rgba(79,142,247,.15); color: var(--accent); }
.chip-green { background: rgba(62,207,142,.12); color: var(--accent3); }

.page { display: none; flex: 1; padding: 24px 26px; overflow-y: auto; }
.page.on { display: block; }

/* ─ Search Page ──────────────────────────────────*/
.hero {
  max-width: 640px;
  margin: 4px auto 22px;
  text-align: center;
}
.hero h2 {
  font-size: 1.9rem;
  font-weight: 800;
  line-height: 1.2;
  margin-bottom: 8px;
  letter-spacing: -.5px;
}
.hero h2 em {
  background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  font-style: normal;
}
.hero p { font-size: 13px; color: var(--text2); }
.hero-pills {
  display: flex;
  justify-content: center;
  gap: 6px;
  margin-top: 10px;
  flex-wrap: wrap;
}
.hero-pill {
  font-size: 10.5px;
  padding: 3px 10px;
  border-radius: 100px;
  border: 1px solid var(--border2);
  color: var(--text3);
  cursor: pointer;
  transition: all .16s;
}
.hero-pill:hover {
  border-color: var(--accent);
  color: var(--accent);
  background: rgba(79,142,247,.07);
}

.sbar {
  display: flex;
  max-width: 640px;
  margin: 0 auto 8px;
  background: var(--card);
  border: 1.5px solid var(--border2);
  border-radius: var(--rlg);
  overflow: hidden;
  transition: border-color .18s, box-shadow .18s;
}
.sbar:focus-within {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(79,142,247,.1);
}
.sbar input {
  flex: 1;
  padding: 13px 16px;
  background: transparent;
  border: none;
  color: var(--text);
  font-family: var(--font);
  font-size: 13.5px;
  outline: none;
}
.sbar input::placeholder { color: var(--text3); }
.sbtn {
  padding: 0 20px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  border: none;
  color: #fff;
  font-family: var(--font);
  font-size: 13px;
  font-weight: 700;
  cursor: pointer;
  transition: opacity .18s;
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}
.sbtn:hover { opacity: .88; }

/* Expanded keywords row */
.exp-row {
  max-width: 640px;
  margin: 0 auto 18px;
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  min-height: 18px;
  align-items: center;
}
.exp-lbl { font-size: 11px; color: var(--text3); }
.exp-tag {
  font-size: 10.5px;
  padding: 2px 9px;
  border-radius: 100px;
  background: rgba(139,108,247,.1);
  border: 1px solid rgba(139,108,247,.22);
  color: var(--accent2);
  cursor: pointer;
  transition: all .15s;
}
.exp-tag:hover { background: rgba(139,108,247,.2); }

/* Result meta */
.rmeta {
  font-size: 11.5px;
  color: var(--text3);
  margin-bottom: 13px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  gap: 8px;
}
.rmeta strong { color: var(--text2); }

/* AI answer card */
.ai-card {
  background: linear-gradient(160deg, rgba(79,142,247,.06) 0%, rgba(139,108,247,.05) 100%);
  border: 1px solid rgba(79,142,247,.2);
  border-radius: var(--rleg, var(--rleg, 14px));
  padding: 18px 20px;
  margin-bottom: 16px;
  position: relative;
  overflow: hidden;
}
.ai-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
  opacity: .5;
}
.ai-head {
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 1.4px;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  gap: 7px;
}
.ai-dot {
  width: 5px; height: 5px;
  border-radius: 50%;
  background: var(--accent);
  animation: blink 1.8s ease-in-out infinite;
}
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: .2; } }
.ai-body {
  font-size: 12.5px;
  line-height: 1.85;
  color: var(--text2);
  white-space: pre-wrap;
}
.ai-body b { color: var(--text); font-weight: 600; }

/* Result card */
.rcard {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--rleg);
  padding: 15px 17px;
  margin-bottom: 9px;
  transition: border-color .16s, transform .14s, box-shadow .16s;
  animation: slideUp .25s ease both;
}
.rcard:hover {
  border-color: rgba(79,142,247,.4);
  transform: translateY(-1px);
  box-shadow: 0 4px 20px rgba(0,0,0,.3);
}
@keyframes slideUp {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: none; }
}
.rc-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.rc-file {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--accent);
  display: flex;
  align-items: center;
  gap: 6px;
}
.rc-badges { display: flex; gap: 5px; align-items: center; flex-shrink: 0; }
.bdg {
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 5px;
  font-weight: 600;
  font-family: var(--mono);
}
.bdg-pg  { background: rgba(139,108,247,.12); color: var(--accent2); }
.bdg-sc  { background: rgba(62,207,142,.1);  color: var(--accent3); }
.bdg-ocr { background: rgba(245,158,11,.12); color: var(--warn); }
.rc-snip {
  font-size: 12.5px;
  color: var(--text2);
  line-height: 1.8;
  margin-bottom: 11px;
  background: rgba(255,255,255,.02);
  border-left: 2px solid var(--border2);
  padding: 6px 10px;
  border-radius: 0 6px 6px 0;
}
.rc-snip mark {
  background: rgba(79,142,247,.2);
  color: var(--accent);
  border-radius: 3px;
  padding: 0 2px;
}
.rc-acts { display: flex; gap: 6px; }
.btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 6px 12px;
  border-radius: 7px;
  border: 1px solid var(--border2);
  background: transparent;
  color: var(--text2);
  font-size: 11.5px;
  font-family: var(--font);
  cursor: pointer;
  transition: all .15s;
  text-decoration: none;
}
.btn:hover { border-color: var(--accent); color: var(--accent); background: rgba(79,142,247,.07); }
.btn-dl   { border-color: rgba(62,207,142,.3); color: var(--accent3); }
.btn-dl:hover { background: rgba(62,207,142,.08); border-color: var(--accent3); color: var(--accent3); }
.btn-red  { border-color: rgba(240,78,78,.3); color: var(--red); }
.btn-red:hover { background: rgba(240,78,78,.07); border-color: var(--red); color: var(--red); }

/* Empty & Loading states */
.empty {
  text-align: center;
  padding: 52px 20px;
  color: var(--text3);
}
.empty .eico { font-size: 38px; margin-bottom: 10px; }
.empty p { font-size: 13px; max-width: 260px; margin: 0 auto; color: var(--text2); }

.spin {
  display: inline-block;
  width: 18px; height: 18px;
  border: 2px solid var(--border2);
  border-top-color: var(--accent);
  border-radius: 50%;
  animation: rot .6s linear infinite;
}
@keyframes rot { to { transform: rotate(360deg); } }

/* ─ Files Page ───────────────────────────────────*/
.fgrid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 12px;
}
.fcard {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--rleg);
  padding: 16px;
  transition: border-color .16s;
}
.fcard:hover { border-color: var(--border2); }
.fc-h { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 10px; }
.fc-icon {
  width: 36px; height: 36px;
  background: rgba(79,142,247,.1);
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 18px; flex-shrink: 0;
}
.fc-name { font-size: 13px; font-weight: 600; word-break: break-all; line-height: 1.4; }
.fc-meta { font-size: 11px; color: var(--text3); margin-top: 3px; }
.fc-kw {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-bottom: 10px;
}
.kw {
  font-size: 10.5px;
  padding: 2px 8px;
  border-radius: 5px;
  background: rgba(79,142,247,.08);
  color: var(--accent);
  border: 1px solid rgba(79,142,247,.15);
  cursor: pointer;
  transition: all .14px;
}
.kw:hover { background: rgba(79,142,247,.15); }
.fc-sum {
  font-size: 11.5px;
  color: var(--text2);
  line-height: 1.65;
  margin-bottom: 11px;
  border-left: 2px solid var(--border2);
  padding-left: 8px;
}
.unwarn {
  background: rgba(245,158,11,.06);
  border: 1px solid rgba(245,158,11,.22);
  border-radius: var(--r);
  padding: 11px 15px;
  margin-bottom: 16px;
  font-size: 12.5px;
  color: var(--warn);
}
.ocr-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 5px;
  background: rgba(245,158,11,.1);
  color: var(--warn);
  border: 1px solid rgba(245,158,11,.2);
  margin-top: 4px;
}

/* Toast */
.toast {
  position: fixed;
  bottom: 20px; right: 20px;
  background: var(--card2);
  border: 1px solid var(--border2);
  border-radius: var(--r);
  padding: 10px 17px;
  font-size: 13px;
  color: var(--text);
  transform: translateY(70px);
  opacity: 0;
  transition: all .25s;
  z-index: 999;
  box-shadow: 0 8px 32px rgba(0,0,0,.5);
  max-width: 300px;
}
.toast.show { transform: none; opacity: 1; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }
</style>
</head>
<body>
<div class="shell">

<!-- SIDEBAR -->
<aside class="sidebar">
  <div class="logo">
    <div class="logo-mark">
      <div class="logo-icon">🔍</div>
      <h1>DocSearch</h1>
    </div>
    <p>Pencarian dokumen berbasis AI — 100% Offline</p>
  </div>

  <nav class="nav">
    <div class="nav-label">Navigasi</div>
    <button class="navbtn on" id="nb-search" onclick="showPage('search')">
      <span class="ico">🔍</span> Pencarian
    </button>
    <button class="navbtn" id="nb-files" onclick="showPage('files')">
      <span class="ico">📂</span> Daftar Dokumen
    </button>
  </nav>

  <div class="engine-box">
    <div class="eb-title">⚙ AI Engine</div>
    <div class="eb-item"><div class="eb-dot"></div>BM25+ Ranking <span class="eb-tag">v2</span></div>
    <div class="eb-item"><div class="eb-dot"></div>Stemming Indonesia</div>
    <div class="eb-item"><div class="eb-dot"></div>Kamus Sinonim ID</div>
    <div class="eb-item"><div class="eb-dot"></div>Semantic Co-occurrence</div>
    <div class="eb-item"><div class="eb-dot"></div>Query Expansion</div>
    <div class="eb-item"><div class="eb-dot"></div>Phrase Matching</div>
    <div class="eb-item"><div class="eb-dot"></div>Extractive Summarizer</div>
    <div class="eb-item"><div class="eb-dot" style="background:var(--warn)"></div>OCR Tesseract (ind+eng)</div>
  </div>

  <div class="upload-wrap">
    <div class="dropzone" id="dz">
      <input type="file" id="fi" accept=".pdf" multiple>
      <div class="dz-icon">📎</div>
      <div class="dz-strong">Upload PDF</div>
      <div class="dz-sub">Drag & drop atau klik di sini</div>
    </div>
    <div class="tbar" id="tb">
      <div class="tbl">⚙ AI Training berlangsung...</div>
      <div class="tbm" id="tmsg">Memulai...</div>
      <div class="track"><div class="fill"></div></div>
    </div>
  </div>
</aside>

<!-- MAIN -->
<div class="main">
  <div class="topbar">
    <h2 id="ptitle">Pencarian</h2>
    <span class="chip chip-blue" id="fcbadge">0 dokumen</span>
    <span class="chip chip-green" id="idxbadge" style="display:none"></span>
  </div>

  <!-- SEARCH PAGE -->
  <div class="page on" id="page-search">
    <div class="hero">
      <h2>Cari dalam <em>dokumen</em> Anda</h2>
      <p>Didukung BM25+ · Stemming Indonesia · Sinonim · Semantic Graph · OCR</p>
      <div class="hero-pills">
        <span class="hero-pill" onclick="setQuery('peraturan pajak')">peraturan pajak</span>
        <span class="hero-pill" onclick="setQuery('kewajiban karyawan')">kewajiban karyawan</span>
        <span class="hero-pill" onclick="setQuery('anggaran belanja')">anggaran belanja</span>
        <span class="hero-pill" onclick="setQuery('prosedur pengajuan')">prosedur pengajuan</span>
      </div>
    </div>
    <div class="sbar">
      <input type="text" id="si"
        placeholder="Ketik kata kunci dalam Bahasa Indonesia atau Inggris..."
        autocomplete="off">
      <button class="sbtn" onclick="doSearch()">🔍 Cari</button>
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
      <p>Belum ada dokumen. Upload PDF lewat panel kiri untuk memulai.</p>
    </div>
  </div>
</div>
</div>

<div class="toast" id="toast"></div>

<script>
let poll = null;

// ─ Nav ─────────────────────────────────────────────
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('on'));
  document.querySelectorAll('.navbtn').forEach(b => b.classList.remove('on'));
  document.getElementById('page-' + name).classList.add('on');
  document.getElementById('nb-' + name).classList.add('on');
  document.getElementById('ptitle').textContent =
    name === 'search' ? 'Pencarian' : 'Daftar Dokumen';
  if (name === 'files') loadFiles();
}

// ─ Toast ───────────────────────────────────────────
function toast(msg, ms = 3200) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), ms);
}

// ─ Upload ──────────────────────────────────────────
const dz = document.getElementById('dz');
const fi = document.getElementById('fi');
dz.addEventListener('dragover',  e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('drag');
  upload(e.dataTransfer.files);
});
fi.addEventListener('change', () => upload(fi.files));

async function upload(files) {
  if (!files || !files.length) return;
  const pdfs = Array.from(files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
  if (!pdfs.length) { toast('⚠ Hanya file .pdf yang didukung'); return; }
  const fd = new FormData();
  pdfs.forEach(f => fd.append('files[]', f));
  toast(`⬆ Mengupload ${pdfs.length} file...`);
  try {
    const d = await (await fetch('/api/upload', { method: 'POST', body: fd })).json();
    if (d.uploaded && d.uploaded.length) {
      toast(`✅ ${d.uploaded.length} file diupload — AI training dimulai`);
      startPoll();
    } else {
      toast('⚠ Tidak ada file yang berhasil diupload');
    }
  } catch (e) { toast('❌ Gagal upload: ' + e.message); }
  fi.value = '';
}

// ─ Training poll ───────────────────────────────────
function startPoll() {
  if (poll) return;
  document.getElementById('tb').classList.add('show');
  poll = setInterval(checkStatus, 1500);
  checkStatus();
}
async function checkStatus() {
  try {
    const d = await (await fetch('/api/status')).json();
    document.getElementById('tmsg').textContent = d.progress || '';
    if (!d.running && d.done) {
      clearInterval(poll); poll = null;
      setTimeout(() => document.getElementById('tb').classList.remove('show'), 2800);
      if (d.error) toast('❌ Error: ' + d.error);
      else toast('✅ AI Engine siap — mulai pencarian!');
      refreshBadge();
    }
  } catch (e) {}
}

// ─ Badge ───────────────────────────────────────────
async function refreshBadge() {
  try {
    const d = await (await fetch('/api/files')).json();
    document.getElementById('fcbadge').textContent = d.files.length + ' dokumen';
    const ib = document.getElementById('idxbadge');
    if (d.built_at) {
      ib.style.display = '';
      ib.textContent = 'Index: ' + d.built_at;
    }
  } catch (e) {}
}

// ─ Search ──────────────────────────────────────────
document.getElementById('si').addEventListener('keydown', e => {
  if (e.key === 'Enter') doSearch();
});

function setQuery(q) {
  document.getElementById('si').value = q;
  doSearch();
}

async function doSearch() {
  const q = document.getElementById('si').value.trim();
  if (!q) return;
  const cont = document.getElementById('results');
  document.getElementById('exptags').innerHTML = '';
  cont.innerHTML = `<div class="empty">
    <div class="spin"></div>
    <p style="margin-top:12px;color:var(--text2)">AI sedang menganalisis dokumen...</p>
  </div>`;
  try {
    const d = await (await fetch(`/api/search?q=${encodeURIComponent(q)}`)).json();
    renderResults(d);
  } catch (e) {
    cont.innerHTML = `<div class="empty"><div class="eico">⚠️</div>
      <p>Error: ${e.message}</p></div>`;
  }
}

function highlight(text, tokens) {
  if (!tokens || !tokens.length) return escHtml(text);
  let out = escHtml(text);
  tokens.forEach(t => {
    if (t.length < 2) return;
    const re = new RegExp(`(${t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
    out = out.replace(re, '<mark>$1</mark>');
  });
  return out;
}

function escHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function fmtBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b/1024).toFixed(1) + ' KB';
  return (b/1048576).toFixed(1) + ' MB';
}

function renderResults(data) {
  const cont = document.getElementById('results');
  const expt = document.getElementById('exptags');

  if (data.expanded && data.expanded.length) {
    expt.innerHTML = `<span class="exp-lbl">Kata terkait & sinonim:</span>` +
      data.expanded.map(w =>
        `<span class="exp-tag" onclick="setQuery('${escHtml(w)}')">${escHtml(w)}</span>`
      ).join('');
  }

  const total = data.results.length;
  let html = `<div class="rmeta">
    Ditemukan <strong>${total}</strong> hasil relevan untuk
    "<em>${escHtml(data.query)}</em>"
  </div>`;

  if (data.ai_answer) {
    const fmt = escHtml(data.ai_answer)
      .replace(/\*\*(.*?)\*\*/g, '<b>$1</b>')
      .replace(/❝/g, '<span style="color:var(--accent2);font-size:1.1em">❝</span>')
      .replace(/📋/g, '<span style="opacity:.7">📋</span>');
    html += `<div class="ai-card">
      <div class="ai-head"><div class="ai-dot"></div>Analisis AI — BM25+ · Stemming ID · Sinonim · OCR</div>
      <div class="ai-body">${fmt}</div>
    </div>`;
  }

  if (!total) {
    html += `<div class="empty">
      <div class="eico">🔍</div>
      <p>Tidak ada hasil. Coba variasi kata kunci atau upload lebih banyak dokumen.</p>
    </div>`;
  } else {
    const qtoks = data.qtoks || data.query.toLowerCase().split(/\s+/);
    data.results.forEach((r, i) => {
      const snipHL = highlight(r.snippet, qtoks);
      html += `<div class="rcard" style="animation-delay:${i * .04}s">
        <div class="rc-top">
          <div class="rc-file">📄 ${escHtml(r.filename)}</div>
          <div class="rc-badges">
            <span class="bdg bdg-pg">Hal. ${r.page}</span>
            <span class="bdg bdg-sc">${r.score.toFixed(2)}</span>
          </div>
        </div>
        <div class="rc-snip">...${snipHL}...</div>
        <div class="rc-acts">
          <a class="btn btn-dl"
             href="/download/${encodeURIComponent(r.filename)}" download>
            ⬇ Unduh PDF
          </a>
        </div>
      </div>`;
    });
  }
  cont.innerHTML = html;
}

// ─ File List ───────────────────────────────────────
async function loadFiles() {
  const grid = document.getElementById('fgrid');
  const emp  = document.getElementById('fempty');
  const uw   = document.getElementById('unwarn');
  grid.innerHTML = `<div class="empty"><div class="spin"></div></div>`;
  try {
    const d = await (await fetch('/api/files')).json();

    if (d.unindexed && d.unindexed.length) {
      uw.style.display = '';
      uw.innerHTML = `⚠️ ${d.unindexed.length} file belum diproses:
        <em>${d.unindexed.join(', ')}</em> —
        <a href="#" style="color:var(--warn);text-decoration:underline"
           onclick="triggerTrain();return false">Mulai Training</a>`;
    } else {
      uw.style.display = 'none';
    }

    if (!d.files.length) {
      grid.innerHTML = ''; emp.style.display = ''; return;
    }
    emp.style.display = 'none';
    grid.innerHTML = d.files.map(f => `
      <div class="fcard">
        <div class="fc-h">
          <div class="fc-icon">📄</div>
          <div>
            <div class="fc-name">${escHtml(f.filename)}</div>
            <div class="fc-meta">
              ${f.page_count} hal · ${fmtBytes(f.size)} · ${f.word_count.toLocaleString()} kata
            </div>
            <div class="fc-meta" style="margin-top:2px">🕐 ${f.indexed_at || '—'}</div>
            ${f.ocr_pages ? `<div class="ocr-badge">🔍 OCR: ${f.ocr_pages} halaman diproses</div>` : ''}
          </div>
        </div>
        ${f.top_keywords && f.top_keywords.length
          ? `<div class="fc-kw">${
              f.top_keywords.slice(0,6).map(k =>
                `<span class="kw" onclick="searchKw('${escHtml(k)}')">${escHtml(k)}</span>`
              ).join('')
            }</div>` : ''}
        ${f.summary
          ? `<div class="fc-sum">${escHtml(f.summary).substring(0, 250)}${f.summary.length > 250 ? '...' : ''}</div>`
          : ''}
        <div class="rc-acts">
          <a class="btn btn-dl"
             href="/download/${encodeURIComponent(f.filename)}" download>⬇ Unduh</a>
          <button class="btn btn-red"
                  onclick="delFile('${f.filename.replace(/'/g,"\\'")}')">🗑 Hapus</button>
        </div>
      </div>
    `).join('');
  } catch (e) {
    grid.innerHTML = `<div class="empty"><div class="eico">⚠️</div><p>${e.message}</p></div>`;
  }
}

function searchKw(kw) {
  showPage('search');
  document.getElementById('si').value = kw;
  doSearch();
}

async function delFile(fn) {
  if (!confirm(`Hapus dokumen "${fn}"?`)) return;
  const d = await (await fetch(`/api/delete?file=${encodeURIComponent(fn)}`)).json();
  if (d.deleted) { toast('🗑 Dokumen dihapus'); loadFiles(); refreshBadge(); }
  else toast('❌ Gagal menghapus dokumen');
}

async function triggerTrain() {
  await fetch('/api/train');
  startPoll();
  toast('⚙ Training AI dimulai...');
}

// ─ Init ────────────────────────────────────────────
refreshBadge();
fetch('/api/status').then(r => r.json()).then(d => { if (d.running) startPoll(); });
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("  DocSearch — AI Pencarian PDF (Offline, Bahasa Indonesia)")
    print("=" * 65)
    print(f"  Folder upload : {os.path.abspath(UPLOAD_DIR)}")
    print(f"  URL           : http://localhost:{PORT}")
    print(f"  AI Engine     : BM25+ · Stemming ID · Sinonim · Semantic Graph")
    print(f"  OCR Engine    : Tesseract (ind+eng) — otomatis untuk halaman gambar")
    print(f"  Offline       : Ya — tidak butuh API atau koneksi internet")
    print("=" * 65)

    libs = []
    try:    import pdfminer; libs.append("pdfminer.six ✓")
    except: libs.append("pdfminer.six ✗")
    try:    import PyPDF2; libs.append("PyPDF2 ✓")
    except: libs.append("PyPDF2 ✗")
    print(f"  PDF libraries : {', '.join(libs)}")

    # Cek OCR
    pt, p2i = _check_ocr_available()
    ocr_status = []
    if pt:
        try:
            ver = pt.get_tesseract_version()
            ocr_status.append(f"pytesseract ✓ (Tesseract {ver})")
            # Cek ketersediaan language pack Indonesia
            langs = pt.get_languages()
            if "ind" in langs:
                ocr_status.append("lang:ind ✓")
            else:
                ocr_status.append("lang:ind ✗ (install: tesseract-ocr-ind)")
        except Exception:
            ocr_status.append("pytesseract ✓ (Tesseract tidak ditemukan di PATH)")
    else:
        ocr_status.append("pytesseract ✗")
    if p2i:
        ocr_status.append("pdf2image ✓")
    else:
        ocr_status.append("pdf2image ✗")
    print(f"  OCR libraries : {', '.join(ocr_status)}")

    if not any("✓" in l for l in libs):
        print()
        print("  ⚠ PERHATIAN: Install salah satu library PDF:")
        print("    pip install pdfminer.six   ← Direkomendasikan")
        print("    pip install PyPDF2")

    if not (pt and p2i):
        print()
        print("  ⚠ OCR tidak aktif. Untuk mengaktifkan OCR pada PDF scan/gambar:")
        print("    pip install pytesseract pdf2image pillow")
        print("    Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki")
        print("    Install language pack Indonesia: tesseract-ocr-ind")
        print(f"    Threshold OCR     : {OCR_THRESHOLD} karakter/halaman")

    print()

    existing = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".pdf")]
    if existing:
        print(f"  Auto-training {len(existing)} file yang sudah ada di folder...")
        threading.Thread(target=train_all_files, daemon=True).start()
    else:
        print("  Folder kosong. Upload PDF via browser untuk memulai.")

    print(f"\n  Server berjalan → http://localhost:{PORT}")
    print("  Ctrl+C untuk berhenti.\n")

    server = HTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server dihentikan.")