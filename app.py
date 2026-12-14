
import os, re, io, json, math, sqlite3, tempfile, time
from pathlib import Path
from datetime import datetime

import streamlit as st

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "smart_lecture_notes.db"
UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Smart Lecture Notes", page_icon="🎓", layout="wide")

# ---------- Database ----------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS ratings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_name TEXT NOT NULL,
        rating INTEGER NOT NULL,
        feedback TEXT,
        created_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        duration_seconds REAL,
        transcript TEXT,
        summary TEXT,
        key_terms TEXT,
        quiz_json TEXT,
        created_at TEXT
    )""")
    conn.commit()
    return conn

conn = db()

# ---------- Helpers ----------
def split_chunks(audio_path, chunk_minutes=5):
    """Split media into chunks using pydub/ffmpeg. Returns temporary WAV paths."""
    from pydub import AudioSegment
    audio = AudioSegment.from_file(audio_path)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []
    for start in range(0, len(audio), chunk_ms):
        piece = audio[start:start + chunk_ms]
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        piece.export(path, format="wav")
        chunks.append((path, start / 1000))
    return chunks, len(audio) / 1000

@st.cache_resource(show_spinner=False)
def load_whisper_model(model_size, device):
    from faster_whisper import WhisperModel
    compute_type = "int8" if device == "cpu" else "float16"
    return WhisperModel(model_size, device=device, compute_type=compute_type)

def transcribe_with_whisper(audio_path, model_size="small", language="id", chunk_minutes=5, progress=None):
    chunks, duration = split_chunks(audio_path, chunk_minutes)
    # Model is cached between reruns/uploads to avoid repeated loading.
    device = st.session_state.get("device", "cpu")
    model = load_whisper_model(model_size, device)
    all_segments = []
    for idx, (chunk_path, offset) in enumerate(chunks):
        segments, info = model.transcribe(
            chunk_path, language=None if language == "auto" else language,
            beam_size=5, vad_filter=True
        )
        for seg in segments:
            all_segments.append({
                "start": float(seg.start + offset),
                "end": float(seg.end + offset),
                "text": seg.text.strip()
            })
        os.remove(chunk_path)
        if progress:
            progress((idx + 1) / max(1, len(chunks)))
    return all_segments, duration

def stamp(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds//3600:02d}:{(seconds%3600)//60:02d}:{seconds%60:02d}"

def transcript_text(segments):
    return "\n".join(f"[{stamp(s['start'])}] {s['text']}" for s in segments)

def clean_sentences(text):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+', text) if len(x.strip()) > 20]

def extractive_summary(text, max_sentences=6):
    sentences = clean_sentences(text)
    if not sentences:
        return "Belum cukup teks untuk membuat ringkasan. Pastikan transkripsi berhasil."
    words = re.findall(r'\b[\w-]+\b', text.lower())
    stop = set("""yang dan di ke dari untuk dengan pada adalah itu ini dalam atau sebagai juga akan dapat oleh karena agar jika maka saat ketika""".split())
    freq = {}
    for w in words:
        if len(w) > 3 and w not in stop:
            freq[w] = freq.get(w, 0) + 1
    scored = []
    for i, s in enumerate(sentences):
        sw = re.findall(r'\b[\w-]+\b', s.lower())
        score = sum(freq.get(w, 0) for w in sw) / max(1, len(sw))
        scored.append((score, i, s))
    chosen = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return "\n".join("• " + s for _, _, s in chosen)

def extract_key_terms(text, limit=10):
    stop = set("""yang dan di ke dari untuk dengan pada adalah itu ini dalam atau sebagai juga akan dapat oleh karena agar jika maka saat ketika serta lebih kurang suatu para""".split())
    words = re.findall(r'\b[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9-]{3,}\b', text.lower())
    freq = {}
    for w in words:
        if w not in stop:
            freq[w] = freq.get(w, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:limit]]

def generate_quiz(text, terms, count=5):
    sentences = clean_sentences(text)
    questions = []
    for i, term in enumerate(terms[:count]):
        context = next((s for s in sentences if term.lower() in s.lower()), "")
        if not context:
            context = sentences[i % len(sentences)] if sentences else ""
        if not context:
            questions.append({"q": f"Apa istilah penting nomor {i+1} dalam materi?", "options": [term, "Tidak disebutkan", "Tidak relevan"], "answer": 0, "explanation": f"Istilah penting yang terdeteksi: {term}."})
            continue
        masked = re.sub(re.escape(term), "________", context, flags=re.I, count=1)
        distractors = [x for x in terms if x.lower() != term.lower()][:2]
        while len(distractors) < 2:
            distractors.append("Informasi lain")
        options = [term, distractors[0], distractors[1]]
        # Deterministic shuffle so answer index remains correct.
        rotate = i % 3
        options = options[rotate:] + options[:rotate]
        questions.append({
            "q": f"Lengkapi bagian kosong berdasarkan materi: {masked}",
            "options": options,
            "answer": options.index(term),
            "explanation": f"Jawaban: {term}. Konsep ini muncul dalam transkrip."
        })
    while len(questions) < count:
        questions.append({"q": "Apa langkah terbaik untuk memahami materi kuliah?", "options": ["Membaca dan meninjau catatan", "Mengabaikan materi", "Menghapus rekaman"], "answer": 0, "explanation": "Meninjau catatan membantu pemahaman."})
    return questions[:count]

def levenshtein(a, b):
    # Word-level edit distance
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def word_edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def wer(reference, hypothesis):
    ref = re.findall(r'\w+', reference.lower())
    hyp = re.findall(r'\w+', hypothesis.lower())
    if not ref:
        return None
    # word-level edit distance
    d = word_edit_distance(ref, hyp)
    return d / len(ref) * 100

def save_session(filename, duration, transcript, summary, terms, quiz):
    conn.execute("INSERT INTO sessions(filename,duration_seconds,transcript,summary,key_terms,quiz_json,created_at) VALUES(?,?,?,?,?,?,?)",
                 (filename, duration, transcript, summary, json.dumps(terms, ensure_ascii=False), json.dumps(quiz, ensure_ascii=False), datetime.now().isoformat(timespec="seconds")))
    conn.commit()


# ---------- PREMIUM UI ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root {
  --bg:#080d19; --panel:#111a2b; --panel2:#162238; --line:rgba(157,180,219,.13);
  --muted:#91a2bd; --text:#eaf1ff; --cyan:#55d6e8; --blue:#6487ff;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 78% -8%,rgba(48,91,165,.25),transparent 38%),linear-gradient(145deg,#0a1120 0%,#080d19 58%,#0c1424 100%); color:var(--text); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1500px; padding:1.45rem 2.1rem 3.5rem; }
h1,h2,h3 { font-family:'Plus Jakarta Sans',sans-serif!important; color:#f5f8ff!important; letter-spacing:-.035em; }
h2 { font-size:1.55rem!important; } h3 { font-size:1.12rem!important; }
p, label, .stMarkdown { color:#cbd7eb; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0e192b 0%,#0a1322 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div { padding-top:1.6rem; }
[data-testid="stSidebar"] * { color:#dce7fa; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:.38rem .55rem; border-radius:10px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(111,147,214,.10); }
[data-testid="stFileUploader"] { background:rgba(20,34,56,.68); border:1px dashed rgba(105,159,235,.42); border-radius:18px; padding:14px; }
[data-testid="stFileUploader"] section { background:transparent; }
[data-testid="stAudio"] { background:rgba(20,34,56,.8); border:1px solid var(--line); border-radius:14px; padding:8px; }
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button {
  border:1px solid rgba(133,181,255,.18); border-radius:12px; color:white; font-weight:700;
  background:linear-gradient(105deg,#527cff,#20b8d0); padding:.72rem 1.1rem;
  box-shadow:0 9px 24px rgba(47,112,225,.18); transition:transform .18s ease,filter .18s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"] button:hover { border-color:transparent; color:white; filter:brightness(1.1); transform:translateY(-1px); }
.stTextArea textarea, .stTextInput input, [data-baseweb="select"]>div, [data-baseweb="popover"] {
  background:#0e192b!important; color:#edf4ff!important; border:1px solid rgba(148,173,220,.2)!important; border-radius:11px!important;
}
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(25,43,70,.92),rgba(16,27,45,.92)); border:1px solid var(--line); padding:18px 20px; border-radius:17px; box-shadow:0 10px 30px rgba(0,0,0,.12); }
[data-testid="stMetricLabel"] { color:#a8bad5!important; }
[data-testid="stMetricValue"] { color:#72dcf0!important; font-family:'Plus Jakarta Sans',sans-serif; }
hr { border-color:var(--line); margin:1.5rem 0; }
.hero { position:relative; overflow:hidden; padding:36px 38px; border:1px solid rgba(122,166,240,.22); border-radius:25px;
  background:radial-gradient(circle at 92% 12%,rgba(69,143,223,.22),transparent 28%),linear-gradient(118deg,rgba(25,49,86,.96),rgba(15,28,49,.96));
  box-shadow:0 22px 60px rgba(0,0,0,.22); margin:0 0 22px; }
.hero:after { content:'✦'; position:absolute; right:7%; top:12%; font-size:100px; color:rgba(123,191,255,.07); }
.eyebrow { color:#71dff0; text-transform:uppercase; letter-spacing:2.3px; font-size:10px; font-weight:800; }
.hero-title { font-family:'Plus Jakarta Sans',sans-serif; font-size:clamp(30px,3.4vw,46px); line-height:1.13; font-weight:800; letter-spacing:-1.8px; margin:13px 0 12px; color:#fff; }
.hero-sub { color:#b9c9e1; font-size:14px; line-height:1.8; max-width:690px; }
.feature { height:100%; min-height:126px; background:linear-gradient(145deg,rgba(23,39,64,.94),rgba(15,26,44,.94)); border:1px solid var(--line); border-radius:17px; padding:18px; transition:transform .2s,border-color .2s; }
.feature:hover { transform:translateY(-3px); border-color:rgba(95,194,226,.35); }
.feature-icon { width:38px;height:38px;display:grid;place-items:center;font-size:21px;background:rgba(91,144,225,.12);border-radius:12px;margin-bottom:12px; }
.feature-title { font-weight:800; color:#f3f7ff; margin-bottom:5px; font-size:14px; }
.feature-desc { color:#9fb1cc; font-size:11px; line-height:1.55; }
.section-kicker { color:#6fd9ed; font-size:10px; letter-spacing:1.8px; font-weight:800; text-transform:uppercase; margin-bottom:7px; }
.small-muted { color:#98abc7; font-size:13px; line-height:1.7; margin-bottom:12px; }
.panel-note { background:rgba(23,39,63,.72); border:1px solid var(--line); border-radius:15px; padding:15px 17px; color:#b8c8e0; font-size:13px; line-height:1.7; }
div[data-testid="stAlert"] { border-radius:13px; border:1px solid var(--line); }
[data-testid="stProgressBar"] > div { background:rgba(114,145,190,.16); border-radius:20px; }
[data-testid="stProgressBar"] > div > div { background:linear-gradient(90deg,#5d82ff,#43d1db); border-radius:20px; }
[data-testid="stExpander"] { background:rgba(18,31,51,.65); border:1px solid var(--line); border-radius:14px; }
@media(max-width:900px){ .block-container{padding:1rem 1rem 2rem}.hero{padding:25px 22px}.feature{min-height:110px} }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div style='font-size:34px'>🎓</div><h2 style='margin:0'>Smart Notes</h2><div style='color:#8fa6ca;font-size:11px;letter-spacing:1.5px'>ASISTEN KULIAH AI</div>", unsafe_allow_html=True)
    st.divider()
    page = st.radio("NAVIGATION", ["🏠  Dashboard", "📝  Transcript", "✨  Summary & Terms", "❓  Quiz", "📊  Evaluation", "⭐  Student Feedback", "📚  History"], label_visibility="visible")
    st.divider()
    st.markdown("**PENGATURAN AI**")
    language = st.selectbox("Bahasa audio", ["id", "en", "auto"], index=0, help="id = Indonesia, en = English, auto = deteksi otomatis")
    model_size = st.selectbox("Model Whisper", ["tiny", "base", "small", "medium"], index=2)
    chunk_minutes = st.selectbox("Panjang potongan audio", [3, 5, 10], index=1, format_func=lambda x:f"{x} menit")
    st.selectbox("Perangkat pemrosesan", ["cpu", "cuda"], index=0, key="device")
    st.caption("CPU cocok untuk kebanyakan laptop. Unduhan model dilakukan saat pertama kali digunakan.")

st.markdown("""
<div class="hero">
 <div class="eyebrow">✦ TEMAN BELAJAR CERDAS BERBASIS AI</div>
 <div class="hero-title">Ubah Perkuliahan Menjadi<br><span style="color:#69dfff">Pengetahuan yang Jelas.</span></div>
 <div class="hero-sub">Olah rekaman kuliah menjadi transkrip bertimestamp, ringkasan materi, istilah penting, dan kuis latihan — dalam satu ruang belajar.</div>
</div>
""", unsafe_allow_html=True)

features = st.columns(4)
for col, icon, title, desc in zip(features, ["🎧","🧠","🔑","📝"], ["Audio ke Teks","Ringkasan Cerdas","Istilah Penting","Pembuat Kuis"], ["Transkrip lengkap dengan waktu","Pahami inti materi lebih cepat","Kenali konsep utama perkuliahan","Latihan 5 soal dari materi audio"]):
    with col:
        st.markdown(f'<div class="feature"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>', unsafe_allow_html=True)

st.write("")
if page == "🏠  Dashboard":
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown('<div class="section-kicker">01 / UNGGAH REKAMAN</div>', unsafe_allow_html=True)
        st.subheader("Mulai dari rekaman kuliah")
        st.markdown('<div class="small-muted">Unggah file audio. Rekaman panjang akan diproses dalam beberapa bagian agar lebih stabil.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Pilih file audio kuliah", type=["mp3","wav","m4a","mpeg","mpga","webm","ogg"], label_visibility="collapsed")
        if uploaded:
            st.audio(uploaded)
            if st.button("🚀  Proses Rekaman", type="primary", use_container_width=True):
                suffix = Path(uploaded.name).suffix or ".audio"
                audio_path = UPLOAD_DIR / f"current_upload{suffix}"
                audio_path.write_bytes(uploaded.getbuffer())
                bar = st.progress(0, text="Menyiapkan audio dan memuat model Whisper...")
                try:
                    with st.spinner("Model Whisper sedang disiapkan. Pemakaian pertama dapat membutuhkan waktu lebih lama..."):
                        segments, duration = transcribe_with_whisper(str(audio_path), model_size=model_size, language=language, chunk_minutes=chunk_minutes, progress=lambda p: bar.progress(p, text=f"Memproses potongan audio: {int(p*100)}%"))
                    transcript = transcript_text(segments)
                    plain = " ".join(s["text"] for s in segments)
                    summary = extractive_summary(plain)
                    terms = extract_key_terms(plain)
                    quiz = generate_quiz(plain, terms)
                    st.session_state["result"] = {"filename":uploaded.name,"duration":duration,"segments":segments,"transcript":transcript,"plain":plain,"summary":summary,"terms":terms,"quiz":quiz}
                    save_session(uploaded.name,duration,transcript,summary,terms,quiz)
                    bar.progress(100, text="Selesai!")
                    st.success(f"Berhasil diproses · Durasi audio {stamp(duration)}")
                    st.info("Hasil tersedia pada menu Transcript, Summary & Terms, dan Quiz di sebelah kiri.")
                except Exception as e:
                    message = str(e).lower()
                    if "ffmpeg" in message or "ffprobe" in message or "file not found" in message:
                        st.error("FFmpeg/FFprobe belum terdeteksi. Pastikan folder bin FFmpeg sudah masuk PATH, lalu buka ulang VS Code.")
                    else:
                        st.error("Pemrosesan audio belum berhasil. Periksa pesan teknis di bawah atau coba model Whisper yang lebih ringan (tiny/base).")
                    with st.expander("Lihat detail teknis"):
                        st.exception(e)
        else:
            st.info("Format didukung: MP3, WAV, M4A, MPEG, WEBM, OGG.")
    with right:
        st.markdown('<div class="section-kicker">02 / CARA KERJA</div>', unsafe_allow_html=True)
        st.subheader("Alur kerja sederhana")
        st.markdown("""
        **01 · Unggah**  
        Pilih rekaman kuliah atau seminar dari perangkat.

        **02 · Transkripsi**  
        Whisper mengubah audio menjadi teks bertimestamp.

        **03 · Pahami**  
        Dapatkan ringkasan dan istilah penting secara otomatis.

        **04 · Berlatih**  
        Uji pemahaman melalui kuis dari materi rekaman.
        """)
        st.info("Tips: gunakan audio yang jelas dan pastikan Anda memiliki izin dari pembicara untuk menggunakan rekamannya.")
    st.divider()
    st.markdown("**RINGKASAN APLIKASI**")
    m1,m2,m3 = st.columns(3)
    m1.metric("Durasi rekaman", "30+ menit", "Chunk processing")
    m2.metric("Keluaran", "4 fitur", "Transkrip · Ringkasan · Istilah · Kuis")
    m3.metric("Bahasa utama", "Indonesia", "Didukung Whisper AI")
elif page == "📝  Transcript":
    st.subheader("📝 Transkrip Audio")
    if "result" not in st.session_state: st.info("Belum ada hasil. Buka Dashboard dan unggah rekaman terlebih dahulu.")
    else:
        r=st.session_state["result"]
        st.caption(f"{r['filename']}  ·  {stamp(r['duration'])}")
        st.text_area("Hasil transkripsi bertimestamp",r["transcript"],height=480)
        st.download_button("⬇ Unduh transkrip",r["transcript"],file_name="transcript.txt")
elif page == "✨  Summary & Terms":
    st.subheader("✨ Ringkasan Materi")
    if "result" not in st.session_state: st.info("Belum ada hasil. Unggah rekaman melalui Dashboard.")
    else:
        r=st.session_state["result"]
        st.markdown(r["summary"])
        st.download_button("⬇ Unduh ringkasan",r["summary"],file_name="summary.txt")
        st.divider()
        st.subheader("🔑 Key Terms")
        cols=st.columns(2)
        for i,t in enumerate(r["terms"]):
            cols[i%2].markdown(f"• **{t}**")
        st.download_button("⬇ Unduh istilah penting","\n".join(r["terms"]),file_name="key_terms.txt")
elif page == "❓  Quiz":
    st.subheader("❓ Uji Pemahaman")
    if "result" not in st.session_state: st.info("Belum ada hasil. Unggah rekaman melalui Dashboard.")
    else:
        r=st.session_state["result"]; submitted={}
        with st.form("quiz_form"):
            for i,q in enumerate(r["quiz"]):
                st.markdown(f"**{i+1}. {q['q']}**")
                submitted[i]=st.radio("Pilih jawaban",q["options"],key=f"quiz_{i}",index=None,label_visibility="collapsed")
            check=st.form_submit_button("Periksa Jawaban")
        if check:
            score=0
            for i,q in enumerate(r["quiz"]):
                if submitted[i] == q["options"][q["answer"]]: score+=1; st.success(f"Soal {i+1}: Benar")
                else: st.error(f"Soal {i+1}: Belum tepat. {q['explanation']}")
            st.metric("Nilai Anda",f"{score}/5")
elif page == "📊  Evaluation":
    st.subheader("📊 Evaluasi Akurasi Transkripsi (WER)")
    st.write("Masukkan transkrip referensi yang diketik manual dan hasil model untuk membandingkan Word Error Rate.")
    reference=st.text_area("Transkrip referensi manual",height=140,key="reference")
    h1=st.text_area("Hasil model Whisper pertama",height=110,key="hyp1")
    h2=st.text_area("Hasil model Whisper kedua",height=110,key="hyp2")
    if st.button("Hitung WER"):
        if reference.strip() and h1.strip() and h2.strip():
            st.warning("Catatan: pastikan ketiga teks berasal dari potongan audio yang sama.")
            st.metric("WER model 1",f"{wer(reference,h1):.2f}%")
            st.metric("WER model 2",f"{wer(reference,h2):.2f}%")
        else: st.error("Isi ketiga kolom terlebih dahulu.")
elif page == "⭐  Student Feedback":
    st.subheader("⭐ Penilaian Ringkasan oleh Mahasiswa")
    st.write("Berikan penilaian sederhana terhadap kualitas ringkasan yang dihasilkan.")
    with st.form("rating_form"):
        student=st.text_input("Nama mahasiswa")
        rating=st.slider("Nilai kualitas ringkasan",1,5,3)
        feedback=st.text_area("Komentar (opsional)")
        send=st.form_submit_button("Kirim Penilaian")
    if send:
        if student.strip():
            conn.execute("INSERT INTO ratings(student_name,rating,feedback,created_at) VALUES(?,?,?,?)",(student.strip(),rating,feedback,datetime.now().isoformat(timespec="seconds"))); conn.commit()
            st.success("Terima kasih, penilaian berhasil disimpan.")
        else: st.error("Masukkan nama terlebih dahulu.")
    rows=conn.execute("SELECT COUNT(*), AVG(rating) FROM ratings").fetchone()
    a,b=st.columns(2); a.metric("Jumlah penilaian",rows[0] or 0); b.metric("Rata-rata nilai",f"{(rows[1] or 0):.1f}/5")
elif page == "📚  History":
    st.subheader("📚 Riwayat Pemrosesan")
    rows=conn.execute("SELECT filename,duration_seconds,created_at FROM sessions ORDER BY id DESC LIMIT 20").fetchall()
    if rows:
        for filename,duration,created in rows:
            st.markdown(f"**{filename or 'Audio'}**  ·  {stamp(duration or 0)}  ·  {created or '-'}")
    else: st.info("Belum ada rekaman yang diproses.")
st.markdown("<div style='text-align:center;color:#7186a8;font-size:10px;letter-spacing:1.4px;margin-top:48px'>SMART LECTURE NOTES · RUANG BELAJAR BERBANTUAN AI</div>",unsafe_allow_html=True)
