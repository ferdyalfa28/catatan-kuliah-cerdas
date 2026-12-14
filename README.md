# Smart Lecture Notes — Premium Python Edition

## Menjalankan di Windows
1. Ekstrak ZIP ini.
2. Buka folder `smart_lecture_notes_premium` di VS Code.
3. Buka Terminal > New Terminal.
4. Jalankan:
   ```powershell
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```
5. Browser akan membuka alamat lokal Streamlit.

## Wajib untuk audio
Aplikasi menggunakan FFmpeg/ffprobe melalui pydub untuk membaca dan memotong audio. Instal FFmpeg untuk Windows, tambahkan folder `bin` (yang berisi `ffmpeg.exe` dan `ffprobe.exe`) ke PATH, lalu tutup dan buka ulang VS Code.

## Fitur
- Upload audio MP3/WAV/M4A/WEBM/OGG
- Transkripsi Whisper dengan timestamp
- Pemrosesan audio panjang secara chunk
- Ringkasan ekstraktif, istilah kunci, dan 5 kuis
- Form evaluasi WER dua hasil model
- Penilaian ringkasan mahasiswa dan riwayat lokal SQLite

## Catatan akademik
Ringkasan dan kuis pada versi ini menggunakan metode ekstraktif/berbasis aturan, bukan LLM generatif. Evaluasi WER perlu teks referensi manual dari audio yang sama. Penilaian mahasiswa perlu dikumpulkan dari minimal 5 mahasiswa. Deployment ke hosting publik belum dilakukan.
