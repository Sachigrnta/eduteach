# EduTeach - Smart Tutor System

Aplikasi web tutor pintar **EduTeach** berbasis **Flask**, **Supabase**, dan **LLM Model** dengan logika **Scaffolding Bertingkat (Three-Hint Sequence)**.

---

## 📁 Struktur Proyek

```text
eduteach/
├── app.py                  # Backend Flask & Supabase integration
├── requirements.txt        # Dependencies Python
├── .env.example            # Template Environment Variables
├── .env                    # Environment Variables
└── templates/
    └── index.html          # Single-Page Application (Landing & Room Chat)
```

---

## 🚀 Fitur Utama

1. **Scaffolding Bertingkat (Three-Hint Sequence + Solution)**:
   - **Level 1 (Pointing Hint)**: Pertanyaan pemantik tanpa rumus/jawaban.
   - **Level 2 (Teaching Hint)**: Penjelasan konsep atau langkah strategis ringkas.
   - **Level 3 (Bottom-Out Hint)**: Petunjuk prosedural sangat rinci tepat sebelum kesimpulan.
   - **Level 4 (Solution & Explanation)**: Solusi akhir lengkap dan suportif.
   - **Siklus Level**: Level bertambah +1 setiap interaksi (Level 1 → 2 → 3 → 4 → 1).

2. **Memori Konteks Percakapan**:
   - Menyimpan riwayat pesan di tabel Supabase `chat_messages`.
   - Mengambil 4 pesan terakhir sebagai context memory ke LLM.

3. **Integrasi Supabase & Fallback Support**:
   - Mengelola `session_id` dan `scaffolding_level` di tabel `chat_sessions`.
   - Dilengkapi fallback memory store otomatis jika Supabase belum terkonfigurasi.

4. **UI Elegant & Responsif**:
   - Single-Page Application dengan tampilan Landing Page dan Chat Room.
   - Indikator loading spinner animasi saat bot memproses pesan.
   - Indicator badge untuk setiap level scaffolding.

---

## 🗄️ Skema Tabel Supabase (SQL)

Jalankan perintah SQL berikut di **SQL Editor** Supabase Anda:

```sql
-- 1. Tabel chat_sessions
CREATE TABLE chat_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    scaffolding_level INT DEFAULT 1,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 2. Tabel chat_messages
CREATE TABLE chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id UUID REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
```

---

## ⚙️ Cara Menjalankan Aplikasi

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Konfigurasi `.env`**:
   Isi file `.env` dengan kredensial Supabase Anda:
   ```env
   SUPABASE_URL=https://your-supabase-project.supabase.co
   SUPABASE_KEY=your-supabase-anon-key
   LLM_ENDPOINT=https://buckshot-unnerving-nullify.ngrok-free.dev/generate
   PORT=5000
   ```

3. **Jalankan Flask Server**:
   ```bash
   python app.py
   ```

4. **Buka di Browser**:
   Akses `http://127.0.0.1:5000` atau `http://localhost:5000`.
