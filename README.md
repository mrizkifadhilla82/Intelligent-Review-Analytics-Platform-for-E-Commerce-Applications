# 📊 E-Commerce Customer Intelligence Dashboard

> **Final Project — Data Science & Machine Learning Bootcamp (DSML40)**
> Analisis Sentimen Ulasan Pelanggan pada Platform E-Commerce (Shopee & Tokopedia)

---

## 📌 Deskripsi Proyek

Proyek ini membangun sistem **Customer Intelligence** berbasis AI untuk menganalisis ulasan pelanggan dari dua platform e-commerce terbesar di Indonesia: **Shopee** dan **Tokopedia**.

Sistem ini mampu:
- 🔍 **Mendeteksi sentimen** ulasan (positif/negatif) menggunakan model **IndoBERT** yang di-fine-tune
- 🏷️ **Mengidentifikasi topik komplain** secara otomatis menggunakan **BERTopic**
- 🤖 **Menghasilkan insight bisnis** berbasis LLM (Groq/LLaMA-3.3) dari pola komplain
- 📊 **Menampilkan dashboard interaktif** menggunakan Streamlit
- ⚡ **Menyediakan REST API** via FastAPI untuk prediksi real-time
- 🗄️ **Menyimpan riwayat prediksi** ke database (SQLite / PostgreSQL adaptif)

---

## 🏗️ Arsitektur Proyek

```
📦 Finpro_DSML40
├── 📂 api/                    # FastAPI REST API backend
│   └── main.py                # 7 endpoint: health, predict, batch, history
├── 📂 src/
│   ├── 📂 database/           # Database manager (SQLite/PostgreSQL)
│   ├── 📂 llm/                # LLM Insight Generator (Groq API)
│   ├── 📂 modeling/           # Sentiment & Topic Modeling modules
│   ├── 📂 preprocessing/      # Text cleaning utilities
│   └── 📂 scrapping/          # Google Play scraper
├── 📂 notebooks/              # Jupyter Notebooks (pipeline & eksperimen)
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_sentiment_modeling.ipynb
│   ├── 05_indobert_finetuning.ipynb
│   ├── 06_inference_and_topic_modeling.ipynb
│   └── 07_llm_insight_generation.ipynb
├── 📂 data/
│   ├── raw/                   # Data mentah hasil scraping
│   └── processed/             # Data hasil preprocessing & prediksi
├── 📂 models/                 # Saved models (IndoBERT + BERTopic)
├── app.py                     # Streamlit UI (3 halaman)
├── requirements.txt
└── .env                       # API keys & Database URL (tidak di-commit)
```

---

## 🚀 Cara Menjalankan

### 1. Clone Repository & Install Dependencies

```bash
git clone <repository-url>
cd Muhammad Rizki Fadhilla_Finpro_DSML40

python -m venv venv
.\venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Setup Model (Unduh dari Google Drive)

Karena file binary model ML berukuran besar (~938 MB), file model tersebut tidak di-commit ke Git. Silakan unduh folder model yang sudah jadi dari tautan berikut:

👉(https://drive.google.com/file/d/1xF_2ozcBxjlR4GEB6s07jQ9OO261z8OJ/view?usp=sharing)

Setelah diunduh, ekstrak dan letakkan file model ke dalam folder proyek sehingga strukturnya menjadi:
- `models/bertopic_model`
- `models/indobert_sentiment_binary/` (berisi `config.json`, `model.safetensors`, dll.)

*(Alternatif: Anda juga bisa men-generate ulang model BERTopic secara lokal dengan menjalankan `python setup_models.py`)*

### 3. Konfigurasi Environment Variables

Buat file `.env` di root direktori:

```env
GROQ_API_KEY=your_groq_api_key_here

# Opsional — jika ingin menggunakan PostgreSQL/Supabase
# DATABASE_URL=postgresql://user:password@host:port/dbname
```

### 3. Jalankan FastAPI Backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API akan tersedia di: **http://localhost:8000**
Dokumentasi Swagger: **http://localhost:8000/docs**

### 4. Jalankan Streamlit UI

```bash
streamlit run app.py
```

Dashboard akan tersedia di: **http://localhost:8501**

---

## 📡 API Endpoints

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/` | Health check + status model |
| `GET` | `/history` | Ambil riwayat prediksi dari database |
| `DELETE` | `/history` | Hapus riwayat database |
| `POST` | `/predict/sentiment` | Prediksi sentimen satu ulasan |
| `POST` | `/predict/topic` | Prediksi topik komplain satu ulasan |
| `POST` | `/predict/pipeline` | Full pipeline: sentimen + topik |
| `POST` | `/predict/batch` | Batch pipeline untuk banyak ulasan |

---

## 🧠 Model

| Model | Deskripsi | Akurasi |
|---|---|---|
| **IndoBERT Fine-tuned** | Klasifikasi sentimen biner (Positif/Negatif) | ~94% F1 (binary) |
| **BERTopic** | Pengelompokan topik komplain secara unsupervised | — |

**Hyperparameter IndoBERT Fine-tuning:**
- `learning_rate`: 2e-5
- `num_train_epochs`: 3
- `per_device_train_batch_size`: 16
- `weight_decay`: 0.01
- `eval_strategy`: epoch

---

## 📊 Fitur Dashboard Streamlit

| Halaman | Fitur |
|---|---|
| 📊 Business Analytics | Distribusi sentimen, kategori komplain, komparasi Shopee vs Tokopedia, AI Insights |
| 🔍 Real-Time Inference | Input manual, upload CSV scraping, prediksi batch, download hasil |
| 🗄️ Riwayat Database | Audit riwayat prediksi, metrik total, hapus riwayat |

---

## 🛠️ Tech Stack

- **NLP**: `transformers`, `sentence-transformers`, `bertopic`
- **Deep Learning**: `torch`, `IndoBERT (indobenchmark/indobert-base-p1)`
- **API**: `FastAPI`, `uvicorn`
- **UI**: `Streamlit`, `plotly`
- **Database**: `SQLite` (default) / `PostgreSQL` (cloud, via `psycopg2`)
- **LLM**: `Groq API` (LLaMA-3.3-70b-versatile)
- **Data**: `pandas`, `scikit-learn`

---

## 👤 Author

**Muhammad Rizki Fadhilla** — DSML40 Final Project
