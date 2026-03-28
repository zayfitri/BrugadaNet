# BrugadaNet — AI ECG Analysis for Brugada Syndrome Detection

> 🫀 Deep learning system untuk deteksi Brugada Syndrome dari sinyal ECG menggunakan MobileNetV4 Conv Small, MobileViT, dan Vision Transformer — dilengkapi visualisasi Grad-CAM dan interpretasi klinis otomatis via LLM.

---

## 📁 Struktur Folder

```
brugadanet/
├── backend/
│   ├── app.py                      ← Flask server utama
│   ├── requirements.txt            ← Dependensi Python
│   ├── .env.example                ← Template environment variables
│   ├── .env                        ← ⚠️ JANGAN di-commit! (berisi API key)
│   └── models/                     ← ⚠️ Taruh file .pth di sini!
│       ├── mobilenetv4_conv_small.pth
│       ├── mobilevit.pth
│       └── vit.pth
└── frontend/
    ├── index.html                  ← Halaman utama
    ├── script.js                   ← JS yang terhubung ke backend
    ├── style.css                   ← CSS utama
    ├── style-additions.css         ← CSS tambahan (error state)
    └── img/                        ← Foto tim
        ├── foto-yunnifa.jpeg
        ├── foto-tiara.png
        └── foto-isnaini.png
```

---

## ⚙️ Langkah Setup

### 1. Clone Repository

```bash
git clone https://github.com/username/brugadanet.git
cd brugadanet
```

### 2. Siapkan Backend

```bash
# Masuk ke folder backend
cd backend

# Buat virtual environment
python -m venv venv

# Aktifkan venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependensi
pip install -r requirements.txt
```

### 3. Taruh File Model

> ⚠️ File `.pth` tidak ikut ter-upload ke GitHub karena ukurannya besar. Download secara terpisah lalu taruh di folder `backend/models/`.

```
backend/models/mobilenetv4_conv_small.pth
backend/models/mobilevit.pth
backend/models/vit.pth
```

Nama file **harus persis sama** seperti di atas.

### 4. Setup Environment Variables

```bash
# Salin template (dari dalam folder backend/)
cp .env.example .env
```

Buka file `.env` lalu isi API key:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx
```

> Jika belum punya Groq API key, backend tetap berjalan menggunakan teks interpretasi mock (tidak perlu API key untuk demo).
> Daftar gratis di: https://console.groq.com

### 5. Jalankan Backend

```bash
# Dari folder backend/ dengan venv aktif
python app.py
```

Output yang diharapkan:

```
[BrugadaNet] Device    : cpu
[BrugadaNet] Models dir: /path/to/backend/models
[BrugadaNet] Groq API  : OK
 * Running on http://0.0.0.0:5000
```

### 6. Jalankan Frontend

Buka `frontend/index.html` di browser. Cara termudah:

**Opsi A — VS Code Live Server:**
- Install extension "Live Server" di VS Code
- Klik kanan `index.html` → `Open with Live Server`
- Otomatis terbuka di `http://localhost:5500`

**Opsi B — Python HTTP Server:**

```bash
# Dari folder frontend/
python -m http.server 5500
# Buka: http://localhost:5500
```

---

## 🔄 Cara Kerja Sistem

```
User upload file ECG (PNG / CSV)
            ↓
    script.js → POST /predict
            ↓
    Flask: load model .pth (timm)
            ↓
        Inferensi model
    (MobileNetV4 / MobileViT / ViT)
            ↓
      Grad-CAM heatmap dibuat
            ↓
    Groq LLM → interpretasi klinis
            ↓
     JSON response → ditampilkan di UI
```

---

## 🧠 Model yang Digunakan

| Model | File | Accuracy | AUC | Sensitivity | Specificity |
|-------|------|----------|-----|-------------|-------------|
| MobileNetV4 Conv Small | `mobilenetv4_conv_small.pth` | 59.4% | 0.586 | 58.6% | 62.5% |
| MobileViT | `mobilevit.pth` | 78.4% | 0.806 | 100.0% | 0.0% |
| ViT Base | `vit.pth` | 83.8% | 0.776 | 89.7% | 62.5% |

Dataset: **PhysioNet Brugada-HUCA** — 363 subjek (76 Brugada, 287 Normal)

---

## 🛠️ Troubleshooting

| Problem | Solusi |
|---------|--------|
| `FileNotFoundError: models/xxx.pth` | Pastikan file `.pth` sudah ada di `backend/models/` dengan nama yang tepat |
| `CORS error` di browser | Pastikan backend berjalan di port 5000 |
| `Module not found: timm` | Jalankan `pip install timm` di dalam virtual environment |
| `state_dict mismatch` | `strict=False` sudah aktif, cek log terminal untuk detail |
| Groq API tidak merespons | Cek `GROQ_API_KEY` di `.env`, atau biarkan pakai teks mock |
| CSV tidak terbaca | Pastikan CSV berisi nilai numerik, satu nilai per baris |
| Tombol Analyze tidak aktif | Pastikan file sudah ter-upload ke zona upload terlebih dahulu |

---

## ⚠️ Disclaimer

> Sistem ini dikembangkan **hanya untuk keperluan riset dan akademik**.
> Bukan pengganti diagnosis klinis oleh kardiologis profesional.
> Jangan gunakan sebagai acuan medis tanpa evaluasi dokter spesialis.

---

## 👩‍💻 Tim

| Nama | Peran |
|------|-------|
| Yunnifa Nur Lailli | Lead ML Engineer — Deep Learning |
| Tiara Cahyadien Syifa Hernowo | Healthcare Consultant — ECG Processing |
| Isnaini Zayyana Fitri | Web & Interface — UX / Frontend |

---

*PhysioNet Brugada-HUCA · Deep Learning ECG Classification · 2026*
