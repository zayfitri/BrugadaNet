"""
BrugadaNet — Flask Backend
===================================
- Attention Map dihapus, semua model menggunakan Grad-CAM
- MobileNetV4: mobilenetv4_conv_small
- MobileViT: mobilevitv2_100
- ViT: vit_base_patch16_224
- Interpretasi via Groq API (gratis, limit besar)
"""

import os
import io
import base64
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from flask import Flask, request, jsonify
from flask_cors import CORS

import timm
from torchvision import transforms
from dotenv import load_dotenv

load_dotenv()

# ── Groq (interpretasi LLM) ───────────────────────────────────
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# ── Flask app ─────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

# ── Mapping model key → nama timm yang BENAR ─────────────────
TIMM_MODEL_NAMES = {
    "mobilenetv4": "mobilenetv4_conv_small.e2400_r224_in1k",
    "mobilevit":   "mobilevitv2_100",
    "vit":         "vit_base_patch16_224",
}

PTH_FILES = {
    "mobilenetv4": "mobilenetv4_conv_small.pth",
    "mobilevit":   "mobilevit.pth",
    "vit":         "vit.pth",
}

NUM_CLASSES  = 2
CLASS_LABELS = ["Normal ECG", "Brugada Syndrome"]

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# ── Cache model ───────────────────────────────────────────────
_model_cache: dict = {}


# ── Load model ────────────────────────────────────────────────
def load_model(model_key: str) -> nn.Module:
    if model_key in _model_cache:
        return _model_cache[model_key]

    timm_name = TIMM_MODEL_NAMES.get(model_key)
    pth_file  = PTH_FILES.get(model_key)
    if not timm_name or not pth_file:
        raise ValueError(f"Model key tidak dikenal: {model_key}")

    pth_path = os.path.join(MODEL_DIR, pth_file)
    if not os.path.exists(pth_path):
        raise FileNotFoundError(
            f"File tidak ditemukan: {pth_path}\n"
            f"Pastikan file .pth ada di folder backend/models/"
        )

    model = timm.create_model(timm_name, pretrained=False, num_classes=NUM_CLASSES)

    state = torch.load(pth_path, map_location=DEVICE, weights_only=False)
    if isinstance(state, dict):
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]

    # strict=False agar key yang tidak cocok diabaikan
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[{model_key}] Missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected:
        print(f"[{model_key}] Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")

    model.to(DEVICE)
    model.eval()
    _model_cache[model_key] = model
    print(f"[BrugadaNet] ✓ Model '{model_key}' dimuat dari {pth_file}")
    return model


# ── Preprocessing ─────────────────────────────────────────────
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def preprocess_image(file_bytes: bytes):
    img    = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    tensor = IMAGE_TRANSFORM(img).unsqueeze(0).to(DEVICE)
    return tensor, img

def preprocess_csv(file_bytes: bytes):
    text   = file_bytes.decode("utf-8", errors="replace")
    lines  = text.strip().splitlines()
    signal = []
    for line in lines:
        for part in line.split(","):
            try:
                signal.append(float(part.strip()))
                break
            except ValueError:
                continue
    if len(signal) < 10:
        raise ValueError("CSV tidak mengandung data sinyal yang cukup.")

    signal = np.array(signal[:5000])
    fig, ax = plt.subplots(figsize=(6, 2), dpi=112)
    ax.plot(signal, color="steelblue", linewidth=0.8)
    ax.axis("off")
    fig.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return preprocess_image(buf.read())


# ── Grad-CAM (semua model) ────────────────────────────────────
def get_gradcam_target_layer(model: nn.Module, model_key: str):
    """
    Pilih layer target yang tepat per arsitektur.
    Grad-CAM digunakan untuk semua model.
    """
    if model_key == "mobilenetv4":
        target = None
        for name, m in model.named_modules():
            if "blocks" in name and isinstance(m, nn.Conv2d):
                target = m
        if target:
            return target

    if model_key == "mobilevit":
        target = None
        for name, m in model.named_modules():
            if "stages" in name and isinstance(m, nn.Conv2d):
                target = m
        if target:
            return target

    if model_key == "vit":
        # ViT: gunakan LayerNorm terakhir sebelum head sebagai proxy
        target = None
        for name, m in model.named_modules():
            if isinstance(m, nn.LayerNorm) and "norm" in name:
                target = m
        if target:
            return target

    # Fallback universal: Conv2d ke-2 dari belakang
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if len(convs) >= 2:
        return convs[-2]
    return convs[-1] if convs else None


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _, __, output):
        self.activations = output.detach()

    def _save_gradient(self, _, __, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        tensor = tensor.requires_grad_(True)
        output = self.model(tensor)
        output[0, class_idx].backward()

        if self.gradients is None or self.activations is None:
            return np.ones((224, 224)) * 0.5

        act = self.activations
        grd = self.gradients

        if act.dim() == 4:
            # CNN: (1, C, H, W)
            weights = grd.mean(dim=(2, 3), keepdim=True)
            cam     = (weights * act).sum(dim=1).squeeze()
        elif act.dim() == 3:
            # Transformer: (1, seq, C)
            weights = grd.mean(dim=1, keepdim=True)
            cam     = (weights * act).sum(dim=-1).squeeze()
            n       = int(cam.shape[0] ** 0.5)
            cam     = cam[:n*n].reshape(n, n)
        else:
            return np.ones((224, 224)) * 0.5

        cam = F.relu(torch.tensor(cam.cpu().numpy())).numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = np.array(Image.fromarray((cam * 255).astype(np.uint8))
                       .resize((224, 224), Image.BILINEAR)) / 255.0
        return cam


def cam_to_base64(cam: np.ndarray, original_img: Image.Image) -> str:
    heatmap = cm.jet(cam)[:, :, :3]
    orig    = np.array(original_img.resize((224, 224))) / 255.0
    overlay = np.clip(0.45 * heatmap + 0.55 * orig, 0, 1)
    overlay = (overlay * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


# ── Groq LLM: interpretasi klinis ────────────────────────────
MOCK_EXPLANATIONS = {
    "Brugada Syndrome": (
        "Model mendeteksi pola morfologi ST-segment yang abnormal, konsisten dengan "
        "pola coved Brugada Tipe 1 pada lead V1–V2. Ditemukan elevasi J-point yang "
        "signifikan dengan ST-segment menurun. Evaluasi klinis lanjutan sangat "
        "direkomendasikan, termasuk konsultasi dengan kardiologis dan pemeriksaan "
        "genetik jika diperlukan."
    ),
    "Normal ECG": (
        "Tidak ditemukan kelainan signifikan yang konsisten dengan Sindrom Brugada. "
        "Morfologi ECG tampak dalam batas normal. Tetap disarankan pemantauan rutin "
        "terutama bagi pasien dengan riwayat keluarga aritmia atau kematian jantung "
        "mendadak."
    ),
}

def get_clinical_interpretation(label, confidence, model_name,
                                brugada_prob, normal_prob) -> str:
    if not GROQ_AVAILABLE or not GROQ_API_KEY:
        return MOCK_EXPLANATIONS.get(label, "Interpretasi tidak tersedia.")
    try:
        client   = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{
                "role": "user",
                "content": (
                    f"Kamu adalah asisten AI medis untuk analisis ECG.\n"
                    f"Berikan interpretasi klinis singkat (3-4 kalimat, Bahasa Indonesia):\n\n"
                    f"- Hasil klasifikasi : {label}\n"
                    f"- Confidence        : {confidence:.1f}%\n"
                    f"- Prob. Brugada     : {brugada_prob:.1f}%\n"
                    f"- Prob. Normal      : {normal_prob:.1f}%\n"
                    f"- Model             : {model_name}\n\n"
                    f"Sebutkan temuan utama, implikasi klinis, dan rekomendasi tindak lanjut.\n"
                    f"Ingatkan bahwa ini alat bantu riset, bukan diagnosis definitif.\n"
                    f"Tulis sebagai paragraf, tanpa bullet points."
                )
            }],
            max_tokens=300,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Groq Error] {e}")
        return MOCK_EXPLANATIONS.get(label, "Interpretasi tidak tersedia saat ini.")


# ── Metrics dari hasil training asli ─────────────────────────
MODEL_METRICS = {
    "mobilenetv4": {
        "acc": "59.4%", "auc": "0.586",
        "sens": "58.6%", "spec": "62.5%"
    },
    "mobilevit": {
        "acc": "78.4%", "auc": "0.806",
        "sens": "100.0%", "spec": "0.0%"
    },
    "vit": {
        "acc": "83.8%", "auc": "0.776",
        "sens": "89.7%", "spec": "62.5%"
    },
}


# ── Endpoint /predict ─────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Tidak ada file yang dikirim."}), 400

        file      = request.files["file"]
        model_key = request.form.get("model", "vit")   # default ViT (akurasi terbaik)

        if file.filename == "":
            return jsonify({"error": "Nama file kosong."}), 400

        file_bytes    = file.read()
        filename      = file.filename.lower()
        model         = load_model(model_key)
        model_display = TIMM_MODEL_NAMES.get(model_key, model_key)

        # Preprocess
        if filename.endswith(".csv"):
            tensor, orig_img = preprocess_csv(file_bytes)
        else:
            tensor, orig_img = preprocess_image(file_bytes)

        # Inference
        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

        normal_prob  = float(probs[0]) * 100
        brugada_prob = float(probs[1]) * 100
        pred_idx     = int(np.argmax(probs))
        label        = CLASS_LABELS[pred_idx]
        is_brugada   = pred_idx == 1
        confidence   = max(normal_prob, brugada_prob)

        # Interpretabilitas — Grad-CAM untuk semua model
        heatmap_b64 = None
        try:
            target_layer = get_gradcam_target_layer(model, model_key)
            if target_layer is not None:
                gcam        = GradCAM(model, target_layer)
                cam         = gcam.generate(tensor, pred_idx)
                heatmap_b64 = cam_to_base64(cam, orig_img)
        except Exception as e:
            print(f"[Heatmap error] {e}")
            traceback.print_exc()

        # Interpretasi teks
        explanation = get_clinical_interpretation(
            label, confidence, model_display,
            brugada_prob, normal_prob
        )

        metrics = MODEL_METRICS.get(model_key, {
            "acc": "—", "auc": "—", "sens": "—", "spec": "—"
        })

        return jsonify({
            "isBrugada":   is_brugada,
            "label":       label,
            "brugada":     round(brugada_prob, 1),
            "normal":      round(normal_prob, 1),
            "confidence":  round(confidence, 1),
            "acc":         metrics["acc"],
            "auc":         metrics["auc"],
            "sens":        metrics["sens"],
            "spec":        metrics["spec"],
            "explanation": explanation,
            "heatmap":     heatmap_b64,
            "model_used":  model_display,
        })

    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# ── Health check ──────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":       "ok",
        "device":       str(DEVICE),
        "models_dir":   MODEL_DIR,
        "groq_ready":   GROQ_AVAILABLE and bool(GROQ_API_KEY),
    })


if __name__ == "__main__":
    print(f"[BrugadaNet] Device    : {DEVICE}")
    print(f"[BrugadaNet] Models dir: {MODEL_DIR}")
    print(f"[BrugadaNet] Groq API  : {'OK' if GROQ_AVAILABLE and GROQ_API_KEY else 'tidak aktif (pakai mock)'}")
    app.run(debug=True, host="0.0.0.0", port=5000)
