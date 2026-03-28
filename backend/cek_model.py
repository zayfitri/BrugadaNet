# cek_model.py — jalankan: python cek_model.py
import torch

models = {
    "mobilenetv4": "models/mobilenetv4_conv_small.pth",
    "mobilevit":   "models/mobilevit.pth",
    "vit":         "models/vit.pth",
}

for nama, path in models.items():
    print(f"\n{'='*50}")
    print(f"Model: {nama} — {path}")
    try:
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict):
            if "model" in state:
                state = state["model"]
            elif "state_dict" in state:
                state = state["state_dict"]
        keys = list(state.keys())
        print(f"Jumlah keys: {len(keys)}")
        print(f"5 keys pertama:")
        for k in keys[:5]:
            print(f"  {k} → {state[k].shape}")
        print(f"Keys terakhir:")
        for k in keys[-3:]:
            print(f"  {k} → {state[k].shape}")
    except Exception as e:
        print(f"ERROR: {e}")