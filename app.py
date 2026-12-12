"""
Demo web Multinex (Low-light Image Enhancement, CVPR 2026) dengan Gradio.

Letakkan file ini di ROOT repo https://github.com/albrateanu/Multinex
(sejajar dengan folder Enhancement/, Options/, pretrained_weights/, basicsr/),
lalu jalankan:  python app.py

Catatan:
- Kode model, bobot, dan konfigurasi berasal dari repo resmi Multinex
  (lisensi PolyForm Noncommercial 1.0.0 -> hanya untuk riset/pendidikan non-komersial).
- Pemuatan model memakai make_model() milik repo (Enhancement/test_noref.py).
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # niqe_utils membaca 'Enhancement/niqe_pris_params.npz' secara relatif
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Enhancement"))

import cv2
import gradio as gr
import numpy as np
import torch

from basicsr.utils.options import parse as parse_opt
from niqe_utils import calculate_niqe
from test_noref import make_model, pad_to_factor, self_ensemble

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = {
    "Multinex 45K - bobot NoRef (default)": (
        "Options/Multinex_LOL-v2-synthetic.yaml",
        "pretrained_weights/Multinex_dagger_NoRef.pth",
    ),
    "Multinex 45K - bobot LOL-v1": (
        "Options/Multinex_LOL-v1.yaml",
        "pretrained_weights/Multinex_LOL-v1.pth",
    ),
    "Multinex 45K - bobot LOL-v2-real": (
        "Options/Multinex_LOL-v2-real.yaml",
        "pretrained_weights/Multinex_LOL-v2-real.pth",
    ),
    "Multinex-Nano 0,7K - bobot NoRef": (
        "Options/Multinex-Nano_LOL-v2-synthetic.yaml",
        "pretrained_weights/Multinex-Nano_dagger_NoRef.pth",
    ),
}

_cache = {}


def get_model(name):
    if name not in _cache:
        yaml_path, weight_path = MODELS[name]
        opt = parse_opt(yaml_path, is_train=False)
        opt["dist"] = False
        if DEVICE.type == "cpu":
            opt["num_gpu"] = 0  # tanpa ini BasicSR mencoba memakai CUDA
        net = make_model(opt, os.path.abspath(weight_path), DEVICE)
        n_params = sum(p.numel() for p in net.parameters())
        _cache[name] = (net, n_params)
    return _cache[name]


def safe_niqe(rgb_uint8):
    try:
        return float(calculate_niqe(rgb_uint8))
    except Exception:
        return float("nan")


def enhance(image, model_name, denoise_strength, use_ensemble, max_side, compute_niqe):
    if image is None:
        return None, "Upload foto dulu."

    img = image[..., :3].astype(np.uint8)
    h0, w0 = img.shape[:2]
    if max(h0, w0) > max_side:
        s = max_side / max(h0, w0)
        img = cv2.resize(img, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)

    t_denoise = 0.0
    if denoise_strength and denoise_strength > 0:
        t_d0 = time.perf_counter()
        # Kurangi noise SEBELUM dicerahkan, karena Multinex bisa memperkuat noise
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        bgr = cv2.fastNlMeansDenoisingColored(
            bgr, None, float(denoise_strength), float(denoise_strength), 7, 21
        )
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_denoise = time.perf_counter() - t_d0

    net, n_params = get_model(model_name)

    x = torch.from_numpy((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
    x = x.unsqueeze(0).contiguous().to(DEVICE)
    x, (h, w) = pad_to_factor(x, 32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        y = self_ensemble(x, net) if use_ensemble else net(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    y = y[:, :, :h, :w]
    out = torch.clamp(y, 0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    out = (out * 255.0 + 0.5).astype(np.uint8)

    t_niqe = 0.0
    if compute_niqe:
        t_n0 = time.perf_counter()
        niqe_in, niqe_out = safe_niqe(img), safe_niqe(out)
        t_niqe = time.perf_counter() - t_n0
        niqe_line = (f"**NIQE sebelum -> sesudah:** {niqe_in:.2f} -> {niqe_out:.2f} "
                     f"(lebih kecil = lebih baik)")
    else:
        niqe_line = "**NIQE:** dilewati (centang 'Hitung NIQE' kalau perlu angkanya)"
    info = (
        f"**Model:** {model_name}  \n"
        f"**Parameter:** {n_params:,}  \n"
        f"**Perangkat:** {DEVICE.type.upper()}  \n"
        f"**Ukuran diproses:** {img.shape[1]}x{img.shape[0]} px  \n"
        f"**Pengaturan:** denoise={int(denoise_strength or 0)}, "
        f"self-ensemble={'ya' if use_ensemble else 'tidak'}  \n"
        f"**Waktu:** denoise {t_denoise:.1f} s | model {dt:.1f} s | NIQE {t_niqe:.1f} s  \n"
        + niqe_line
    )
    return out, info


with gr.Blocks(title="Multinex - Low-light Image Enhancement") as demo:
    gr.Markdown(
        "# Multinex: perbaikan foto gelap\n"
        "Demo tugas Visi Komputer berdasarkan paper *Multinex: Lightweight Low-light "
        "Image Enhancement via Multi-prior Retinex* (CVPR 2026, Brateanu dkk.). "
        "Upload foto yang gelap, lalu lihat hasilnya."
    )
    with gr.Row():
        inp = gr.Image(label="Foto gelap (input)", type="numpy")
        out = gr.Image(label="Hasil Multinex", type="numpy", format="png")
    model_choice = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Varian model")
    denoise = gr.Slider(0, 15, value=0, step=1,
                        label="Kekuatan denoise sebelum perbaikan (0 = mati)")
    ensemble = gr.Checkbox(value=False,
                           label="Self-ensemble (lebih halus, sekitar 8x lebih lambat)")
    max_side = gr.Slider(800, 4000, value=2600, step=100,
                         label="Sisi terpanjang maksimum (px). Naikkan untuk hasil lebih tajam; "
                               "turunkan kalau memori habis atau terlalu lambat")
    niqe_box = gr.Checkbox(value=False, label="Hitung NIQE (lambat untuk foto besar)")
    btn = gr.Button("Perbaiki foto", variant="primary")
    stats = gr.Markdown()
    btn.click(enhance, [inp, model_choice, denoise, ensemble, max_side, niqe_box], [out, stats])
    gr.Markdown(
        "Kode dan bobot model: [albrateanu/Multinex](https://github.com/albrateanu/Multinex), "
        "lisensi PolyForm Noncommercial 1.0.0. Demo ini hanya untuk keperluan "
        "pendidikan non-komersial."
    )

if __name__ == "__main__":
    demo.launch()
