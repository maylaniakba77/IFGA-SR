#!/usr/bin/env python
"""roundtrip_vae.py — uji round-trip VAE pada HR DIV2K (PLAN_BAB3 tugas 1.2, Bab III 3.2).

Proposal Subbab 2.3.5: citra HR di-encode lalu langsung di-decode oleh VAE
SD-Turbo tanpa difusi. FRC hasilnya terhadap HR asli menunjukkan seberapa
banyak frekuensi tinggi yang sudah hilang di decoder sendiri, sebelum FGA.
Decode yang sama diulang setelah FGA `partial` dan `full` dipasang: jika FRC
pita tinggi naik, FGA terbukti memperbaiki decoder secara langsung.

PROTOKOL
  - Setiap citra dipotong menjadi ubin 512x512 tanpa tumpang tindih, grid di
    tengah citra. 512 adalah ukuran yang selalu di-decode decoder di pipeline
    InvSR (patch LR 128 -> latent 64 -> HR 512), jadi decoder diuji pada skala
    kerjanya sendiri dan memori tetap kecil untuk varian `full`.
  - Latent mentah (tanpa scaling_factor) dipakai apa adanya: encode lalu decode
    langsung, jadi faktor skala saling meniadakan.
  - Encode SEKALI dengan VAE baseline (encoder tidak disentuh FGA), memakai
    latent_dist.mode() supaya deterministik. Semua kondisi men-decode latent
    yang identik.
  - VAE fp16 seperti inferensi; FGA tetap float32 (lihat FGAUpsample2D).
  - Metrik per ubin lalu dirata-rata per citra: PSNR (RGB, [0,1]), FRC_* (cincin
    1 piksel, pita sepertiga) dan FRC64_* (64 cincin isi sama). Fungsi FRC
    disalin apa adanya dari scripts/cal_metrics_ref.py, yang tidak dapat
    diimpor karena mem-parse argumen di level modul.

KELUARAN (di --out_dir)
  roundtrip_<kondisi>.csv        per citra; masukan scripts/stat_tests.py
  roundtrip_curve.csv            kurva FRC rata-rata semua ubin per kondisi
  roundtrip.md                   ringkasan rerata
"""

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fga_integration.patch_decoder import inject_fga   # noqa: E402


# --- salinan dari scripts/cal_metrics_ref.py (jaga tetap identik) ----------- #
def _lum(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def frc_curve(sr, gt, eps=1e-12):
    """Kurva FRC per cincin 1 piksel (sama dengan frc_bands), bentuk [b, qmax]."""
    A = torch.fft.fft2(_lum(sr).double())
    B = torch.fft.fft2(_lum(gt).double())
    h, w = A.shape[-2:]
    fy = torch.fft.fftfreq(h, device=A.device) * h
    fx = torch.fft.fftfreq(w, device=A.device) * w
    ring = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).long().flatten()
    qmax = min(h, w) // 2
    nb = int(ring.max().item()) + 1

    def acc(v):
        out = torch.zeros(v.shape[0], nb, dtype=v.dtype, device=v.device)
        return out.index_add_(1, ring, v.flatten(1))

    num, d1, d2 = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    return num[:, 1:qmax + 1] / (torch.sqrt(d1[:, 1:qmax + 1] * d2[:, 1:qmax + 1]) + eps)


def frc_bands_from_curve(curve):
    qmax = curve.shape[1]
    f = torch.arange(1, qmax + 1, device=curve.device).double() / qmax
    band = lambda lo, hi: curve[:, (f >= lo) & (f < hi)].mean().item()
    return (curve.mean().item(), band(0, 1 / 3), band(1 / 3, 2 / 3), band(2 / 3, 1.001))


def frc64(sr, gt, n_rings=64, top_frac=0.25, eps=1e-12):
    A = torch.fft.fft2(_lum(sr).double()).flatten(1)
    B = torch.fft.fft2(_lum(gt).double()).flatten(1)
    h, w = sr.shape[-2:]
    fy = torch.fft.fftfreq(h, device=A.device).double() * h
    fx = torch.fft.fftfreq(w, device=A.device).double() * w
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).flatten()
    qmax = min(h, w) // 2
    keep = (r > 0) & (r <= qmax)
    rk = r[keep]
    rs = torch.sort(rk).values
    idx = (torch.arange(1, n_rings, device=rk.device) * rs.numel()) // n_rings
    edges = rs[idx]
    ring = torch.bucketize(rk, edges, right=True)
    A, B = A[:, keep], B[:, keep]

    def acc(v):
        out = torch.zeros(v.shape[0], n_rings, dtype=v.dtype, device=v.device)
        return out.index_add_(1, ring, v)

    num, d1, d2 = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    curve = num / (torch.sqrt(d1 * d2) + eps)
    n_top = max(1, int(round(n_rings * top_frac)))
    return curve.mean().item(), curve[:, -n_top:].mean().item()
# --------------------------------------------------------------------------- #


METRICS = ["PSNR", "FRC_AUC", "FRC_LOW", "FRC_MID", "FRC_HIGH", "FRC64_AUC", "FRC64_TOP25"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--hr_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--conds", default="none",
                   help="daftar dipisah koma: none, atau <mode>=<path checkpoint>")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--tile_bs", type=int, default=4)
    p.add_argument("--save_png", type=int, default=0,
                   help="simpan ubin pertama dari N citra pertama per kondisi")
    return p.parse_args()


def load_vae():
    from diffusers import AutoencoderKL
    # Sumber bobot sama dengan gate_roundtrip/train_fga: HF cache di Volume.
    return AutoencoderKL.from_pretrained(
        "stabilityai/sd-turbo", subfolder="vae", torch_dtype=torch.float16).cuda().eval()


def tiles_of(path, t):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    h, w = a.shape[:2]
    nh, nw = h // t, w // t
    oy, ox = (h - nh * t) // 2, (w - nw * t) // 2
    out = [a[oy + i * t: oy + (i + 1) * t, ox + j * t: ox + (j + 1) * t]
           for i in range(nh) for j in range(nw)]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def main():
    # Locale container Modal = ASCII; tabel memakai "×" dan "Δ"
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.hr_dir).iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg"})[: args.n]
    assert paths, f"tidak ada citra di {args.hr_dir}"

    conds = []
    for c in args.conds.split(","):
        c = c.strip()
        if c == "none":
            conds.append(("none", "none", None))
        else:
            mode, ckpt = c.split("=", 1)
            label = f"{mode}_{Path(ckpt).parent.name.split(f'fga_{mode}_', 1)[-1]}"
            conds.append((label, mode, ckpt))
    print(f"[roundtrip] {len(paths)} citra, kondisi: {[c[0] for c in conds]}", flush=True)

    # 1) Encode sekali dengan VAE baseline
    vae = load_vae()
    data = []                                    # (nama, hr_tiles cpu, latents cpu)
    with torch.no_grad():
        for p in paths:
            hr = tiles_of(p, args.tile)
            lat = torch.cat([
                vae.encode((hr[i:i + args.tile_bs].cuda().half() * 2 - 1)).latent_dist.mode()
                for i in range(0, len(hr), args.tile_bs)]).cpu()
            data.append((p.stem, hr, lat))
    n_tiles = sum(len(h) for _, h, _ in data)
    print(f"[roundtrip] {n_tiles} ubin {args.tile}x{args.tile} di-encode", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Decode per kondisi
    curves, summary = {}, {}
    for label, mode, ckpt in conds:
        vae = load_vae()
        if mode != "none":
            sd = torch.load(ckpt, map_location="cuda")
            assert sd["mode"] == mode, f"{ckpt}: mode {sd['mode']} != {mode}"
            inject_fga(vae, mode=mode, inner_dim=sd.get("inner_dim", 64))
            missing, unexpected = vae.load_state_dict(sd["state_dict"], strict=False)
            assert not unexpected, f"kunci tak terduga: {unexpected[:5]}"
            assert not [k for k in missing if ".fga." in k], "bobot FGA tidak termuat"
            print(f"[roundtrip] {label}: FGA step {sd.get('step')} dari {ckpt}", flush=True)
        vae.eval()

        rows, curve_sum = [], None
        png_dir = out_dir / f"png_{label}"
        with torch.no_grad():
            for k, (name, hr, lat) in enumerate(data):
                rec = torch.cat([
                    ((vae.decode(lat[i:i + args.tile_bs].cuda()).sample.float()
                      .clamp(-1, 1) + 1) / 2)
                    for i in range(0, len(lat), args.tile_bs)])
                gt = hr.cuda()
                mse = ((rec - gt) ** 2).flatten(1).mean(1)
                psnr = (10 * torch.log10(1 / mse.clamp_min(1e-12))).mean().item()
                curve = frc_curve(rec, gt)
                auc, lo, mid, hi = frc_bands_from_curve(curve)
                f64, f64t = frc64(rec, gt)
                rows.append([name, psnr, auc, lo, mid, hi, f64, f64t])
                cs = curve.sum(0)
                curve_sum = cs if curve_sum is None else curve_sum + cs
                if k < args.save_png:
                    png_dir.mkdir(exist_ok=True)
                    a = (rec[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
                    Image.fromarray(a).save(png_dir / f"{name}.png")

        with open(out_dir / f"roundtrip_{label}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name", *METRICS])
            w.writerows(rows)
        curves[label] = (curve_sum / n_tiles).cpu().numpy()
        summary[label] = [float(np.mean([r[i + 1] for r in rows])) for i in range(len(METRICS))]
        print(f"[roundtrip] {label}: " + ", ".join(
            f"{m} {v:.4f}" for m, v in zip(METRICS, summary[label])), flush=True)
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    # 3) Kurva dan ringkasan
    labels = list(curves)
    q = len(next(iter(curves.values())))
    with open(out_dir / "roundtrip_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["freq", *labels])
        for i in range(q):
            w.writerow([(i + 1) / q, *[float(curves[l][i]) for l in labels]])

    lines = [f"# Round-trip VAE DIV2K ({len(paths)} citra, {n_tiles} ubin {args.tile}×{args.tile})",
             "", "| Kondisi | " + " | ".join(METRICS) + " |",
             "|---" * (len(METRICS) + 1) + "|"]
    for l in labels:
        lines.append(f"| {l} | " + " | ".join(
            f"{v:.2f}" if m == "PSNR" else f"{v:.4f}" for m, v in zip(METRICS, summary[l])) + " |")
    md = "\n".join(lines) + "\n"
    (out_dir / "roundtrip.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
