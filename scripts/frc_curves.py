"""frc_curves.py — kurva FRC rata-rata per kondisi (PLAN_BAB3 tugas 2.3, Bab III 3.5).

Definisi FRC sama dengan frc_bands() di scripts/cal_metrics_ref.py: luminance BT.601,
satu cincin per 1 piksel jari-jari, DC dilewati, sumbu frekuensi f = q / qmax
(qmax = min(h, w) // 2, jadi f = 1 adalah Nyquist). Ukuran citra berbeda-beda, jadi
kurva tiap citra diinterpolasi ke grid bersama `--grid` titik di (0, 1] lalu dirata-rata.
SR dan GT dipotong ke ukuran terkecil keduanya, sama seperti cal_metrics_ref.

Contoh:
    python scripts/frc_curves.py --gt_dir testsets/RealSR-V3/gt \
        --sr baseline=out/RealSR-V3_baseline_s1_wavelet \
             partial=out/RealSR-V3_partial_v2.1m40_s1_wavelet \
             full=out/RealSR-V3_full_v2.1m40_s1_wavelet \
        --out out/frc_curve_RealSR-V3.csv

Keluaran CSV: kolom freq lalu satu kolom per label (rata-rata), ditambah <label>_sd
(simpangan baku antarcitra).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None]          # 1 x 3 x h x w


def frc_curve(sr, gt, eps=1e-12):
    """Kurva FRC 1 cincin per piksel, tanpa DC. Mengembalikan (f, curve) numpy."""
    lum = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    A = torch.fft.fft2(lum(sr).double())
    B = torch.fft.fft2(lum(gt).double())
    h, w = A.shape[-2:]
    fy = torch.fft.fftfreq(h) * h
    fx = torch.fft.fftfreq(w) * w
    ring = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).long().flatten()
    qmax = min(h, w) // 2
    nb = int(ring.max().item()) + 1

    def acc(v):
        out = torch.zeros(v.shape[0], nb, dtype=v.dtype)
        return out.index_add_(1, ring, v.flatten(1))

    num, d1, d2 = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    curve = num[:, 1:qmax + 1] / (torch.sqrt(d1[:, 1:qmax + 1] * d2[:, 1:qmax + 1]) + eps)
    f = np.arange(1, qmax + 1) / qmax
    return f, curve[0].numpy()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--sr", nargs="+", required=True, help="label=dir, satu per kondisi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=128)
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir)
    gts = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.suffix.lower() in EXTS}
    grid = np.arange(1, args.grid + 1) / args.grid
    conds = [s.split("=", 1) for s in args.sr]

    # nama yang sama di semua kondisi, supaya rata-ratanya berpasangan
    names = set(gts)
    for _, d in conds:
        names &= {p.stem for p in Path(d).iterdir() if p.suffix.lower() in EXTS}
    names = sorted(names)
    if not names:
        sys.exit("tidak ada nama citra yang sama antara GT dan semua kondisi SR")
    print(f"[frc_curves] {len(names)} citra, {len(conds)} kondisi", flush=True)

    res = {}
    for label, d in conds:
        srs = {p.stem: p for p in Path(d).iterdir() if p.suffix.lower() in EXTS}
        rows = []
        for n in names:
            sr, gt = load(srs[n]), load(gts[n])
            h = min(sr.shape[-2], gt.shape[-2]); w = min(sr.shape[-1], gt.shape[-1])
            f, c = frc_curve(sr[..., :h, :w], gt[..., :h, :w])
            rows.append(np.interp(grid, f, c))
        rows = np.stack(rows)
        res[label] = (rows.mean(0), rows.std(0, ddof=1) if len(rows) > 1 else rows[0] * 0)
        print(f"  {label}: mean FRC {rows.mean():.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["freq"] + [l for l, _ in conds] + [f"{l}_sd" for l, _ in conds])
        for i, g in enumerate(grid):
            wr.writerow([g] + [res[l][0][i] for l, _ in conds] + [res[l][1][i] for l, _ in conds])
    print(f"[frc_curves] -> {out}", flush=True)


if __name__ == "__main__":
    main()
