"""make_panels.py — panel crop kualitatif (PLAN_BAB3 tugas 2.4, Bab III 3.9).

Memilih citra dan posisi crop secara otomatis, supaya contoh tidak dipilih dengan mata:

  Citra  : `--n_win` citra dengan kenaikan FRC_HIGH `partial` terbesar terhadap baseline
           (dari CSV metrik per gambar), ditambah `--n_lose` citra dengan penurunan
           terbesar (kasus FGA kalah, dilaporkan supaya jujur). `--lose_min_hp` membuang
           kandidat kalah yang GT-nya hampir datar (rerata |HP| di bawah ambang), karena
           FRC_HIGH pada citra gelap/datar didominasi noise. Default 0 = tanpa saringan.
  Crop   : jendela `--crop` piksel (langkah crop/4) dengan selisih galat frekuensi tinggi
           terbesar antara baseline dan `partial`. Galat frekuensi tinggi =
           |HP(SR) - HP(GT)| pada luminance, HP = citra dikurangi Gaussian blur (sigma 2).
           Hanya jendela bertekstur (energi HP GT di kuartil atas) yang dipertimbangkan.
           Citra menang: jendela tempat `partial` paling memperbaiki; citra kalah:
           jendela tempat `partial` paling memperburuk.

Kolom: GT utuh dengan kotak crop, lalu crop GT / baseline / partial / full, masing-masing
dengan PSNR crop. Keluaran: out/figures/panel_<set>.png dan panel_<set>.csv (daftar crop).

Contoh:
    python scripts/make_panels.py --set RealSR-V3
    python scripts/make_panels.py --set ImageNet-Test --lose_min_hp 0.015
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
COLS = [("baseline", "baseline_s1_wavelet"), ("partial", "partial_v2.1m40_s1_wavelet"),
        ("full", "full_v2.1m40_s1_wavelet")]
BOX = "#f47230"


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def hp_lum(im):
    y = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    blur = np.asarray(Image.fromarray((y * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(2)), dtype=np.float64) / 255.0
    return y - blur


def box_mean(a, k, s):
    """Rata-rata a pada jendela k×k dengan langkah s (integral image)."""
    ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys = np.arange(0, a.shape[0] - k + 1, s)
    xs = np.arange(0, a.shape[1] - k + 1, s)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    tot = ii[Y + k, X + k] - ii[Y, X + k] - ii[Y + k, X] + ii[Y, X]
    return tot / (k * k), ys, xs


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="RealSR-V3")
    ap.add_argument("--n_win", type=int, default=4)
    ap.add_argument("--n_lose", type=int, default=1)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--metric", default="FRC_HIGH")
    ap.add_argument("--lose_min_hp", type=float, default=0.0)
    args = ap.parse_args()

    ts, k = args.set, args.crop
    gt_dir = ROOT / f"testsets/{ts}/gt"
    sr_dir = {lab: ROOT / f"out/{ts}_{suf}" for lab, suf in COLS}
    for d in [gt_dir, *sr_dir.values()]:
        if not d.is_dir():
            sys.exit(f"folder tidak ada: {d}")

    m = {lab: pd.read_csv(ROOT / f"out/metrics_{ts}_{suf}.csv").set_index("name")
         for lab, suf in COLS}
    d = (m["partial"][args.metric] - m["baseline"][args.metric]).dropna().sort_values()
    gt_dir = ROOT / f"testsets/{ts}/gt"
    lose = []
    for n in d.index:
        if len(lose) >= args.n_lose:
            break
        if args.lose_min_hp > 0:
            e = np.abs(hp_lum(load(next(gt_dir.glob(n + ".*"))))).mean()
            if e < args.lose_min_hp:
                print(f"  lewati {n} (kalah): rerata |HP| GT {e:.4f} < {args.lose_min_hp}")
                continue
        lose.append(n)
    picks = [(n, "menang") for n in d.index[::-1][:args.n_win]] + [(n, "kalah") for n in lose]

    rows = []
    for name, kind in picks:
        gt = load(next(gt_dir.glob(name + ".*")))
        sr = {lab: load(next(sr_dir[lab].glob(name + ".*"))) for lab, _ in COLS}
        h = min(gt.shape[0], *(v.shape[0] for v in sr.values()))
        w = min(gt.shape[1], *(v.shape[1] for v in sr.values()))
        gt = gt[:h, :w]
        sr = {l: v[:h, :w] for l, v in sr.items()}
        hg = hp_lum(gt)
        eb = np.abs(hp_lum(sr["baseline"]) - hg)
        ep = np.abs(hp_lum(sr["partial"]) - hg)
        score, ys, xs = box_mean(eb - ep, k, k // 4)    # > 0: partial lebih dekat ke GT
        # hanya jendela bertekstur (energi HP GT >= persentil 75), supaya crop tidak
        # jatuh di area datar yang selisihnya sekadar derau
        tex, _, _ = box_mean(hg ** 2, k, k // 4)
        score = np.where(tex >= np.percentile(tex, 75), score,
                         -np.inf if kind == "menang" else np.inf)
        idx = np.argmax(score) if kind == "menang" else np.argmin(score)
        y0, x0 = ys[idx // len(xs)], xs[idx % len(xs)]
        rows.append(dict(name=name, kind=kind, y=int(y0), x=int(x0), gt=gt, sr=sr,
                         d_partial=d[name],
                         d_full=m["full"][args.metric][name] - m["baseline"][args.metric][name]))
        print(f"  {name} ({kind}): Δ{args.metric} partial {d[name]:+.4f}, crop y={y0} x={x0}")

    ncol = 2 + len(COLS)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 2.45 * len(rows)))
    for i, r in enumerate(rows):
        y0, x0 = r["y"], r["x"]
        crop = lambda im: im[y0:y0 + k, x0:x0 + k]
        ax = axs[i, 0]
        ax.imshow(r["gt"])
        ax.add_patch(patches.Rectangle((x0, y0), k, k, fill=False, ec=BOX, lw=1.5))
        ax.set_title(f"{r['name']} ({r['kind']})\nΔ{args.metric} p {r['d_partial']:+.3f}, "
                     f"f {r['d_full']:+.3f}", fontsize=8, loc="left")
        g = crop(r["gt"])
        axs[i, 1].imshow(g, interpolation="nearest")
        axs[i, 1].set_title("GT", fontsize=8)
        for j, (lab, _) in enumerate(COLS):
            c = crop(r["sr"][lab])
            axs[i, 2 + j].imshow(c, interpolation="nearest")
            axs[i, 2 + j].set_title(f"{lab}  {psnr(c, g):.2f} dB", fontsize=8)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle(f"{ts}: crop {k}×{k} dipilih otomatis (galat frekuensi tinggi baseline − "
                 f"partial terbesar di area bertekstur; baris 'kalah' terkecil). dB = PSNR crop.",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = ROOT / "out/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"panel_{ts}.png", dpi=200, bbox_inches="tight")
    with open(out / f"panel_{ts}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["name", "kind", "y", "x", "crop", f"d_{args.metric}_partial",
                     f"d_{args.metric}_full"])
        for r in rows:
            wr.writerow([r["name"], r["kind"], r["y"], r["x"], k, r["d_partial"], r["d_full"]])
    print(f"  -> out/figures/panel_{ts}.png")


if __name__ == "__main__":
    main()
