"""make_figures.py — tabel kalibrasi dan grafik Bab III (PLAN_BAB3 tugas 2.2, 2.3, 2.5).

Semua masukan sudah ada di repo; tidak butuh GPU. Keluaran ke out/figures/:

  2.2  kalibrasi_runs.md      tabel run v2–v7 dan v2.1*: config yang berbeda dari v2.1m40,
                              checkpoint terbaik, metrik validasi
       train_v2.1m40.png      kurva loss training dan metrik validasi v2.1m40 (+ nolp)
  2.3  frc_<set>.png          kurva FRC rata-rata per kondisi dan selisihnya terhadap
                              baseline, dari out/frc_curve_<set>.csv dan
                              out/roundtrip_DIV2K/roundtrip_curve.csv
  2.5  delta_<set>.png        bar Δ% per metrik per kondisi, dari out/stat_<set>.csv,
                              bar pucat = tidak berbeda nyata (q BH ≥ 0,05)
       gain_RealSR-V3.png     Δ% terhadap baseline sebagai fungsi gain, dari
                              out/stat_RealSR-V3_gain.csv dan out/stat_RealSR-V3.csv

Pemakaian:  python scripts/make_figures.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "figures"

# Warna mengikuti entitas, bukan urutan. Baseline netral (abu-abu) karena ia acuan.
# nolp memakai garis putus-putus / arsir supaya identitas tidak hanya dari warna.
COLOR = {"baseline": "#666666", "none": "#666666",
         "partial": "#257de0", "full": "#f47230",
         "partial_nolp": "#00b894", "full_nolp": "#f2a600"}
LABEL = {"baseline": "baseline", "none": "baseline",
         "partial": "partial", "full": "full",
         "partial_nolp": "partial tanpa LPIPS", "full_nolp": "full tanpa LPIPS"}
DASH = {"partial_nolp": (0, (5, 2)), "full_nolp": (0, (5, 2))}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def canon(label):
    """'partial_v2.1m40nolp' -> 'partial_nolp', 'none' -> 'baseline'."""
    if label in ("none", "baseline"):
        return "baseline"
    m = label.split("_")[0]
    return f"{m}_nolp" if "nolp" in label else m


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  -> out/figures/{name}")


# ---------------------------------------------------------------- 2.2 kalibrasi
RUN_KEYS = ["data_dir", "w_pixel", "pixel_type", "w_freq", "freq_mode", "freq_cutoff",
            "w_lpips", "lpips_net", "w_sharp", "sharp_ratio", "sharp_over", "sharp_patch",
            "w_chroma", "w_range", "w_gan", "gan_start", "d_lr", "select_by", "iters"]


def best_of(vals, select_by):
    # sama dengan SELECT di fga_integration/train_fga.py
    key = {"loss": "loss_total", "sharp": "lap_dev"}.get(select_by, select_by)
    if not vals or key not in vals[0]["val"]:
        return None, key
    f = max if key == "psnr" else min
    return f(vals, key=lambda r: r["val"][key]), key


def runs_table():
    ref = json.load(open(ROOT / "experiments/fga_partial_v2.1m40/config.json"))
    rows = []
    for d in sorted(glob.glob(str(ROOT / "experiments/fga_*"))):
        c, h = Path(d) / "config.json", Path(d) / "history.json"
        if not c.exists():
            continue
        cf = json.load(open(c))
        if cf.get("iters", 0) < 1000:          # smoke test, bukan run kalibrasi
            continue
        H = json.load(open(h)) if h.exists() else []
        vals = [r for r in H if "val" in r]
        b, key = best_of(vals, cf.get("select_by", "lpips"))
        diff = {k: cf.get(k) for k in RUN_KEYS
                if k != "data_dir" and cf.get(k) != ref.get(k) and cf.get(k) is not None}
        v = b["val"] if b else {}
        rows.append({
            "run": Path(d).name.replace("fga_", ""),
            "data": cf.get("data_dir", "").replace("/vol/", ""),
            "beda dari v2.1m40": ", ".join(f"{k}={x}" for k, x in diff.items()) or "—",
            "pilih": f"{key}",
            "step terbaik": b["step"] if b else "",
            "PSNR": f"{v['psnr']:.2f}" if "psnr" in v else "",
            "LPIPS": f"{v['lpips']:.4f}" if "lpips" in v else "",
            "spec": f"{v['spec']:.3f}" if "spec" in v else "",
            "lap_ratio": f"{v['lap_ratio']:.2f}" if "lap_ratio" in v else "",
        })
    df = pd.DataFrame(rows)
    lines = [
        "# Run kalibrasi FGA (dibuat oleh scripts/make_figures.py)",
        "",
        "Metrik = validasi pada checkpoint terbaik menurut kolom *pilih* (`select_by`).",
        "Set validasi mengikuti `data`: `cache` (DIV2K), `cache_mix` (campuran LSDIR+FFHQ),",
        "`cache_mix40k` (campuran 40k). Angka antarbaris dengan `data` berbeda TIDAK",
        "sebanding langsung. `lap_ratio` = energi Laplacian SR / GT (1 = setajam GT);",
        "`spec` = kemiripan spektrum. Kolom kosong = metrik itu belum dicatat oleh versi",
        "skrip training saat run tersebut.",
        "",
        "| " + " | ".join(df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(x) for x in r.values) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kalibrasi_runs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  -> out/figures/kalibrasi_runs.md")


def train_curves():
    runs = [("partial", "v2.1m40"), ("full", "v2.1m40"),
            ("partial_nolp", "v2.1m40nolp"), ("full_nolp", "v2.1m40nolp")]
    panels = [("train loss_pixel + loss_freq", None), ("val PSNR (dB)", "psnr"),
              ("val LPIPS-VGG", "lpips"), ("val lap_ratio", "lap_ratio")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.0))
    for ent, tag in runs:
        m = ent.split("_")[0]
        p = ROOT / f"experiments/fga_{m}_{tag}/history.json"
        if not p.exists():
            continue
        H = json.load(open(p))
        tr = [r for r in H if "loss_pixel" in r]
        va = [r for r in H if "val" in r]
        kw = dict(color=COLOR[ent], ls=DASH.get(ent, "-"), label=LABEL[ent])
        # loss_total berbeda definisi antara v2.1m40 dan nolp (LPIPS ikut/tidak),
        # jadi yang dibandingkan hanya pixel + freq.
        s = np.array([r["step"] for r in tr])
        y = np.array([r["loss_pixel"] * 0.1 + r["loss_freq"] * 2.0 for r in tr])
        k = 20
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        axs[0].plot(s[k - 1:], ys, **kw)
        vs = [r["step"] for r in va]
        for ax, (_, key) in zip(axs[1:], panels[1:]):
            yy = [r["val"].get(key, np.nan) for r in va]
            if not np.all(np.isnan(yy)):
                ax.plot(vs, yy, marker="o", ms=3, **kw)
    for ax, (t, _) in zip(axs, panels):
        ax.set_title(t, loc="left")
        ax.set_xlabel("step")
    axs[3].axhline(1.0, color=TEXT2, lw=0.8, ls=":")
    fig.legend(*axs[1].get_legend_handles_labels(), ncol=4, loc="lower left",
               bbox_to_anchor=(0.01, -0.08))
    fig.suptitle("Training v2.1m40: 0,1·L1 + 2·L_freq (rata-rata bergerak 20 log); "
                 "val LPIPS tidak tercatat pada run tanpa LPIPS", x=0.01, ha="left",
                 color=TEXT, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "train_v2.1m40.png")


# ---------------------------------------------------------------- 2.3 FRC
def frc_plot(csv, title, name):
    df = pd.read_csv(csv)
    # cincin terakhir (f = 1) berisi sedikit titik frekuensi dan sangat berisik,
    # jadi tidak digambar; nilainya tetap ada di CSV.
    df = df[df.freq < 0.999]
    conds = [c for c in df.columns if c != "freq" and not c.endswith("_sd")]
    base = next(c for c in conds if canon(c) == "baseline")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    for c in conds:
        e = canon(c)
        kw = dict(color=COLOR[e], ls=DASH.get(e, "-"), label=LABEL[e])
        a.plot(df.freq, df[c], **kw)
        if c != base:
            b.plot(df.freq, df[c] - df[base], **kw)
    b.axhline(0, color=COLOR["baseline"], lw=1)
    for x in (1 / 3, 2 / 3):
        for ax in (a, b):
            ax.axvline(x, color=TEXT2, lw=0.6, ls=":")
    a.set_title(f"FRC rata-rata, {title}", loc="left")
    b.set_title("selisih terhadap baseline", loc="left")
    a.set_ylabel("FRC")
    b.set_ylabel("ΔFRC")
    for ax in (a, b):
        ax.set_xlabel("frekuensi relatif Nyquist")
        ax.set_xlim(0, 1)
    a.legend(loc="lower left")
    fig.text(0.01, -0.04, "Garis titik-titik: batas pita rendah / menengah / tinggi. "
             "Cincin f = 1 tidak digambar.", color=TEXT2, fontsize=8)
    save(fig, name)


# ---------------------------------------------------------------- 2.5 bar Δ%
METRICS = ["PSNR", "SSIM", "LPIPS_VGG", "LPIPS_ALEX", "FRC_LOW", "FRC_MID", "FRC_HIGH",
           "FRC64_AUC", "FRC64_TOP25", "CLIPIQA", "MUSIQ", "MANIQA"]
LOWER = {"LPIPS_VGG", "LPIPS_ALEX", "LPIPS", "DISTS", "NIQE", "PI"}


def delta_plot(csv, title, name):
    df = pd.read_csv(csv)
    conds = [c for c in ["partial", "full", "partial_nolp", "full_nolp"]
             if c in set(df.condition)]
    mets = [m for m in METRICS if m in set(df.metric)]
    n = len(conds)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(7, 0.85 * len(mets) + 1.5), 3.6))
    x = np.arange(len(mets))
    for i, c in enumerate(conds):
        for j, m in enumerate(mets):
            r = df[(df.condition == c) & (df.metric == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            # tanda dibalik untuk metrik lebih-rendah-lebih-baik: bar ke atas = membaik
            v = -r.pct if m in LOWER else r.pct
            sig = r.q_bh < 0.05
            ax.bar(x[j] - 0.4 + w * (i + 0.5), v, w * 0.9,
                   color=COLOR[c], alpha=1.0 if sig else 0.3,
                   hatch="////" if "nolp" in c else None, edgecolor="white", lw=0,
                   label=LABEL[c] if j == 0 else None)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n", 1) if len(m) > 7 else m for m in mets])
    ax.set_ylabel("Δ% terhadap baseline (↑ = membaik)")
    ax.set_title(f"{title}: Δ% per metrik; bar pucat = tidak berbeda nyata (q BH ≥ 0,05)",
                 loc="left")
    ax.legend(ncol=n, loc="upper left", bbox_to_anchor=(0, -0.18))
    ax.grid(axis="x", visible=False)
    save(fig, name)


def gain_plot():
    g = pd.read_csv(ROOT / "out/stat_RealSR-V3_gain.csv")
    s = pd.read_csv(ROOT / "out/stat_RealSR-V3.csv")
    s1 = s[s.condition == "partial"].assign(condition="g1")
    d = pd.concat([g, s1])
    d["gain"] = d.condition.str[1:].astype(float)
    mets = [m for m in ["PSNR", "SSIM", "LPIPS_VGG", "FRC_HIGH", "FRC64_TOP25",
                        "CLIPIQA", "MUSIQ"] if m in set(d.metric)]
    fig, axs = plt.subplots(1, len(mets), figsize=(2.0 * len(mets), 2.8), sharex=True)
    for ax, m in zip(axs, mets):
        r = d[d.metric == m].sort_values("gain")
        v = -r.pct if m in LOWER else r.pct
        gx = np.r_[0.0, r.gain.values]
        gy = np.r_[0.0, v.values]
        o = np.argsort(gx)
        ax.plot(gx[o], gy[o], color=COLOR["partial"], marker="o", ms=4)
        ns = r.q_bh.values >= 0.05
        ax.plot(r.gain.values[ns], v.values[ns], "o", ms=7, mfc="white",
                mec=COLOR["partial"], mew=1.5)
        ax.axhline(0, color=COLOR["baseline"], lw=0.8)
        ax.axvline(1, color=TEXT2, lw=0.6, ls=":")
        ax.set_title(m, loc="left")
        ax.set_xlabel("gain")
    axs[0].set_ylabel("Δ% (↑ = membaik)")
    fig.suptitle("RealSR-V3, partial v2.1m40: gain 0 = baseline, gain 1 = terlatih; "
                 "titik kosong = tidak berbeda nyata", x=0.01, ha="left", fontsize=9,
                 color=TEXT)
    fig.tight_layout()
    save(fig, "gain_RealSR-V3.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("[2.2] kalibrasi")
    runs_table()
    train_curves()
    print("[2.3] FRC")
    for csv in sorted((ROOT / "out").glob("frc_curve_*.csv")):
        ts = csv.stem.replace("frc_curve_", "")
        frc_plot(csv, ts, f"frc_{ts}.png")
    rt = ROOT / "out/roundtrip_DIV2K/roundtrip_curve.csv"
    if rt.exists():
        frc_plot(rt, "round-trip VAE DIV2K", "frc_roundtrip_DIV2K.png")
    print("[2.5] Δ% dan gain")
    for ts in ["ImageNet-Test", "RealSR-V3", "RealSet80", "roundtrip_DIV2K"]:
        p = ROOT / f"out/stat_{ts}.csv"
        if p.exists():
            delta_plot(p, ts, f"delta_{ts}.png")
    if (ROOT / "out/stat_RealSR-V3_gain.csv").exists():
        gain_plot()


if __name__ == "__main__":
    main()
