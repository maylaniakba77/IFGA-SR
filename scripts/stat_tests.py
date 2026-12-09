#!/usr/bin/env python
"""
stat_tests.py — uji statistik berpasangan: tiap kondisi FGA terhadap baseline.

MENGAPA PERLU
    Selisih rata-rata pada ~20-40 gambar bisa sepenuhnya noise. Naskah tesis
    (bagian 2.7) mensyaratkan uji berpasangan, koreksi perbandingan ganda, dan
    interval kepercayaan 95%. Skrip ini menghitung ketiganya dari metrik PER
    GAMBAR yang ditulis `cal_metrics_ref.py --bs 1 --per_image_csv`.

    (`modal run modal_train.py::metrics` sudah menulis CSV itu sebagai
    /vol/out/metrics_<nama>.csv.)

YANG DIHITUNG, per (kondisi, metrik)
    - selisih rata-rata (kondisi - baseline), persen, dan CI 95%:
      CI-t (asumsi normal pada selisih) dan CI-bootstrap persentil (tanpa asumsi)
    - uji-t berpasangan dan uji Wilcoxon signed-rank (dua sisi)
    - Cohen's dz (selisih rata-rata / simpangan baku selisih) dan win rate
    - p terkoreksi Bonferroni dan q Benjamini-Hochberg atas seluruh uji
      dalam satu keluarga (lihat --family)
    - vonis: lebih baik / lebih buruk / tidak berbeda nyata, dengan memakai arah
      metrik (LPIPS lebih rendah = lebih baik)

UNIT ANALISIS = SCENE (default)
    Dua undian degradasi dari satu scene tidak independen. Memperlakukannya
    sebagai dua sampel menggelembungkan n dan membuat p terlalu kecil. Default
    skrip ini merata-ratakan gambar per scene (nama tanpa akhiran `_d<angka>`)
    sebelum menguji. Data dengan 1 gambar per scene tidak berubah. Pakai
    `--unit image` hanya bila kamu tahu gambar-gambarnya independen.

CARA PAKAI
    python scripts/stat_tests.py \\
        --base out/metrics_baseline_mix40k.csv \\
        --cond out/metrics_partial_v2.1m40_s1.csv out/metrics_full_v2.1m40_s1.csv \\
        --out out/stat_mix40k

    Tidak butuh GPU. Butuh numpy dan scipy.

CATATAN
    - Daftar gambar HARUS identik antara baseline dan tiap kondisi. Skrip
      berhenti bila tidak, karena menguji pada gambar berbeda tidak berpasangan.
    - n kecil: dengan n < 6 uji Wilcoxon dua sisi tak mungkin mencapai p < 0,05
      sama sekali. Skrip memberi peringatan.
    - Banyak metrik saling berkorelasi (PSNR/SSIM, FRC-AUC dan band-nya), jadi
      koreksi ganda di sini konservatif. Tetapkan sebelum melihat hasil metrik
      mana yang utama (disarankan: FRC pita tinggi dan LPIPS-VGG).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HIGHER_BETTER = {"PSNR", "SSIM", "CLIPIQA", "MUSIQ", "MANIQA",
                 "FRC_AUC", "FRC_LOW", "FRC_MID", "FRC_HIGH",
                 "FRC64_AUC", "FRC64_TOP25"}
LOWER_BETTER = {"LPIPS_VGG", "LPIPS_ALEX", "NIQE", "DISTS", "PI"}
ORDER = ["PSNR", "SSIM", "LPIPS_VGG", "LPIPS_ALEX", "DISTS", "FRC_AUC",
         "FRC_LOW", "FRC_MID", "FRC_HIGH", "FRC64_AUC", "FRC64_TOP25", "CLIPIQA", "MUSIQ", "MANIQA",
         "NIQE", "PI"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="CSV per-gambar baseline")
    p.add_argument("--cond", required=True, nargs="+", help="CSV per-gambar kondisi FGA")
    p.add_argument("--labels", nargs="*", default=None,
                   help="nama tampilan tiap --cond (default: dari nama berkas)")
    p.add_argument("--metrics", default="", help="subset dipisah koma (default: semua)")
    p.add_argument("--unit", choices=["scene", "image"], default="scene")
    p.add_argument("--primary", choices=["wilcoxon", "ttest"], default="wilcoxon",
                   help="uji yang p-nya dikoreksi dan menentukan vonis")
    p.add_argument("--family", choices=["all", "per_condition"], default="all",
                   help="all: koreksi atas seluruh (kondisi x metrik); "
                        "per_condition: terpisah untuk tiap kondisi")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--boot", type=int, default=10000, help="resample bootstrap")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="", help="prefiks keluaran (.md dan .csv)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def scene_of(name: str) -> str:
    return re.sub(r"_d\d+$", "", name)


def load(path: str, unit: str) -> dict[str, dict[str, float]]:
    """name -> {metrik: nilai}. Pada unit=scene, merata-ratakan per scene."""
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    if not rows:
        sys.exit(f"{path} kosong")
    metrics = [k for k in rows[0] if k != "name"]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        key = scene_of(r["name"]) if unit == "scene" else r["name"]
        groups.setdefault(key, []).append(r)
    return {k: {m: float(np.mean([float(r[m]) for r in v])) for m in metrics}
            for k, v in groups.items()}


def label_of(path: str) -> str:
    s = Path(path).stem
    return s[len("metrics_"):] if s.startswith("metrics_") else s


# --------------------------------------------------------------------------- #
# Statistik
# --------------------------------------------------------------------------- #
def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg: q-value monoton, pada urutan asli."""
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(ranked, 1.0)
    return q


def paired(base: np.ndarray, cond: np.ndarray, boot: int, rng) -> dict:
    d = cond - base
    n = len(d)
    mean_d = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")

    if n > 1 and sd > 0:
        t_p = float(stats.ttest_rel(cond, base).pvalue)
    else:
        t_p = 1.0 if mean_d == 0 else float("nan")
    if np.all(d == 0):
        w_p = 1.0                                  # tak ada selisih sama sekali
    else:
        w_p = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)

    idx = rng.integers(0, n, size=(boot, n))
    bm = d[idx].mean(axis=1)
    return {
        "n": n,
        "base": float(base.mean()), "cond": float(cond.mean()),
        "diff": mean_d,
        "pct": 100 * mean_d / float(base.mean()) if base.mean() else float("nan"),
        "ci_t": (mean_d - tcrit * se, mean_d + tcrit * se),
        "ci_boot": (float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))),
        "p_t": t_p, "p_w": w_p,
        "dz": mean_d / sd if n > 1 and sd > 0 else float("nan"),
        "d": d,
    }


# --------------------------------------------------------------------------- #
# Laporan
# --------------------------------------------------------------------------- #
def fnum(x: float, nd: int = 4) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fp(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    return "<0,0001" if x < 1e-4 else f"{x:.4f}".replace(".", ",")


def main():
    # Konsol Windows memakai cp1252, yang tidak punya karakter seperti "−" di
    # laporan. Ganti karakter yang tak terwakili alih-alih crash.
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    a = get_args()
    rng = np.random.default_rng(a.seed)
    base = load(a.base, a.unit)
    labels = a.labels or [label_of(c) for c in a.cond]
    if len(labels) != len(a.cond):
        sys.exit("--labels harus sama banyak dengan --cond")

    only = [m for m in a.metrics.split(",") if m] if a.metrics else None
    results = []                                   # satu entri per (kondisi, metrik)
    for lab, path in zip(labels, a.cond):
        cond = load(path, a.unit)
        if set(cond) != set(base):
            only_b = sorted(set(base) - set(cond))[:5]
            only_c = sorted(set(cond) - set(base))[:5]
            sys.exit(f"[{lab}] daftar gambar berbeda dari baseline "
                     f"(hanya di baseline: {only_b}..., hanya di kondisi: {only_c}...). "
                     "Uji berpasangan butuh set yang identik.")
        names = sorted(base)
        sample = next(iter(base.values()))
        metrics = [m for m in ORDER if m in sample] + \
                  [m for m in sample if m not in ORDER]
        if only:
            metrics = [m for m in metrics if m in only]
        for m in metrics:
            if m not in HIGHER_BETTER | LOWER_BETTER:
                print(f"[peringatan] arah metrik {m} tidak dikenal — dilewati",
                      file=sys.stderr)
                continue
            r = paired(np.array([base[n][m] for n in names]),
                       np.array([cond[n][m] for n in names]), a.boot, rng)
            sign = 1 if m in HIGHER_BETTER else -1
            r["win"] = float(np.mean(sign * r["d"] > 0))
            r.update(cond_label=lab, metric=m, sign=sign)
            results.append(r)

    n_img = results[0]["n"]
    if n_img < 6:
        print(f"[peringatan] n={n_img}: Wilcoxon dua sisi tak bisa mencapai "
              "p < 0,05 pada n < 6.", file=sys.stderr)

    # koreksi ganda atas p utama
    key = "p_w" if a.primary == "wilcoxon" else "p_t"
    groups = ([results] if a.family == "all"
              else [[r for r in results if r["cond_label"] == l] for l in labels])
    for g in groups:
        p = np.array([r[key] for r in g], dtype=float)
        p = np.where(np.isfinite(p), p, 1.0)
        q = bh_adjust(p)
        for r, pi, qi in zip(g, p, q):
            r["p_bonf"] = min(1.0, float(pi) * len(g))
            r["q_bh"] = float(qi)
    for r in results:
        if r["q_bh"] < a.alpha:
            better = r["sign"] * r["diff"] > 0
            r["verdict"] = "lebih baik" if better else "lebih buruk"
        else:
            r["verdict"] = "tidak berbeda nyata"

    # ------------------------------------------------------------------ markdown
    unit = "scene" if a.unit == "scene" else "gambar"
    L = ["# Uji statistik berpasangan — kondisi vs baseline", "",
         f"- Baseline: `{a.base}`",
         f"- Unit analisis: **{unit}** (n = {n_img})",
         f"- Uji utama: **{a.primary}** | koreksi: Bonferroni dan Benjamini-Hochberg "
         f"(keluarga: {a.family}, jumlah uji m = {len(groups[0])}) | alpha = {a.alpha}",
         f"- CI-t: distribusi-t pada selisih. CI-boot: persentil, {a.boot} resample, "
         f"seed {a.seed}",
         "- Selisih = kondisi − baseline. Vonis memakai q-BH dan arah metrik "
         "(LPIPS/NIQE/DISTS/PI lebih rendah = lebih baik).", ""]
    for lab in labels:
        L += [f"## {lab}", "",
              "| Metrik | Baseline | Kondisi | Δ | Δ% | CI-t 95% | CI-boot 95% "
              "| p t | p Wilcoxon | p Bonf. | q BH | dz | win | Vonis |",
              "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for r in (x for x in results if x["cond_label"] == lab):
            L.append(
                f"| {r['metric']} | {fnum(r['base'])} | {fnum(r['cond'])} "
                f"| {r['diff']:+.4f} | {r['pct']:+.1f}% "
                f"| [{r['ci_t'][0]:+.4f}, {r['ci_t'][1]:+.4f}] "
                f"| [{r['ci_boot'][0]:+.4f}, {r['ci_boot'][1]:+.4f}] "
                f"| {fp(r['p_t'])} | {fp(r['p_w'])} | {fp(r['p_bonf'])} "
                f"| {fp(r['q_bh'])} | {fnum(r['dz'], 2)} | {100 * r['win']:.0f}% "
                f"| **{r['verdict']}** |")
        L.append("")
    L += ["Win = persentase unit yang membaik pada kondisi ini. dz = ukuran efek "
          "berpasangan (|dz| ≈ 0,2 kecil, 0,5 sedang, 0,8 besar).", ""]
    md = "\n".join(L)
    print(md)

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        Path(str(out) + ".md").write_text(md, encoding="utf-8")
        with open(str(out) + ".csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["condition", "metric", "n", "base", "cond", "diff", "pct",
                        "ci_t_lo", "ci_t_hi", "ci_boot_lo", "ci_boot_hi", "p_ttest",
                        "p_wilcoxon", "p_bonferroni", "q_bh", "dz", "win", "verdict"])
            for r in results:
                w.writerow([r["cond_label"], r["metric"], r["n"], r["base"], r["cond"],
                            r["diff"], r["pct"], *r["ci_t"], *r["ci_boot"], r["p_t"],
                            r["p_w"], r["p_bonf"], r["q_bh"], r["dz"], r["win"],
                            r["verdict"]])
        print(f"\n[stat] -> {out}.md dan {out}.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
