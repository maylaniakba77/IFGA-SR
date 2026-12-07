#!/usr/bin/env python
"""
prepare_realsr.py — susun set uji RealSR (ICCV 2019) x4 menjadi lq/ dan gt/.

MENGAPA PERLU
    Arsip RealSR tidak bisa dipakai langsung oleh inference_invsr.py dan
    cal_metrics_ref.py karena dua hal:

    1. LR seukuran HR. Berkas `*_LR4.png` sudah disejajarkan dan di-resize ke
       resolusi HR (mis. 800x800 untuk HR 800x800). Memberikannya apa adanya ke
       SR x4 menghasilkan keluaran 4x lebih besar dari GT. Skrip ini
       mengecilkannya kembali sebesar faktor skala (bicubic; PIL menerapkan
       antialias saat mengecilkan, mendekati imresize MATLAB yang lazim dipakai
       di literatur SR).
    2. Nama berbeda. `Canon_001_LR4.png` vs `Canon_001_HR.png`, sedangkan
       cal_metrics_ref.py memasangkan SR dan GT berdasarkan nama berkas yang
       IDENTIK. Keduanya disimpan sebagai `Canon_001.png`.

    HR yang sisinya tidak habis dibagi skala dipotong ke kelipatan terdekat
    (pada arsip ini tidak ada; tetap dicek).

CARA PAKAI
    python scripts/prepare_realsr.py \\
        --tar "~/Downloads/RealSR (ICCV2019).tar" --out testsets/RealSR

    Membaca langsung dari .tar tanpa mengekstrak seluruh arsip (2,4 GB).
    Butuh Pillow.
"""

from __future__ import annotations

import argparse
import io
import re
import tarfile
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, help="arsip 'RealSR (ICCV2019).tar'")
    ap.add_argument("--out", required=True, help="tujuan; berisi lq/ dan gt/")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--split", default="Test", choices=["Test", "Train"])
    args = ap.parse_args()

    s = args.scale
    pat = re.compile(rf"/(Canon|Nikon)/{args.split}/{s}/((?:Canon|Nikon)_\d+)_(HR|LR{s})\.png$")
    out = Path(args.out).expanduser()
    (out / "lq").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    pairs: dict[str, dict[str, Image.Image]] = {}
    with tarfile.open(Path(args.tar).expanduser()) as tf:
        for m in tf:
            hit = pat.search(m.name)
            if not hit or not m.isfile():
                continue
            stem, kind = hit.group(2), hit.group(3)
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            pairs.setdefault(stem, {})["hr" if kind == "HR" else "lr"] = im

    incomplete = sorted(k for k, v in pairs.items() if len(v) != 2)
    if incomplete:
        raise SystemExit(f"pasangan tidak lengkap: {incomplete}")
    if not pairs:
        raise SystemExit(f"tidak ada berkas {args.split}/{s} di arsip")

    cropped = 0
    for stem in sorted(pairs):
        hr, lr = pairs[stem]["hr"], pairs[stem]["lr"]
        if hr.size != lr.size:
            raise SystemExit(f"{stem}: LR {lr.size} tidak seukuran HR {hr.size} — "
                             "konvensi arsip berbeda dari yang diasumsikan skrip ini")
        w, h = hr.size
        w4, h4 = w - w % s, h - h % s
        if (w4, h4) != (w, h):
            hr, lr = hr.crop((0, 0, w4, h4)), lr.crop((0, 0, w4, h4))
            cropped += 1
        lq = lr.resize((w4 // s, h4 // s), Image.BICUBIC)
        hr.save(out / "gt" / f"{stem}.png")
        lq.save(out / "lq" / f"{stem}.png")

    n_c = sum(k.startswith("Canon") for k in pairs)
    print(f"[realsr] {len(pairs)} pasangan x{s} ({n_c} Canon, {len(pairs) - n_c} Nikon) "
          f"-> {out} | dipotong ke kelipatan {s}: {cropped}")


if __name__ == "__main__":
    main()
