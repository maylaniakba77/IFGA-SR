#!/usr/bin/env python
"""
prepare_realsr.py — susun set uji RealSR (ICCV 2019) xS menjadi lq/ dan gt/.

VERSI ARSIP (README csjcai/RealSR)
    V1  234 scene (30 uji),  LR seukuran HR   -> 15 Canon + 15 Nikon pada x4
    V2  559 scene (100 uji), LR seukuran HR
    V3  559 scene (100 uji), LR berukuran HR/S  <- yang dipakai paper SR terkini

    Skrip ini menangani kedua konvensi ukuran secara otomatis, per pasangan:
      * LR seukuran HR (V1/V2): LR dikecilkan sebesar faktor skala (bicubic;
        PIL menerapkan antialias saat mengecilkan, mendekati imresize MATLAB).
      * LR = HR/S (V3): LR dipakai apa adanya. HR dipotong ke (wLR*S, hLR*S)
        bila sedikit lebih besar (sisa pembulatan); bila lebih kecil, gagal.

    Nama disamakan: `Canon_001_LR4.png` dan `Canon_001_HR.png` -> `Canon_001.png`,
    karena cal_metrics_ref.py memasangkan SR dan GT berdasarkan nama IDENTIK.

SUMBER
    --src menerima arsip .tar, arsip .zip, atau folder hasil ekstrak. Arsip
    dibaca langsung tanpa diekstrak seluruhnya.

CARA PAKAI
    python scripts/prepare_realsr.py --src "~/Downloads/RealSR(V3).zip" \\
        --out testsets/RealSR-V3
    python scripts/prepare_realsr.py --src "~/Downloads/RealSR (ICCV2019).tar" \\
        --out testsets/RealSR

    Butuh Pillow. --tar tetap diterima sebagai nama lama untuk --src.
"""

from __future__ import annotations

import argparse
import io
import re
import tarfile
import zipfile
from pathlib import Path

from PIL import Image


def _iter_files(src: Path):
    """Hasilkan (nama_relatif, fungsi_baca_bytes) untuk setiap berkas di src."""
    if src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file():
                yield "/" + p.relative_to(src).as_posix(), p.read_bytes
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    yield "/" + info.filename, (lambda i=info: zf.read(i))
    elif tarfile.is_tarfile(src):
        with tarfile.open(src) as tf:
            for m in tf:
                if m.isfile():
                    yield "/" + m.name, (lambda m=m: tf.extractfile(m).read())
    else:
        raise SystemExit(f"{src}: bukan folder, .zip, atau .tar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", "--tar", dest="src", required=True,
                    help="arsip RealSR (.tar/.zip) atau folder hasil ekstrak")
    ap.add_argument("--out", required=True, help="tujuan; berisi lq/ dan gt/")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--split", default="Test", choices=["Test", "Train"])
    args = ap.parse_args()

    s = args.scale
    # Kamera di folder (Canon/Nikon), lalu Test/<s>/, lalu <Kamera>_<nomor>_<HR|LR<s>>.
    # Pemisah folder apa pun di antaranya diizinkan agar tahan terhadap nama
    # folder akar yang berbeda antarversi.
    pat = re.compile(rf"/(Canon|Nikon)/(?:.*/)?{args.split}/{s}/"
                     rf"((?:Canon|Nikon)_\d+)_(HR|LR{s})\.png$", re.IGNORECASE)
    src = Path(args.src).expanduser()
    out = Path(args.out).expanduser()
    (out / "lq").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)

    pairs: dict[str, dict[str, Image.Image]] = {}
    for name, read in _iter_files(src):
        hit = pat.search(name)
        if not hit:
            continue
        stem, kind = hit.group(2), hit.group(3).upper()
        im = Image.open(io.BytesIO(read())).convert("RGB")
        pairs.setdefault(stem, {})["hr" if kind == "HR" else "lr"] = im

    if not pairs:
        raise SystemExit(f"tidak ada berkas {args.split}/{s} di {src}")
    incomplete = sorted(k for k, v in pairs.items() if len(v) != 2)
    if incomplete:
        raise SystemExit(f"pasangan tidak lengkap: {incomplete}")

    n_same = n_small = n_crop = 0
    for stem in sorted(pairs):
        hr, lr = pairs[stem]["hr"], pairs[stem]["lr"]
        (wh, hh), (wl, hl) = hr.size, lr.size

        if (wl, hl) == (wh, hh):                       # V1/V2: LR seukuran HR
            w4, h4 = wh - wh % s, hh - hh % s
            if (w4, h4) != (wh, hh):
                hr, lr = hr.crop((0, 0, w4, h4)), lr.crop((0, 0, w4, h4))
                n_crop += 1
            lq = lr.resize((w4 // s, h4 // s), Image.BICUBIC)
            n_same += 1
        elif wh >= wl * s and hh >= hl * s and wh - wl * s < s and hh - hl * s < s:
            lq = lr                                    # V3: LR = HR/S
            if (wh, hh) != (wl * s, hl * s):
                hr = hr.crop((0, 0, wl * s, hl * s))
                n_crop += 1
            n_small += 1
        else:
            raise SystemExit(f"{stem}: HR {hr.size} dan LR {lr.size} tidak cocok dengan "
                             f"skala x{s} — bukan seukuran, bukan pula HR/{s}")

        hr.save(out / "gt" / f"{stem}.png")
        lq.save(out / "lq" / f"{stem}.png")

    n_c = sum(k.lower().startswith("canon") for k in pairs)
    print(f"[realsr] {len(pairs)} pasangan x{s} ({n_c} Canon, {len(pairs) - n_c} Nikon) -> {out}")
    print(f"         LR seukuran HR (dikecilkan): {n_same} | LR sudah HR/{s}: {n_small} | "
          f"HR dipotong: {n_crop}")


if __name__ == "__main__":
    main()
