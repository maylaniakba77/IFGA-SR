#!/usr/bin/env bash
# download_results.sh — ambil hasil infer, metrik, dan checkpoint dari Volume Modal.
#
# Pakai (dari root repo):
#     bash scripts/download_results.sh
#     TAG=v2.1m40 DATA=mix40k STEPS=1 bash scripts/download_results.sh
#
# Hasil mendarat di:
#     ./out/<nama>/              citra SR (PNG)
#     ./out/metrics_<nama>.log   metrik rata-rata
#     ./out/metrics_<nama>.csv   metrik per gambar (masukan scripts/stat_tests.py)
#     ./experiments/fga_<mode>_<TAG>/   checkpoint, config.json, history.json
#     ./eval/gt/                 ground truth set evaluasi
#
# Mengapa tujuannya `./out/`, bukan `./out/<nama>`: `modal volume get` meletakkan
# direktori remote DI DALAM tujuan (/out -> ./out menghasilkan ./out/out, terlihat
# di folder ini). Dengan tujuan ./out/, /out/<nama> mendarat di ./out/<nama>.
#
# Tanpa loop: setiap unduhan adalah satu baris eksplisit, mudah dibaca dan
# dikomentari. Nama run mengikuti `infer` (<mode>_<tag>_s<steps>) dan baseline
# memakai --out-name baseline_<DATA>; ubah variabel di bawah bila kamu memakai
# nama lain.

set -u

VOLUME="${VOLUME:-ifga-sr}"
TAG="${TAG:-v2.1m40}"
DATA="${DATA:-mix40k}"
STEPS="${STEPS:-1}"

BASE="baseline_${DATA}"
FULL="full_${TAG}_s${STEPS}"
PART="partial_${TAG}_s${STEPS}"

FAIL=0

# Pra-periksa: profil Modal yang aktif harus memiliki Volume-nya. Tanpa ini,
# setiap unduhan gagal dengan "Volume not found" satu per satu.
if ! modal volume ls "$VOLUME" / >/dev/null 2>&1; then
  echo "Volume '$VOLUME' tidak ditemukan di profil Modal yang aktif." >&2
  echo "Profil yang ada:" >&2
  modal profile list >&2
  echo "Aktifkan profil yang benar: modal profile activate <nama>" >&2
  exit 1
fi

# get <remote> <tujuan> <yang-harus-ada-setelahnya>
get() {
  if modal volume get "$VOLUME" "$1" "$2" --force; then
    if [ -e "$3" ]; then
      echo "OK    $3"
    else
      echo "PERINGATAN: $3 tidak ada setelah unduh (struktur tujuan berubah?)" >&2
      FAIL=$((FAIL + 1))
    fi
  else
    echo "GAGAL $1 (belum dibuat? cek nama dengan: modal volume ls $VOLUME /out)" >&2
    FAIL=$((FAIL + 1))
  fi
}

mkdir -p out experiments eval

# --- citra hasil infer ------------------------------------------------------
get "/out/$BASE" ./out/ "out/$BASE"
get "/out/$FULL" ./out/ "out/$FULL"
get "/out/$PART" ./out/ "out/$PART"

# --- metrik (log rata-rata dan CSV per gambar) ------------------------------
get "/out/metrics_$BASE.log" ./out/ "out/metrics_$BASE.log"
get "/out/metrics_$BASE.csv" ./out/ "out/metrics_$BASE.csv"
get "/out/metrics_$FULL.log" ./out/ "out/metrics_$FULL.log"
get "/out/metrics_$FULL.csv" ./out/ "out/metrics_$FULL.csv"
get "/out/metrics_$PART.log" ./out/ "out/metrics_$PART.log"
get "/out/metrics_$PART.csv" ./out/ "out/metrics_$PART.csv"

# --- checkpoint dan riwayat training ----------------------------------------
get "/experiments/fga_full_$TAG"    ./experiments/ "experiments/fga_full_$TAG"
get "/experiments/fga_partial_$TAG" ./experiments/ "experiments/fga_partial_$TAG"

# --- ground truth set evaluasi (untuk cal_frc.py dan cal_metrics_ref.py lokal)
get "/eval/gt" ./eval/ "eval/gt"

echo
if [ "$FAIL" -eq 0 ]; then
  echo "Selesai: semua berkas terunduh."
else
  echo "Selesai dengan $FAIL masalah (lihat PERINGATAN/GAGAL di atas)." >&2
  exit 1
fi
