# Menjalankan Pelatihan FGA di Modal

Runbook ini adalah padanan [`notebooks/FGA_Training_Colab.ipynb`](notebooks/FGA_Training_Colab.ipynb)
untuk [Modal](https://modal.com). Penomoran fasenya mengikuti
[`TRAINING_RUNBOOK.md`](TRAINING_RUNBOOK.md), sehingga kegagalan di sini bisa
dipetakan ke fase bernama di dokumen itu.

Seluruh perintah dijalankan dari **root repositori** di mesin lokalmu. Yang
berjalan di GPU adalah [`modal_train.py`](modal_train.py).

---

## Contents

- [1. Mengapa Modal untuk proyek ini](#1-mengapa-modal-untuk-proyek-ini)
- [2. Biaya](#2-biaya)
- [3. Persiapan sekali jalan](#3-persiapan-sekali-jalan)
- [4. Peta fase](#4-peta-fase)
- [5. Fase 1: Citra HR sumber](#5-fase-1-citra-hr-sumber)
- [6. Fase 2: Pasangan LR/GT](#6-fase-2-pasangan-lrgt)
- [7. Fase 3-4: Cache latent + GATE 1b](#7-fase-3-4-cache-latent--gate-1b)
- [8. Fase 5: GATE 2, smoke test](#8-fase-5-gate-2-smoke-test)
- [9. Fase 6-7: Latih `partial` dan `full`](#9-fase-6-7-latih-partial-dan-full)
- [10. Fase 8-9: Inferensi, GATE 3, metrik](#10-fase-8-9-inferensi-gate-3-metrik)
- [10a. Set evaluasi: cacat split dan cara menghindarinya](#10a-set-evaluasi-cacat-split-dan-cara-menghindarinya)
- [10b. Menghindari hasil yang tertimpa](#10b-menghindari-hasil-yang-tertimpa)
- [10c. Evaluasi set uji eksternal](#10c-evaluasi-set-uji-eksternal)
- [10d. Uji statistik](#10d-uji-statistik)
- [10e. Ablasi tanpa LPIPS](#10e-ablasi-tanpa-lpips)
- [10f. Overhead dan round-trip VAE](#10f-overhead-dan-round-trip-vae)
- [10g. Kurva FRC dan grafik Bab III](#10g-kurva-frc-dan-grafik-bab-iii)
- [10h. Sampling 3 dan 5 langkah (PLAN O.1)](#10h-sampling-3-dan-5-langkah-plan-o1)
- [10i. Seed training kedua (PLAN O.2)](#10i-seed-training-kedua-plan-o2)
- [11. Mengambil hasil](#11-mengambil-hasil)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Checklist](#13-checklist)

---

## 1. Mengapa Modal untuk proyek ini

Tiga alasan yang spesifik ke kode di repo ini, bukan preferensi umum.

**`train_fga.py` tidak punya resume.** Loop-nya `for step in range(args.iters)`
dan `save_fga` hanya menulis bobot `.fga.`, tanpa state optimizer, `GradScaler`,
atau LR scheduler. Disconnect di jam ke-9 menghanguskan seluruh run. Colab free
memutus sesi jauh sebelum cap 12 jam; `@app.function(timeout=24*3600)` tidak.

**Kamu dapat bf16.** `train_fga.py` menjaga bobot di float32 dan menyerahkan
presisi campuran ke `autocast`, karena FGA berisi softmax attention dan LayerNorm
yang tidak stabil di fp16. Colab free memberi T4 (Turing) yang **tidak punya bf16
native**, sehingga notebook jatuh ke fp16, dan risiko itu nyata, tidak sekadar teoretis. Di sini
GPU dipilih eksplisit: `GPU_TRAIN = "L4"` (Ada) punya bf16.

**Volume, bukan Drive.** Cache latent dan checkpoint hidup di Modal Volume. Tidak
ada `drive.mount()`, tidak ada kuota Drive, dan tidak ada variabel Python yang
hilang setelah restart runtime (penyebab error `--data_dir: expected one argument`
yang punya sel khusus di notebook).

Yang **hilang** dibanding notebook: gate visual. Di Modal tidak ada
`plt.imshow()`, jadi `gate_roundtrip` menulis PNG ke Volume untuk kamu ambil.
Jangan dilewati, karena GATE 1b-lah yang menangkap kesalahan konvensi scaling latent.

---

## 2. Biaya

Trainingnya ringan: hanya `AutoencoderKL` yang dimuat, satu micro-step =
`vae.decode()` + loss. Dengan `--iters 10000 --accum 4` (40.000 micro-step) pada
crop 256², perkiraannya ~3-5 jam di T4 dan ~2 jam di L4.

| Fase | GPU | Perkiraan durasi | Perkiraan biaya |
|---|---|---|---|
| `make_pairs` (100 citra x 4 draws) | T4 | ~10 menit | < $0.15 |
| `cache` (400 pasang, 1 step) | L4 | ~15 menit | < $0.25 |
| `train` (satu varian) | L4 | ~2 jam | ~$1.60 |
| `infer` + `metrics` (3 kondisi) | L4 | ~15 menit | < $0.25 |
| **Total, partial + full** | | **~5 jam** | **~$4** |

Tier GPU bisa diganti lewat `IFGA_GPU` (lihat §9), tetapi baca dulu alasan
mengapa itu jarang menolong untuk beban kerja ini: A100 dengan `--batch 1`
berjalan hampir sama cepatnya dengan L4 pada harga 2,5 kali.

Kredit free tier Modal (kira-kira $30/bulan pada saat dokumen ini ditulis) muat
untuk seluruh eksperimen berkali-kali, termasuk probe `w_freq` di §9.
**Verifikasi tarif dan besaran kredit di [modal.com/pricing](https://modal.com/pricing)
sebelum mengandalkan angka di atas**, karena keduanya bisa berubah, dan penyimpanan
Volume ditagih terpisah dari kredit compute.

---

## 3. Persiapan sekali jalan

```bash
uv tool install modal
modal setup
```

**Jangan pakai `pip install modal`** jika Python-mu dari Homebrew: ia ditandai
*externally managed* (PEP 668), jadi pip menolak dengan
`error: externally-managed-environment`. Karena pesan itu tenggelam di
belasan baris saran, instalasinya tampak berhasil padahal tidak ada apa pun yang
terpasang, sehingga `modal` berakhir sebagai `command not found`.
`--break-system-packages` memang bisa menembusnya, tetapi itu menulis ke Python
milik Homebrew dan bisa rusak saat `brew upgrade`.

Modal 1.5.5 menerima Python `>=3.10,<3.15`.

`modal setup` membuka browser untuk autentikasi dan menulis token ke
`~/.modal.toml`. Tidak ada yang perlu disiapkan di sisi Volume, karena Volume dibuat
otomatis oleh `modal.Volume.from_name(..., create_if_missing=True)`.

Verifikasi:

```bash
modal volume list
```

### Profil Modal dan device lain

Token disimpan per **profil**, dan setiap profil terikat ke satu workspace.
Volume `ifga-sr` hanya terlihat dari workspace pemiliknya. Kalau
`modal volume ls ifga-sr /` menjawab *not found*, kemungkinan besar profil yang
aktif salah:

```bash
modal profile list
modal token new --profile ifga      # login dengan akun pemilik volume
modal profile activate ifga
```

Di device lain cukup `git clone`, `uv tool install modal`, lalu login ke akun yang
sama. Dataset, cache, checkpoint, dan hasil tidak perlu disalin karena semuanya
hidup di Volume.

### Kode lokal dipakai apa adanya

`modal_train.py` memount direktori kerjamu dengan `add_local_dir(".", "/repo")`
dan `copy=False`, jadi:

- **Tidak perlu commit/push** sebelum menjalankan. Yang dijalankan adalah kode di
  disk mesinmu, termasuk perubahan yang belum di-commit.
- Mengedit `losses.py` **tidak** memicu rebuild image.

Karena `add_local_dir` harus jadi lapisan **terakhir**, setiap varian image
diturunkan dari `_base` lewat helper `_with_repo()`. Menambahkan `pip_install`
atau `run_commands` setelah berkas lokal ditempelkan akan ditolak Modal dengan
`An image tried to run a build step after using image.add_local_*`.

### `pip install -e .` sengaja dilewati

`setup.py` di repo ini adalah milik diffusers, dan satu-satunya gunanya di
notebook adalah membuat `basicsr` ditemukan. Itu sudah dikerjakan oleh
`PYTHONPATH=/repo:/repo/src` di definisi image. Urutan itu penting: `src/` harus
mendahului agar diffusers yang di-vendor (yang menyediakan
`StableDiffusionInvEnhancePipeline` dan `NoisePredictor`) tidak ter-shadow paket
PyPI.

### `albumentations` WAJIB dipasang

Notebook Colab menyebut `albumentations` sebagai "demo/eval only" dan
melewatinya. **Itu keliru**, karena notebook hanya lolos karena Colab sudah memuatnya
lebih dulu. Kenyataannya:

```
sampler_invsr.py -> datapipe.datasets -> basicsr.data.realesrgan_dataset
                                          `-- import albumentations  (level modul)
```

Jadi ia dibutuhkan bahkan untuk caching dan inferensi, bukan hanya `make_pairs`.
Sudah masuk daftar `pip_install` di `modal_train.py`; jangan hapus.

---

## 4. Peta fase

| Fase | Perintah | GPU |
|---|---|---|
| 1 | `modal run modal_train.py::prepare` | — |
| 2 | `modal run modal_train.py::make_pairs` | T4 |
| 3-4 | `modal run modal_train.py::cache` | L4 |
| GATE 1b | `modal run modal_train.py::gate_roundtrip` | L4 |
| GATE 2 | `modal run modal_train.py::gate2` | L4 |
| 5 | `modal run modal_train.py::train --iters 50 --accum 2 --log-every 5 --val-every 25` | L4 |
| 6-7 | `modal run modal_train.py::train --mode partial` | L4 |
| 8 | `modal run modal_train.py::infer` | L4 |
| GATE 3 | `modal run modal_train.py::gate_diff` | — |
| 9 | `modal run modal_train.py::metrics` | L4 |
| 10 | `modal run modal_train.py::infer_testset --testset <Set>` | L4 / L40S |
| 11 | `modal run modal_train.py::metrics --testset <Set>` | L4 |
| 12 | `python scripts/stat_tests.py` (lokal) | — |

Fase 10–12 adalah evaluasi pada set uji eksternal (§10c–§10d).

Semua state ada di Volume `ifga-sr`. Direktori data diberi akhiran `_<data_tag>`
jika `--data-tag` dipakai (mis. `cache_mix40k`); tanpa tag, path lama dipakai:

```
/vol/
├── source_hr[_<tag>]/                citra HR sumber
├── pairs[_<tag>]/{lr,gt}/            pasangan hasil degradasi Real-ESRGAN
├── cache[_<tag>]/steps1/{latent,gt}/ keluaran cache_latents.py
├── configs/                          modal-sd-turbo.yaml (dibuat otomatis)
├── weights/                          noise_predictor_sd_turbo_v5.pth
├── models/                           cache HF (sd-turbo)
├── experiments/fga_<mode>_<tag>/     checkpoint + config.json + history.json
├── eval/gt/                          GT split validasi (ditulis `infer`)
├── testsets/<Set>/{lq,gt}/           set uji eksternal (diunggah manual)
├── out/                              hasil inferensi + log/CSV metrik
└── gates/                            PNG bukti gate
```

---

## 5. Fase 1: Citra HR sumber

```bash
modal run modal_train.py::prepare
```

Default `--source div2k_valid` = 100 citra / 449 MB. Sumber yang tersedia:

| `--source` | Isi |
|---|---|
| `div2k_valid` | DIV2K validation, 100 citra |
| `div2k_train` | DIV2K train, 800 citra |
| `lsdir` | LSDIR (protokol InvSR), diunduh streaming dari HuggingFace |
| `ffhq` | FFHQ 512×512 (protokol InvSR), diunduh streaming |

Data latih yang dilaporkan (`mix40k`) adalah 20.000 LSDIR + 20.000 FFHQ dalam
satu tag. `--n` membatasi jumlah citra, `--tag` memisahkan direktori:

```bash
modal run --detach modal_train.py::prepare --source lsdir --n 20000 --tag mix40k
modal run --detach modal_train.py::prepare --source ffhq  --n 20000 --tag mix40k
```

Idempoten per sumber: citra dinamai `<sumber>_<idx>.png`, jadi pemanggilan kedua
menambahkan FFHQ ke tag yang sama alih-alih terlewati.

Unduhannya memakai `requests` dengan streaming, bukan `wget`, karena `debian_slim`
tidak memuat wget, dan menambahkannya ke `apt_install` akan membatalkan cache
lapisan pip di atasnya sehingga torch ikut ter-build ulang. Ukuran unduhan
dicocokkan dengan `content-length`, karena zip yang terpotong gagal dengan pesan
yang membingungkan. Progres dicetak tiap ~134 MB; untuk `--dataset train`
(3,5 GB) hitung sekitar 3-6 menit.

Untuk memakai citra sendiri (LSDIR, FFHQ), unggah dulu lalu lewati fase ini:

```bash
modal volume put ifga-sr ./citra_hr_lokal /source_hr
```

---

## 6. Fase 2: Pasangan LR/GT

Uji 8 citra dulu:

```bash
modal run modal_train.py::make_pairs --limit 8
```

Lalu set penuh:

```bash
modal run modal_train.py::make_pairs
```

Untuk data bertag, teruskan tag yang sama ke setiap fase. `mix40k` memakai 1
undian per citra:

```bash
modal run --detach modal_train.py::make_pairs --data-tag mix40k --draws 1
modal run --detach modal_train.py::cache --data-tag mix40k
```

### Ukuran HR: pilih sekarang, tidak bisa diubah nanti

Default di sini **`gt_size=512`**, berbeda dari 256 di notebook. Alasannya
konkret: `--crop` pada `train_fga.py` **dilewati** jika ukuran crop >= citra.
Dengan cache 256², `--crop 256` adalah no-op. Dengan GT 512² dan `--crop 256`,
kamu mendapat crop acak yang benar-benar bervariasi. Biaya per micro-step tetap
di level 256², tetapi ragam datanya naik banyak.

Mengecilkannya nanti **mewajibkan caching ulang.** Putuskan sebelum §7.

`--draws 4` menghasilkan 4 undian degradasi independen per citra HR. Ini penting:
caching membekukan satu degradasi per berkas, sedangkan InvSR melihat undian baru
setiap epoch. Beberapa undian memulihkan sebagian ragam itu.

Periksa hasilnya dengan mata:

```bash
modal volume get ifga-sr /pairs/lr ./cek_pairs
```

LR harus terlihat benar-benar terdegradasi (blur + noise + artefak JPEG), bukan
sekadar berukuran kecil.

---

## 7. Fase 3-4: Cache latent + GATE 1b

Smoke test 4 citra:

```bash
modal run modal_train.py::cache --limit 4
```

Skrip akan `raise RuntimeError` jika bentuk latent bukan `(1, 4, H/8, W/8)`.
Pemeriksaan itu menjaga terhadap pipeline yang mengabaikan `output_type="latent"`.

Fungsi ini juga menulis `configs/modal-sd-turbo.yaml` ke Volume, yang menyelesaikan
tiga masalah `configs/sample-sd-turbo.yaml`:

1. `model_start.ckpt_path: ~` → `sampler_invsr.py` assert gagal. Bobot noise
   predictor diunduh dari HF dan disimpan ke Volume.
2. `cache_dir` menunjuk path cluster penulis asli.
3. **`timesteps` default caching `[250, ...]` berbeda dari jadwal inferensi
   `[200]`.** Melatih di satu jadwal lalu mengevaluasi di jadwal lain adalah
   train/test mismatch **di dalam bagian pipeline yang dibekukan**, sehingga angkanya
   akan terlihat masuk akal tetapi tidak berarti seperti yang kamu pikir.
   Config yang ditulis di sini memakai jadwal inferensi untuk keduanya.

### GATE 1b: konvensi scaling latent

```bash
modal run modal_train.py::gate_roundtrip
modal volume get ifga-sr /gates/roundtrip.png ./roundtrip.png
```

`cache_latents.py` menyimpan latent **mentah**, sedangkan `train_fga.py`
membaginya dengan `vae.config.scaling_factor` sebelum decode. Kalau konvensi ini
tidak cocok, FGA akan dilatih untuk mengompensasi bug, bukan untuk menambah
detail.

**Lulus:** gambar terlihat wajar. Noise abu-abu atau distorsi berat = berhenti
dan perbaiki.

Cache penuh:

```bash
modal run modal_train.py::cache
```

Proses ini aman diinterupsi dan dilanjutkan, karena berkas yang sudah ada dilewati. **Satu
direktori cache ini dipakai bersama oleh run `partial` dan `full`.** Jangan
pernah membuatnya ulang di antara dua varian; cache bersama itulah sebagian dari
apa yang membuat ablasi terkontrol.

---

## 8. Fase 5: GATE 2, smoke test

Ada dua bagian: pemeriksaan otomatis (yang menjawab keempat kriteria secara
langsung) dan smoke test training (yang membuktikan loop-nya benar-benar jalan).

### 8a. Pemeriksaan otomatis

```bash
modal run modal_train.py::gate2
```

Ini tidak melatih apa pun. Fungsi ini memuat VAE tiga kali (`none`, `partial`, `full`),
lalu men-decode beberapa latent dari cache dan membandingkan hasilnya. Keluarannya
berakhir dengan tabel verdict:

```
========================================================================
LULUS  | 1. parameter dilatih bukan nol             | partial=... full=...
LULUS  | 2. parameter full > partial                | ... > ...
LULUS  | 3. zero-init: keluaran identik baseline    | max|selisih| ... (harus tepat 0.0)
LULUS  | 4. loss finit                              | tidak ada nan/inf
========================================================================
```

Fungsinya `assert` di akhir, jadi `modal run` keluar dengan status non-nol jika
ada yang gagal, sehingga aman dipakai sebagai gerbang di skrip.

**Kenapa perlu fungsi terpisah, bukan sekadar membaca log training.** Kriteria 3
berbunyi "loss di step 0 setara loss rekonstruksi baseline", tetapi tidak ada
apa pun di alur ini yang menghitung angka baseline itu, dan baris log pertama
`train_fga.py` baru muncul di step ke-`log_every`, tidak di step 0. `gate2`
menghitung baselinenya eksplisit dengan `mode="none"`.

Pemeriksaannya juga lebih ketat daripada "setara". Karena `unembed` di-zero-init,
`delta = conv(bobot 0, bias 0)` bernilai **tepat** 0.0, sehingga keluaran
partial/full yang belum dilatih harus **identik bit** dengan baseline, tidak cukup
hanya mirip. Karena itu `gate2` berjalan di float32 tanpa `autocast`, dan
kriteria lulusnya `max|rec - baseline| == 0.0`. Nilai bukan-nol berarti zero-init
tidak berlaku dan cabang residual sudah merusak prior pretrained sejak iterasi
pertama.

### 8b. Smoke test training

```bash
modal run modal_train.py::train --mode partial --iters 50 --accum 2 \
  --log-every 5 --val-every 25 --tag smoke
modal run modal_train.py::train --mode full --iters 50 --accum 2 \
  --log-every 5 --val-every 25 --tag smoke
```

`--log-every` dan `--val-every` **wajib diturunkan** untuk run 50 iterasi. Default
fungsinya (50 dan 500) dibuat untuk run panjang: pada 50 iterasi kamu hanya
mendapat satu baris log dan **validasi tidak pernah berjalan sama sekali**,
sehingga tidak ada `history.json` yang berguna.

Yang dibaca dari log:

| Kriteria | Baris yang dicari | Lulus bila |
|---|---|---|
| 1 & 2 | `[model] mode=... \| parameter dilatih = N (x% dari VAE)` | N bukan nol, dan N pada `full` > N pada `partial` |
| 3 | baris `[5/50] ... loss_total=...` pertama | setara nilai baseline dari §8a; bukan lonjakan besar |
| 4 | setiap baris `loss_*=` | tidak ada `nan` atau `inf` |

Ditambah dua hal yang hanya bisa dilihat di sini: baris `-> VAL loss=... psnr=...
lpips=...` benar-benar muncul (artinya jalur validasi dan pemilihan checkpoint
hidup), dan berkas `fga_partial_smoke_best.pth` tertulis ke Volume.

Kalau muncul `nan` di L4, penyebabnya bukan bf16; periksa `--w-freq`. Kalau kamu
memindahkannya ke GPU Turing, `--amp off` adalah jalan keluarnya, bukan `bf16`.

### 8c. Proyeksi biaya sebelum run panjang

Baca `[selesai] N menit` dari smoke test, lalu:

```
menit_per_micro = N / (50 * 2)
jam_run_penuh   = menit_per_micro * iters * accum / 60
```

Untuk `--iters 10000 --accum 4` (40.000 micro-step), pastikan hasilnya di bawah
timeout function (24 jam). Kalau terlalu lama, turunkan `--inner-dim` ke 32
(kira-kira menyeparuh komputasi FGA) atau kecilkan `--crop`.

### 8d. Bersihkan artefak smoke test

```bash
modal volume rm -r ifga-sr /experiments/fga_partial_smoke
modal volume rm -r ifga-sr /experiments/fga_full_smoke
```

## 9. Fase 6-7: Latih `partial` dan `full`

```bash
modal run --detach modal_train.py::train --mode partial
modal run --detach modal_train.py::train --mode full
```

**Pakai `--detach`.** Tanpanya, menutup terminal atau kehilangan koneksi akan
membunuh run, padahal `train_fga.py` tidak punya resume. Dengan `--detach`, run
tetap hidup di server; pantau dari dashboard atau `modal app logs`.

### Default fungsi ini bukan default skrip

`train` di `modal_train.py` memakai `freq_mode="magnitude"`,
`select_by="lpips"`, `w_freq=1.0`, `w_lpips=0.5`. Ini **disengaja** dan berbeda
dari default `train_fga.py`.

Default skripnya (`freq_mode="full"`, `select_by="psnr"`) menghasilkan model yang
lebih **halus** daripada baseline:

- `frequency_l1_loss` menghitung selisih FFT **kompleks** pada basis ortonormal.
  Karena rFFT ortonormal adalah transformasi uniter, teorema Parseval membuatnya
  ekuivalen dengan loss piksel, sehingga tidak menambah sinyal supervisi baru. Ia sensitif fase,
  jadi tekstur yang benar secara statistik tetapi bergeser beberapa piksel
  dihukum berat. Cara termurah bagi optimizer untuk menurunkannya adalah
  **meredam** detail tersebut.
- `--select_by psnr` memilih checkpoint dengan error kuadrat terkecil, yaitu
  varian paling halus di antara semua step tervalidasi.

`freq_mode="magnitude"` membuang fase lewat `.abs()` sebelum menghitung selisih,
jadi yang disupervisi adalah energi tiap frekuensi. Begitu energi band tinggi
turun di bawah GT, loss **naik**, sehingga penghalusan tidak lagi menjadi jalan keluar yang murah.

### Kondisi pembanding untuk tabel ablasi

Kamu tetap membutuhkan angka dari objective lama. Jalankan dengan `tag` berbeda
supaya tidak menimpa:

```bash
modal run --detach modal_train.py::train --mode partial \
  --freq-mode full --w-freq 0.1 --w-lpips 0.0 --select-by psnr --tag base
```

Perhatikan konversi nama flag: Modal CLI memetakan parameter Python `w_freq`
menjadi `--w-freq` (garis bawah jadi tanda hubung).

### Mengganti GPU, dan kenapa itu jarang menolong

GPU dibaca dari environment saat import, karena `gpu=` pada `@app.function`
dievaluasi saat dekorasi, bukan saat pemanggilan:

```bash
IFGA_GPU=A100-40GB modal run --detach modal_train.py::train --mode partial
```

Nilai yang umum tersedia: `T4`, `L4`, `A10G`, `L40S`, `A100-40GB`, `A100-80GB`,
`H100`. Cek dokumentasi Modal untuk daftar terkini, karena ketersediaan dan namanya
bisa berubah. Semua dari A10G ke atas punya bf16 native.

**Tetapi naik tier kemungkinan besar tidak mempercepat banyak.** Pada `--batch 1`
dengan crop 256, satu micro-step hanya men-decode latent 32x32x4 menjadi
256x256x3. Ditambah tiga hal:

- `vae.decoder.gradient_checkpointing = True` menukar komputasi dengan memori:
  aktivasi dihitung ulang, jadi masalahnya bukan kapasitas memori.
- FGA dipakai dengan `window_size=1, overlap_ratio=4`, sehingga menghasilkan
  `h*w` window attention yang masing-masing hanya 4 query x 25 key. Ribuan
  operasi mungil seperti ini dibatasi **overhead kernel dan bandwidth**, bukan
  FLOPs.
- `--batch 1` membuat okupansi GPU sangat rendah. H100 tidak memperbaiki okupansi
  rendah; ia hanya menganggur lebih mahal.

Jadi H100 untuk model 0,3 juta parameter di batch 1 adalah kredit yang terbakar
sia-sia.

**Pengungkit yang benar: naikkan `--batch`.** Ini baru mungkin karena `--crop`
membuat semua sampel berukuran seragam. Tanpa crop, dataset mengembalikan citra
penuh dan `default_collate` tidak bisa menumpuk tensor beda ukuran (itu sebabnya
notebook mewajibkan `--batch 1`).

Jaga `batch x accum` tetap sama agar batch efektifnya tidak berubah:

```bash
# ekuivalen secara matematis dengan --batch 1 --accum 4
IFGA_GPU=A100-40GB modal run --detach modal_train.py::train \
  --mode partial --batch 4 --accum 1
```

Gradiennya identik: `train_fga.py` memakai `loss / args.accum` dan loss-nya
sendiri rata-rata atas batch, jadi rata-rata atas 4 sampel adalah hal yang sama
entah lewat batch atau akumulasi.

**Ukur dulu, jangan asumsi.** Jalankan smoke test §8b di L4, lalu ulangi di tier
yang kamu incar dengan `--batch` yang lebih besar, dan bandingkan
`[selesai] N menit`. Kalau selisihnya kecil, GPU bukan hambatanmu.

Dua pengungkit lain yang berpengaruh lebih besar daripada tier GPU:
`--inner-dim 32` (kira-kira menyeparuh komputasi FGA) dan `--crop` yang lebih
kecil.

> **Syarat ablasi.** `batch`, `accum`, dan GPU harus **identik** antara `partial`
> dan `full`. Melatih satu varian di A100 batch 4 dan satunya di L4 batch 1
> membuat perbandingan H3 terkonfound, meski batch efektifnya sama.

### Flag yang tersedia di `train`

Setiap argumen loss `train_fga.py` diteruskan oleh fungsi Modal, dengan garis
bawah menjadi tanda hubung:

| Modal CLI | default | v2.1 | keterangan |
|---|---|---|---|
| `--w-pixel` | 1.0 | **0.1** | penyumbang utama tarikan ke arah blur |
| `--w-freq` | 1.0 | **2.0** | bobot term frekuensi |
| `--w-lpips` | 0.5 | **2.0** | bobot LPIPS |
| `--lpips-net` | alex | **vgg** | alex terpuaskan oleh penghalusan |
| `--freq-mode` | magnitude | magnitude | `full` \| `highpass` \| `magnitude` |
| `--freq-cutoff` | 0.25 | **0.5** | batas band, fraksi Nyquist |
| `--pixel-type` | l1 | l1 | `l1` \| `l2` |
| `--select-by` | lpips | lpips | `psnr` \| `lpips` \| `loss` \| `sharp` |
| `--w-sharp` `--sharp-ratio` | 0, 1.0 | off | loss ketajaman satu arah (eksperimental) |
| `--w-gan` `--d-lr` `--d-base` `--gan-start` | 0, 1e-4, 64, 1000 | off | PatchGAN (eksperimental) |
| `--split-by` `--val-scenes` | scene, 8 | scene, **20** | lihat §10a |
| `--data-tag` | — | `mix40k` | memilih `cache_<tag>/` |
| `--tag` | mag | `v2.1m40` | nama direktori `experiments/fga_<mode>_<tag>` |
| `--lr` `--amp` `--seed` `--val-size` | 1e-4, bf16, 123456, 32 | sama | |
| `--crop` `--batch` `--accum` `--inner-dim` | 256, 1, 4, 64 | sama | |
| `--log-every` `--val-every` | 50, 500 | sama | turunkan untuk smoke test |

Konfigurasi yang dilaporkan di [`RESULTS.md`](RESULTS.md) (v2.1 pada `mix40k`):

```bash
modal run --detach modal_train.py::train --mode partial --data-tag mix40k --tag v2.1m40 \
  --w-pixel 0.1 --w-freq 2.0 --w-lpips 2.0 --lpips-net vgg --freq-cutoff 0.5 --val-scenes 20
modal run --detach modal_train.py::train --mode full --data-tag mix40k --tag v2.1m40 \
  --w-pixel 0.1 --w-freq 2.0 --w-lpips 2.0 --lpips-net vgg --freq-cutoff 0.5 --val-scenes 20
```

Alasan tiap pilihan ada di [`TRAINING.md`](TRAINING.md) §6.4. Varian ablasi tanpa
LPIPS (`v2.1m40nolp`) dijelaskan di §10e.

### Kalibrasi `w_freq`

Skala `magnitude` berbeda dari `full`, jadi `w_freq=0.1` terlalu lemah untuk
mengalahkan tarikan L1 piksel. Lakukan probe 500 iterasi sebelum run panjang:

```bash
for W in 0.5 1.0 2.0; do
  modal run modal_train.py::train --mode partial --iters 500 \
    --w-freq $W --tag "probe$W"
done
```

### Tanda training yang sehat (PSNR naik bukan tandanya)

Dengan objective ini, **PSNR turun sedikit sementara LPIPS jelas membaik**. Itu
tanda modul frekuensi bekerja, bukan regresi. Kalau PSNR ikut naik, `w_freq`
masih terlalu kecil.

- `loss_freq` harus turun **bersamaan** dengan `loss_pixel`, tidak saling tukar.
- `spec` (konsistensi spektral) naik.
- Kalau PSNR validasi **persis** di nilai baseline selama ribuan step, FGA
  belajar mengeluarkan nol, artinya cabang residual tidak menemukan sinyal. Periksa LR
  dan pastikan gradien sampai ke parameter FGA.

### Syarat perbandingan terkontrol

`--data_dir`, `--iters`, `--batch`, `--accum`, `--crop`, `--lr`, `--seed`,
`--amp`, dan **setiap bobot loss** harus identik antara `partial` dan `full`.
Satu saja berbeda, perbandingannya terkonfound dan tidak ada kesimpulan H3 yang
mengikutinya. Verifikasi setelah keduanya selesai:

```bash
modal volume get ifga-sr /experiments/fga_partial_mag/config.json ./p.json
modal volume get ifga-sr /experiments/fga_full_mag/config.json ./f.json
python -c "
import json
a, b = json.load(open('p.json')), json.load(open('f.json'))
diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
extra = set(diff) - {'mode', 'out_dir'}
print(json.dumps(diff, indent=2))
print('TERKONFOUND:', extra if extra else 'tidak — perbandingan valid')
"
```

---

## 10. Fase 8-9: Inferensi, GATE 3, metrik

Tiga kondisi, perintah identik kecuali `--fga-mode`:

```bash
modal run modal_train.py::infer --fga-mode none
modal run modal_train.py::infer --fga-mode partial --tag mag
modal run modal_train.py::infer --fga-mode full    --tag mag
```

`infer` merekonstruksi split validasi yang sama dengan `LatentHRDataset`
(scene yang ditahan, lihat §10a), jadi FGA tidak pernah melihatnya saat training.
Melaporkan angka di pasangan training tidak bermakna. Untuk data bertag, tambahkan
`--data-tag mix40k --val-scenes 20` supaya daftar gambarnya cocok dengan split
training. GT-nya disalin ke `/vol/eval/gt`.

### GATE 3: keluaran harus benar-benar berbeda dari baseline

```bash
modal run modal_train.py::gate_diff
```

Ini pemeriksaan paling penting di seluruh runbook. Kalau `mean abs diff` tepat
`0.0`, bobot FGA tidak sampai ke model dan **setiap metrik hilirnya hanya duplikat
baseline**, sehingga hasil yang terlihat seperti "FGA tidak berpengaruh" padahal itu bug
wiring. `partial` dan `full` juga harus berbeda satu sama lain, kalau tidak dua
kondisimu diam-diam model yang sama.

Metrik:

```bash
modal run modal_train.py::metrics --name baseline
modal run modal_train.py::metrics --name partial_mag
modal run modal_train.py::metrics --name full_mag
```

Setiap pemanggilan `metrics` menulis dua berkas: `out/metrics_<nama>.log` (rata-rata)
dan `out/metrics_<nama>.csv` (nilai **per gambar**, masukan uji statistik §10d).

PSNR/SSIM menghargai fidelitas piksel dan cenderung **menghukum** detail
frekuensi tinggi yang justru ingin ditambahkan FGA. Laporkan LPIPS di
sampingnya, jangan PSNR sendirian: penurunan PSNR kecil dengan perbaikan LPIPS
yang jelas adalah tanda modul frekuensi bekerja, bukan regresi.

Untuk mereproduksi angka kuantitatif protokol InvSR pada ImageNet-Test dan
RealSRV3, tambahkan `--color-fix wavelet`.

### Dua flag yang tidak boleh dilupakan

`inference_invsr.py` **menimpa** `cache_dir` dan `model_start.ckpt_path` dari YAML
dengan defaultnya sendiri, `./weights`, yang relatif terhadap `/repo` yang read-only
di container. Tanpa `--sd_path` dan `--started_ckpt_path` yang menunjuk Volume, ia
mencoba mengunduh ulang sd-turbo ~2,5 GB setiap run atau langsung gagal menulis.
`modal_train.py::infer` sudah mengirim keduanya; ingat ini jika kamu memanggil
`inference_invsr.py` secara manual lewat `modal shell`.

### Catatan presisi

`configs/sample-sd-turbo.yaml` memuat pipeline dengan
`torch_dtype: torch.float16`, jadi jalur upsampler bawaan berjalan fp16 saat
inferensi sementara FGA dilatih di float32. `inject_fga` menjaga FGA tetap
float32 dan mengonversi di batas modul, tetapi selisih presisi jalur `base`
tetap ada. Ukur dan laporkan, jangan diasumsikan nol.

Config yang sama juga menyalakan `tiled_vae: True` dengan
`latent_tiled_size: 128`. Untuk evaluasi 256²-512² tiling tidak aktif. Kalau kamu
mengevaluasi citra > 1024 px, decoder berjalan per-tile sementara training tidak
pernah begitu, dan `delta` FGA ikut ter-blend di sambungan tile. Sebutkan hal itu
jika melaporkan angka pada RealSet80.

---

## 10a. Set evaluasi: cacat split dan cara menghindarinya

**Cacat yang ditemukan pada 2026-09-09.** `LatentHRDataset` versi lama memilih
validasi sebagai **32 nama pertama setelah disortir**. Karena `make_pairs.py`
menamai berkas `<scene>_d<draw>`, batas itu bergeser setiap kali `--draws`
berubah:

| `--draws` | 32 nama pertama | scene unik |
|---|---|---|
| 4 | 0801–0808 x d0–d3 | 8 |
| 8 | 0801–0804 x d0–d7 | **4** |

Hanya 16 nama beririsan, dan akibatnya berlapis:

- Hasil sebelum dan sesudah perubahan `--draws` **dievaluasi pada gambar yang
  berbeda**, jadi tidak sebanding.
- Scene 0805–0808 berpindah dari validasi ke **training**, sehingga checkpoint
  lama dan baru bahkan tidak berbagi definisi "data yang belum dilihat".
- Keragaman scene turun dari 8 ke 4.

**Mengapa ini fatal untuk metrik ketajaman.** Varians Laplacian GT terukur
0.019818 pada subset 8-scene dan 0.007133 pada subset 4-scene, berbeda **2,8x**.
Metrik ketajaman didominasi konten scene, bukan model. Pada subset lama baseline
tampak 29% **di bawah** GT; pada subset baru ia 46% **di atas** GT. Kesimpulan
yang berlawanan dari model yang sama.

### Perbaikannya

`--split-by scene` (sekarang default) menahan scene utuh beserta seluruh
draw-nya, jadi menambah undian degradasi tidak lagi menggeser batas train/val:

```bash
modal run --detach modal_train.py::train --mode partial \
  --split-by scene --val-scenes 8 --tag v3
```

`--split-by name` masih ada, khusus untuk mereproduksi run lama. Ia mencetak
peringatan, dan nilainya terekam di `config.json`.

### Set evaluasi eksplisit

Untuk perbandingan yang harus tahan terhadap perubahan data apa pun, sebut
scene-nya secara langsung. Cara ini mengabaikan seluruh logika split:

```bash
modal run modal_train.py::infer --fga-mode partial --tag v2 \
  --scenes 0801,0802,0803,0804 --out-name partial_v2_fixed
```

`--per-scene N` mengambil N draw pertama tiap scene. Untuk metrik ketajaman,
**banyak scene x sedikit draw** jauh lebih informatif daripada sedikit scene x
banyak draw pada jumlah gambar yang sama.

> **Aturan.** Saat membandingkan checkpoint yang dilatih pada split berbeda, set
> evaluasi harus berisi hanya scene yang ditahan dari **semua** checkpoint yang
> dibandingkan. Untuk checkpoint di repo ini, irisan itu adalah 0801–0804.

---

## 10b. Menghindari hasil yang tertimpa

Tidak ada satu pun skrip di repo ini yang memperingatkan saat menimpa:
`inference_invsr.py` memakai `mkdir(delete=False)` lalu menulis PNG dengan nama
berkas input yang sama, dan `save_fga` menimpa `.pth` apa adanya. Dua kali jalan
dengan nama sama = hasil lama hilang tanpa jejak.

Tiga lapis perlindungan:

**1. Nama otomatis menyertakan rezim sampling.** `infer` menulis ke
`out/baseline_s5`, `out/partial_v2_s5`, sehingga hasil 1-step dan 5-step tidak
pernah bertabrakan.

**2. `--tag` memisahkan varian training.** Satu tag = satu direktori
`experiments/fga_<mode>_<tag>/`. Ganti tag setiap kali komposisi loss berubah;
itu juga yang membuat tabel ablasimu bisa dilacak.

**3. Penjaga eksplisit.** `train`, `infer`, dan `metrics` menolak berjalan jika
targetnya sudah berisi hasil:

```
RuntimeError: /vol/out/partial_v2_s5 sudah berisi 32 berkas *.png (mis. 0801_d0.png).
Menjalankan ini akan menimpanya. Pilih salah satu:
  - pakai --out-name <nama lain>, atau --tag yang berbeda
  - tambahkan --overwrite bila memang ingin menimpa
```

Lewati dengan `--overwrite` hanya saat kamu memang ingin mengganti hasil itu,
misalnya mengulang run yang gagal di tengah.

`infer` juga punya `--out-name` untuk menamai direktori keluaran secara bebas,
mis. `--out-name partial_v2_s5_wavelet` saat membandingkan efek `--color-fix`
pada checkpoint yang sama.

---

## 10c. Evaluasi set uji eksternal

Protokol InvSR mengevaluasi pada tiga set. Ketiganya dibaca dari
`/vol/testsets/<Set>/`, bukan dari split data latih.

| Set | Jumlah | GT | Color fix | Sumber lokal |
|---|---|---|---|---|
| `ImageNet-Test` | 3.000 | ada | `wavelet` | unduhan InvSR (Google Drive), sudah berbentuk `lq/` + `gt/` |
| `RealSR-V3` | 100 | ada | `wavelet` | arsip `RealSR(V3).tar` dari repo `csjcai/RealSR`, disusun `prepare_realsr.py` |
| `RealSet80` | 80 | tidak ada | — | `testdata/RealSet80` di repo |

### 1. Susun di lokal

Format wajib: `testsets/<Set>/lq/` dan `testsets/<Set>/gt/` dengan **nama berkas
identik**, karena metrik memasangkan SR dan GT berdasarkan nama. `testsets/`
di-ignore git (1,6 GB).

```bash
python scripts/prepare_realsr.py --src "~/Downloads/RealSR(V3).tar" --out testsets/RealSR-V3
```

`prepare_realsr.py` menerima `.tar`, `.zip`, atau folder, dan mengambil
`Test/4`. Nama `Canon_001_LR4.png` dan `Canon_001_HR.png` disamakan menjadi
`Canon_001.png`. LR V3 sudah berukuran ¼ HR; LR V1/V2 (seukuran HR) otomatis
dikecilkan. Pastikan keluarannya `100 pasangan`; arsip V1 hanya berisi 30.

### 2. Unggah ke Volume (sekali saja)

```bash
modal volume put ifga-sr testsets/ImageNet-Test/lq /testsets/ImageNet-Test/lq
modal volume put ifga-sr testsets/ImageNet-Test/gt /testsets/ImageNet-Test/gt
modal volume put ifga-sr testsets/RealSR-V3/lq /testsets/RealSR-V3/lq
modal volume put ifga-sr testsets/RealSR-V3/gt /testsets/RealSR-V3/gt
modal volume put ifga-sr testsets/RealSet80/lq /testsets/RealSet80/lq
modal volume ls ifga-sr /testsets
```

### 3. Inferensi

Tiga kondisi per set, dengan setelan identik kecuali `--fga-mode`:

```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --color-fix wavelet
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --color-fix wavelet
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode full --tag v2.1m40 --color-fix wavelet
```

Ulangi untuk `ImageNet-Test` (dengan `--color-fix wavelet`) dan `RealSet80`
(**tanpa** `--color-fix`). Keluaran:
`/vol/out/<Set>_<baseline|mode_tag>_s<N>[_<color_fix>]`, misalnya
`RealSR-V3_full_v2.1m40_s1_wavelet`.

> **`full` pada LR besar butuh GPU 48 GB.** LR di atas 128 px diproses per patch,
> 8 patch sekaligus, dan FGA berjalan di float32. Pada RealSR-V3 dan RealSet80,
> `full` gagal di L4 24 GB sementara baseline dan `partial` lancar. Jalankan
> `full` dengan `IFGA_GPU=L40S`. ImageNet-Test (LR 128, satu patch) cukup di L4.
>
> PowerShell: `$env:IFGA_GPU="L40S"`, jalankan, lalu `Remove-Item Env:IFGA_GPU`.
> Bash: `IFGA_GPU=L40S modal run ...`.
>
> Jangan menurunkan ukuran batch patch sebagai gantinya: noise awal dibuat per
> batch, jadi hasilnya tidak lagi sebanding dengan baseline.

### 4. Metrik

```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_baseline_s1_wavelet --testset RealSR-V3
modal run --detach modal_train.py::metrics --name RealSR-V3_partial_v2.1m40_s1_wavelet --testset RealSR-V3
modal run --detach modal_train.py::metrics --name RealSR-V3_full_v2.1m40_s1_wavelet --testset RealSR-V3
```

Jika `/vol/testsets/<Set>/gt` ada, yang dihitung metrik referensi (PSNR, SSIM,
LPIPS, FRC tiga pita, serta `FRC64_AUC` dan `FRC64_TOP25` sesuai protokol
proposal) plus CLIPIQA dan MUSIQ. Jika tidak ada (RealSet80), hanya metrik
tanpa-referensi; tambahkan `--maniqa` untuk MANIQA.

### 5. Unduh CSV

```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_baseline_s1_wavelet.csv ./out/ --force
```

Satu baris per berkas (3 set × 3 kondisi = 9 CSV). Tujuannya `./out/`, bukan
`./out`: `modal volume get` meletakkan direktori remote **di dalam** tujuan.

---

## 10d. Uji statistik

Berjalan lokal, tanpa GPU. Satu perintah per set: setiap kondisi dibandingkan
dengan baseline pada gambar yang sama.

```bash
uv run --no-project --with numpy --with scipy python scripts/stat_tests.py \
  --base out/metrics_RealSR-V3_baseline_s1_wavelet.csv \
  --cond out/metrics_RealSR-V3_partial_v2.1m40_s1_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40_s1_wavelet.csv \
  --labels partial full --out out/stat_RealSR-V3
```

Tanpa `uv`: `pip install numpy scipy`, lalu `python scripts/stat_tests.py ...`
dengan argumen yang sama.

Keluaran `out/stat_<Set>.md` dan `.csv` berisi, per metrik: selisih rata-rata,
CI 95% (t dan bootstrap), p uji-t dan Wilcoxon, p Bonferroni, q
Benjamini-Hochberg, Cohen's dz, win rate, dan vonis lebih baik / lebih buruk /
tidak berbeda nyata (memperhitungkan arah metrik). Skrip berhenti jika daftar
gambar antar-CSV tidak identik, jadi infer atau metrik yang gagal sebagian
langsung ketahuan.

Unit analisisnya **scene** (nama tanpa akhiran `_d<k>`). Set uji eksternal tidak
punya akhiran itu, jadi setiap gambar adalah satu unit.

---

## 10e. Ablasi tanpa LPIPS

LPIPS-VGG ikut dipakai di loss v2.1, padahal LPIPS juga salah satu metrik utama
hipotesis. Untuk menunjukkan bahwa perbaikan fidelitas tidak berasal dari
optimasi langsung terhadap metrik uji, `partial` dan `full` dilatih ulang dengan
resep v2.1 tanpa LPIPS, dengan tag `v2.1m40nolp`.

| | `v2.1m40` | `v2.1m40nolp` |
|---|---|---|
| Loss | L1 0,1 + frekuensi 2,0 + LPIPS-VGG 2,0 | L1 0,1 + frekuensi 2,0 |
| `--w-lpips` | 2.0 | **0** |
| `--select-by` | lpips | **loss** |
| Data, iterasi, crop, lr, seed, dan flag lain | sesuai `config.json` v2.1m40 | sama |

`--select-by loss` dipakai supaya LPIPS tidak menyentuh model sama sekali, baik
saat training maupun saat pemilihan checkpoint. Akibatnya ada dua hal yang
berubah sekaligus (loss dan cara seleksi), dan hal itu perlu disebut ketika
hasilnya dilaporkan.

> Cocokkan dulu dengan `config.json` v2.1m40 sebelum menjalankan. Perintah di
> bawah memakai resep v2.1 yang tercantum di §9. Jika `config.json` memuat nilai
> lain (misalnya `inner_dim`, `seed`, `warmup`), salin nilai itu ke perintah
> supaya hanya LPIPS yang berbeda.

### 1. Training

Kira-kira 2 jam L4 per run, dan keduanya dapat berjalan paralel.

```bash
modal run --detach modal_train.py::train --mode partial --data-tag mix40k --tag v2.1m40nolp --w-pixel 0.1 --w-freq 2.0 --freq-cutoff 0.5 --w-lpips 0 --select-by loss --val-scenes 20
```
```bash
modal run --detach modal_train.py::train --mode full --data-tag mix40k --tag v2.1m40nolp --w-pixel 0.1 --w-freq 2.0 --freq-cutoff 0.5 --w-lpips 0 --select-by loss --val-scenes 20
```

### 2. Inferensi

Baseline tidak perlu diulang. Jalankan `full` di RealSR-V3 dengan
`IFGA_GPU=L40S` (§10c).

```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode partial --tag v2.1m40nolp --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode full --tag v2.1m40nolp --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40nolp --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode full --tag v2.1m40nolp --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSet80 --fga-mode partial --tag v2.1m40nolp
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSet80 --fga-mode full --tag v2.1m40nolp
```

### 3. Metrik

```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_partial_v2.1m40nolp_s1_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_full_v2.1m40nolp_s1_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_partial_v2.1m40nolp_s1_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_full_v2.1m40nolp_s1_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSet80_partial_v2.1m40nolp_s1 --testset RealSet80 --maniqa
```
```bash
modal run --detach modal_train.py::metrics --name RealSet80_full_v2.1m40nolp_s1 --testset RealSet80 --maniqa
```

Nama keluaran mengikuti pola hasil v2.1m40. Jika ada yang ditolak, cek nama
sebenarnya dengan `modal volume ls ifga-sr /out`.

### 4. Unduh dan uji statistik

Unduh keenam CSV `metrics_*_v2.1m40nolp_*.csv` ke `./out/` (§10c langkah 5),
lalu uji keempat kondisi dalam satu laporan per set:

```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_baseline_s1_wavelet.csv --cond out/metrics_ImageNet-Test_partial_v2.1m40_s1_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40_s1_wavelet.csv out/metrics_ImageNet-Test_partial_v2.1m40nolp_s1_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40nolp_s1_wavelet.csv --labels partial full partial_nolp full_nolp --out out/stat_ImageNet-Test
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_baseline_s1_wavelet.csv --cond out/metrics_RealSR-V3_partial_v2.1m40_s1_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40_s1_wavelet.csv out/metrics_RealSR-V3_partial_v2.1m40nolp_s1_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40nolp_s1_wavelet.csv --labels partial full partial_nolp full_nolp --out out/stat_RealSR-V3
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSet80_baseline_s1.csv --cond out/metrics_RealSet80_partial_v2.1m40_s1.csv out/metrics_RealSet80_full_v2.1m40_s1.csv out/metrics_RealSet80_partial_v2.1m40nolp_s1.csv out/metrics_RealSet80_full_v2.1m40nolp_s1.csv --labels partial full partial_nolp full_nolp --out out/stat_RealSet80
```

### Cara membaca hasilnya

- Jika `*_nolp` tetap lebih baik dari baseline pada FRC dan LPIPS, perbaikan
  berasal dari FGA dan loss frekuensi, tidak dari optimasi LPIPS.
- Jika `*_nolp` hanya membaik pada PSNR dan FRC sementara LPIPS tidak, sumbangan
  LPIPS di loss dilaporkan secara terbuka.
- Selisih CLIPIQA antara `*_nolp` dan `v2.1m40` menunjukkan apakah penurunan
  CLIPIQA disebabkan LPIPS di loss atau oleh FGA itu sendiri.

## 10f. Overhead dan round-trip VAE

Dua pengukuran untuk Bab III yang tidak butuh training atau infer ulang.

### Overhead komputasi (Bab III 3.8)

`overhead` membangun pipeline InvSR yang sama dengan `infer_testset` untuk
`none`, `partial`, dan `full`, lalu mengukur parameter FGA, GFLOPs decoder
(satu latent 64×64, yaitu satu patch HR 512), GFLOPs pipeline untuk LR 128,
waktu per citra (3 pemanasan + 20 ulangan, CUDA event), dan VRAM puncak.
Fungsi ini selalu memakai L40S supaya ketiga varian diukur di GPU yang sama,
jadi `IFGA_GPU` tidak perlu diatur.

```bash
modal run --detach modal_train.py::overhead --tag v2.1m40
```

Citra ujinya adalah berkas LR pertama ImageNet-Test (128×128) dan berkas LR
pertama RealSR-V3. Keluarannya `/vol/out/overhead_v2.1m40/overhead.md` dan
`overhead.json`. Unduh:

```bash
modal volume get ifga-sr /out/overhead_v2.1m40 ./out/ --force
```

### Round-trip VAE DIV2K (Bab III 3.2)

`roundtrip` meng-encode 100 HR DIV2K validation lalu langsung men-decode-nya
tanpa difusi, sekali dengan decoder asli dan sekali per checkpoint FGA. Setiap
citra dipotong menjadi ubin 512×512 tanpa tumpang tindih, encode dilakukan
sekali dengan VAE baseline, dan semua kondisi men-decode latent yang sama.
DIV2K diunduh otomatis ke `/vol/div2k_valid_hr` pada pemanggilan pertama.

```bash
modal run --detach modal_train.py::roundtrip --tags v2.1m40,v2.1m40nolp
```

Keluarannya ada di `/vol/out/roundtrip_DIV2K/`:

- `roundtrip_<kondisi>.csv`: per citra (PSNR, FRC_*, FRC64_*), masukan `stat_tests.py`
- `roundtrip_curve.csv`: kurva FRC rata-rata per kondisi, untuk grafik 2.3
- `roundtrip.md`: ringkasan rerata
- `png_<kondisi>/`: ubin pertama dari 4 citra pertama, untuk panel visual

Unduh lalu uji statistik:

```bash
modal volume get ifga-sr /out/roundtrip_DIV2K ./out/ --force
```
```bash
python scripts/stat_tests.py --base out/roundtrip_DIV2K/roundtrip_none.csv --cond out/roundtrip_DIV2K/roundtrip_partial_v2.1m40.csv out/roundtrip_DIV2K/roundtrip_full_v2.1m40.csv out/roundtrip_DIV2K/roundtrip_partial_v2.1m40nolp.csv out/roundtrip_DIV2K/roundtrip_full_v2.1m40nolp.csv --labels partial full partial_nolp full_nolp --out out/stat_roundtrip_DIV2K
```

Jika `full` kehabisan memori di L4, kecilkan `--tile-bs 2` atau jalankan dengan
`IFGA_GPU=L40S`.

---

## 10g. Kurva FRC dan grafik Bab III

`frc_curves` menghitung kurva FRC rata-rata per kondisi (baseline, `partial`, `full`,
`partial_nolp`, `full_nolp`) pada satu set uji ber-GT, langsung dari citra SR di
volume. Hanya CPU, tanpa GPU. Keluarannya `/vol/out/frc_curve_<set>.csv`.

```bash
modal run --detach modal_train.py::frc_curves --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::frc_curves --testset RealSR-V3 --overwrite
```
```bash
modal volume get ifga-sr /out/frc_curve_ImageNet-Test.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/frc_curve_RealSR-V3.csv ./out/ --force
```

`--overwrite` pada RealSR-V3 diperlukan hanya jika file itu sudah ada di volume.
Lalu buat ulang semua tabel dan grafik (lokal, tanpa GPU):

```bash
python scripts/make_figures.py
```

Keluaran di `out/figures/`: `kalibrasi_runs.md`, `train_v2.1m40.png`, `frc_<set>.png`,
`frc_roundtrip_DIV2K.png`, `delta_<set>.png`, `gain_RealSR-V3.png`.

---

## 10h. Sampling 3 dan 5 langkah (PLAN O.1)

Menjawab analisis opsional Bab II 2.7: apakah manfaat FGA mengecil ketika difusi
memiliki iterasi korektif. Checkpoint `v2.1m40` dipakai apa adanya (dilatih pada laten
1 langkah). Timestep mengikuti default `inference_invsr.py`: 3 langkah
`[200, 100, 50]`, 5 langkah `[250, 200, 150, 100, 50]`. Baseline ImageNet-Test dapat
dicocokkan dengan Tabel 1 paper InvSR (3 langkah {200, 100, 50}: PSNR 23,41; 5 langkah:
PSNR 22,70).

Keluaran: `/vol/out/<Set>_<baseline|mode_tag>_s3_wavelet` dan `..._s5_wavelet`, jadi
hasil 1 langkah tidak tertimpa. `full` pada RealSR-V3 butuh L40S (§10c); perintahnya
sudah memasang dan mencabut `IFGA_GPU` (PowerShell).

### 1. Inferensi (12 run)

```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --num-steps 3 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode partial --tag v2.1m40 --num-steps 3 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode full --tag v2.1m40 --num-steps 3 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --num-steps 5 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode partial --tag v2.1m40 --num-steps 5 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode full --tag v2.1m40 --num-steps 5 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --num-steps 3 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --num-steps 3 --color-fix wavelet
```
```bash
$env:IFGA_GPU="L40S"; modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode full --tag v2.1m40 --num-steps 3 --color-fix wavelet; Remove-Item Env:IFGA_GPU
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --num-steps 5 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --num-steps 5 --color-fix wavelet
```
```bash
$env:IFGA_GPU="L40S"; modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode full --tag v2.1m40 --num-steps 5 --color-fix wavelet; Remove-Item Env:IFGA_GPU
```

### 2. Metrik (12 run, setelah inferensi terkait selesai)

```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_baseline_s3_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_partial_v2.1m40_s3_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_full_v2.1m40_s3_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_baseline_s5_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_partial_v2.1m40_s5_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_full_v2.1m40_s5_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_baseline_s3_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_partial_v2.1m40_s3_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_full_v2.1m40_s3_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_baseline_s5_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_partial_v2.1m40_s5_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_full_v2.1m40_s5_wavelet --testset RealSR-V3
```

### 3. Unduh CSV

```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_baseline_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_partial_v2.1m40_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_full_v2.1m40_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_baseline_s5_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_partial_v2.1m40_s5_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_full_v2.1m40_s5_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_baseline_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_partial_v2.1m40_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_full_v2.1m40_s3_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_baseline_s5_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_partial_v2.1m40_s5_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_full_v2.1m40_s5_wavelet.csv ./out/ --force
```

### 4. Uji statistik (lokal)

Setiap varian dibandingkan dengan baseline pada jumlah langkah yang **sama**.

```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_baseline_s3_wavelet.csv --cond out/metrics_ImageNet-Test_partial_v2.1m40_s3_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40_s3_wavelet.csv --labels partial full --out out/stat_ImageNet-Test_s3
```
```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_baseline_s5_wavelet.csv --cond out/metrics_ImageNet-Test_partial_v2.1m40_s5_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40_s5_wavelet.csv --labels partial full --out out/stat_ImageNet-Test_s5
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_baseline_s3_wavelet.csv --cond out/metrics_RealSR-V3_partial_v2.1m40_s3_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40_s3_wavelet.csv --labels partial full --out out/stat_RealSR-V3_s3
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_baseline_s5_wavelet.csv --cond out/metrics_RealSR-V3_partial_v2.1m40_s5_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40_s5_wavelet.csv --labels partial full --out out/stat_RealSR-V3_s5
```

---

## 10i. Seed training kedua (PLAN O.2)

Mengukur variasi antar-run training. Resep identik dengan `v2.1m40` (cocok dengan
`experiments/fga_<mode>_v2.1m40/config.json`); yang berbeda hanya `--seed 2026`
(run pertama memakai default 123456) dan tag `v2.1m40seed2`, jadi checkpoint lama tidak tertimpa.
Split validasi ditentukan oleh nama scene, bukan seed, sehingga kedua run memilih
checkpoint pada 20 scene yang sama. Seed memengaruhi inisialisasi bobot, urutan data,
dan posisi crop.

Evaluasi cukup 1 langkah. ImageNet-Test dan RealSR-V3 wajib; RealSet80 opsional.
Perkiraan biaya: 2 × ~2 jam L4 training plus ~1-2 jam inferensi dan metrik.

### 1. Training (2 run, paralel)

```bash
modal run --detach modal_train.py::train --mode partial --data-tag mix40k --tag v2.1m40seed2 --w-pixel 0.1 --w-freq 2.0 --w-lpips 2.0 --lpips-net vgg --freq-cutoff 0.5 --val-scenes 20 --seed 2026
```
```bash
modal run --detach modal_train.py::train --mode full --data-tag mix40k --tag v2.1m40seed2 --w-pixel 0.1 --w-freq 2.0 --w-lpips 2.0 --lpips-net vgg --freq-cutoff 0.5 --val-scenes 20 --seed 2026
```

Tunggu keduanya selesai (`modal app list`) sebelum langkah 2.

### 2. Inferensi 1 langkah

```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode partial --tag v2.1m40seed2 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset ImageNet-Test --fga-mode full --tag v2.1m40seed2 --color-fix wavelet
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40seed2 --color-fix wavelet
```
```bash
$env:IFGA_GPU="L40S"; modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode full --tag v2.1m40seed2 --color-fix wavelet; Remove-Item Env:IFGA_GPU
```

Opsional, RealSet80 (tanpa color fix):

```bash
modal run --detach modal_train.py::infer_testset --testset RealSet80 --fga-mode partial --tag v2.1m40seed2
```
```bash
modal run --detach modal_train.py::infer_testset --testset RealSet80 --fga-mode full --tag v2.1m40seed2
```

Tunggu semua inferensi selesai sebelum langkah 3, karena `metrics` gagal jika folder
keluaran belum terisi.

### 3. Metrik

```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_partial_v2.1m40seed2_s1_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name ImageNet-Test_full_v2.1m40seed2_s1_wavelet --testset ImageNet-Test
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_partial_v2.1m40seed2_s1_wavelet --testset RealSR-V3
```
```bash
modal run --detach modal_train.py::metrics --name RealSR-V3_full_v2.1m40seed2_s1_wavelet --testset RealSR-V3
```

Opsional, RealSet80:

```bash
modal run --detach modal_train.py::metrics --name RealSet80_partial_v2.1m40seed2_s1 --testset RealSet80
```
```bash
modal run --detach modal_train.py::metrics --name RealSet80_full_v2.1m40seed2_s1 --testset RealSet80
```

### 4. Unduh CSV

```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_partial_v2.1m40seed2_s1_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_ImageNet-Test_full_v2.1m40seed2_s1_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_partial_v2.1m40seed2_s1_wavelet.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSR-V3_full_v2.1m40seed2_s1_wavelet.csv ./out/ --force
```

Opsional, RealSet80:

```bash
modal volume get ifga-sr /out/metrics_RealSet80_partial_v2.1m40seed2_s1.csv ./out/ --force
```
```bash
modal volume get ifga-sr /out/metrics_RealSet80_full_v2.1m40seed2_s1.csv ./out/ --force
```

### 5. Uji statistik (lokal)

Pertama, kedua seed terhadap baseline, untuk melihat apakah vonis per metrik sama:

```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_baseline_s1_wavelet.csv --cond out/metrics_ImageNet-Test_partial_v2.1m40_s1_wavelet.csv out/metrics_ImageNet-Test_partial_v2.1m40seed2_s1_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40_s1_wavelet.csv out/metrics_ImageNet-Test_full_v2.1m40seed2_s1_wavelet.csv --labels partial_seed1 partial_seed2 full_seed1 full_seed2 --out out/stat_ImageNet-Test_seed
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_baseline_s1_wavelet.csv --cond out/metrics_RealSR-V3_partial_v2.1m40_s1_wavelet.csv out/metrics_RealSR-V3_partial_v2.1m40seed2_s1_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40_s1_wavelet.csv out/metrics_RealSR-V3_full_v2.1m40seed2_s1_wavelet.csv --labels partial_seed1 partial_seed2 full_seed1 full_seed2 --out out/stat_RealSR-V3_seed
```

Kedua, seed 2 terhadap seed 1 langsung, untuk mengukur besar selisih antar-run:

```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_partial_v2.1m40_s1_wavelet.csv --cond out/metrics_ImageNet-Test_partial_v2.1m40seed2_s1_wavelet.csv --labels partial_seed2 --out out/stat_ImageNet-Test_partial_seed2vs1
```
```bash
python scripts/stat_tests.py --base out/metrics_ImageNet-Test_full_v2.1m40_s1_wavelet.csv --cond out/metrics_ImageNet-Test_full_v2.1m40seed2_s1_wavelet.csv --labels full_seed2 --out out/stat_ImageNet-Test_full_seed2vs1
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_partial_v2.1m40_s1_wavelet.csv --cond out/metrics_RealSR-V3_partial_v2.1m40seed2_s1_wavelet.csv --labels partial_seed2 --out out/stat_RealSR-V3_partial_seed2vs1
```
```bash
python scripts/stat_tests.py --base out/metrics_RealSR-V3_full_v2.1m40_s1_wavelet.csv --cond out/metrics_RealSR-V3_full_v2.1m40seed2_s1_wavelet.csv --labels full_seed2 --out out/stat_RealSR-V3_full_seed2vs1
```

Setelah selesai, push CSV dan file `out/stat_*seed*`.

---

## 11. Mengambil hasil

`modal volume get` meletakkan direktori remote **di dalam** tujuan, jadi tujuannya
adalah direktori induk:

```bash
# checkpoint + log (yang kamu arsipkan bersama angka yang dilaporkan)
modal volume get ifga-sr /experiments/fga_partial_v2.1m40 ./experiments/ --force

# citra hasil satu kondisi
modal volume get ifga-sr /out/RealSR-V3_full_v2.1m40_s1_wavelet ./out/ --force
```

`/out ./out` akan menghasilkan `./out/out/`. Untuk mengambil hasil split validasi
internal sekaligus, pakai `scripts/download_results.sh` (variabel `TAG`, `DATA`,
`STEPS`; memeriksa dulu bahwa profil aktif bisa melihat Volume).

Lima artefak yang membuat hasilmu reproducible: `config.json`, `history.json`,
berkas `.pth`, jumlah parameter dari GATE 2, dan `mean abs diff` dari GATE 3.
Tambahkan CSV metrik per gambar dan `out/stat_*.md` untuk evaluasi eksternal.

---

## 12. Troubleshooting

| Gejala | Sebab | Perbaikan |
|---|---|---|
| `ModuleNotFoundError: albumentations` | notebook menyebutnya opsional; sebenarnya diimpor di level modul oleh `realesrgan_dataset` | sudah ada di `pip_install`; jangan hapus |
| `ImportError: cannot import name 'StableDiffusionInvEnhancePipeline'` | diffusers PyPI menaungi versi vendored di `src/` | pastikan `PYTHONPATH` menempatkan `/repo/src` lebih dulu, dan **jangan** `pip install diffusers` |
| `libGL.so.1: cannot open shared object file` | `cv2` butuh pustaka sistem | `apt_install("libgl1", "libglib2.0-0")` — sudah ada |
| `AssertionError` pada `ckpt_path is not None` | `sample-sd-turbo.yaml` mengirim `ckpt_path: ~` | jalankan lewat `cache`/`infer`, yang memanggil `_write_config` |
| Checkpoint hilang setelah function selesai | `vol.commit()` tidak dipanggil | setiap function di `modal_train.py` sudah memanggilnya; tambahkan bila kamu menulis function baru |
| sd-turbo diunduh ulang setiap run | `HF_HOME` tidak menunjuk Volume | sudah diset di `.env()` pada image |
| Inferensi mengunduh ulang sd-turbo, atau gagal tulis di `./weights` | `inference_invsr.py` menimpa `cache_dir`/`ckpt_path` dari YAML | kirim `--sd_path` dan `--started_ckpt_path` (lihat §10) |
| `add_local_dir` tidak dikenali | CLI Modal terlalu lama | `uv tool install modal` (lihat §3) |
| `An image tried to run a build step after using image.add_local_*` | ada `pip_install`/`run_commands` setelah lapisan berkas lokal | turunkan varian image dari `_base`, dan panggil `_with_repo()` paling akhir |
| `error: externally-managed-environment` saat `pip install modal` | Python Homebrew ditandai PEP 668, jadi pip menolak dan tidak memasang apa pun | `uv tool install modal` — jangan `--break-system-packages` |
| `[Errno 2] No such file or directory: 'wget'` | `debian_slim` tidak memuat wget | sudah diganti `requests`; jangan tambahkan wget ke `apt_install` — itu membatalkan cache lapisan pip dan memaksa rebuild torch ~2,5 GB |
| `OSError: [Errno 18] Invalid cross-device link` | `os.rename` dari `/tmp` ke `/vol`, dua filesystem berbeda | tulis langsung ke Volume, atau pakai `shutil.move` |
| Run mati saat terminal ditutup | `--detach` tidak dipakai | `modal run --detach ...` |
| `nan` pada loss | fp16 pada GPU non-Ampere | tetap di L4 (bf16), atau `--amp off` |
| Jumlah parameter `partial` == `full` | pemilihan mode rusak | periksa `inject_fga`; ablasi tidak valid sampai ini beres |
| `Volume 'ifga-sr' not found` | profil Modal aktif milik workspace lain | `modal profile list`, lalu `modal token new --profile <nama>` dengan akun pemilik volume (§3) |
| `infer_testset --fga-mode full` gagal (`exit status 1`) sementara baseline/partial lancar | VRAM habis: LR besar → 8 patch float32 di tiga upsampler | `IFGA_GPU=L40S` (§10c); cek `modal app logs <id>` untuk `CUDA out of memory` |
| `tidak ada citra di /vol/testsets/<Set>/lq` | set uji belum diunggah | `modal volume put` (§10c langkah 2) |
| `UnicodeEncodeError: 'charmap' codec` di Windows | Python Windows memakai cp1252 | `$env:PYTHONUTF8="1"` di PowerShell, atau tarik versi skrip terbaru (sudah menulis UTF-8) |
| `daftar gambar berbeda dari baseline` di `stat_tests.py` | salah satu infer/metrik tidak lengkap | bandingkan jumlah baris CSV; ulangi kondisi yang kurang dengan `--overwrite` |
| `RealSR` hanya 30 pasangan | arsip yang dipakai V1, bukan V3 | unduh `RealSR(V3)`, simpan sebagai `--testset RealSR-V3` |

### Memantau run yang di-detach

```bash
modal app list
modal app logs <app-id>
```

### Masuk ke container untuk investigasi

```bash
modal shell modal_train.py::train
```

Memberi shell di image yang sama dengan `/repo` dan `/vol` terpasang. Ini cara
tercepat memeriksa kenapa sebuah impor gagal.

---

## 13. Checklist

- [ ] `modal setup` selesai, `modal volume list` menampilkan `ifga-sr`
- [ ] Fase 1: citra HR ada di `/vol/source_hr`
- [ ] Fase 2: `--limit 8` diperiksa dengan mata, lalu set penuh dibuat
- [ ] Ukuran GT diputuskan (**512** jika ingin `--crop 256` berfungsi)
- [ ] Fase 3: smoke cache lolos, bentuk latent tercetak benar
- [ ] GATE 1b: `roundtrip.png` terlihat wajar
- [ ] Fase 4: cache penuh selesai, jumlah latent == jumlah GT
- [ ] GATE 2 otomatis: `gate2` menampilkan LULUS untuk keempat kriteria
- [ ] GATE 2 smoke test: baris `-> VAL` muncul, checkpoint tertulis, tidak ada `nan`
- [ ] Jumlah parameter `partial` dan `full` dicatat untuk tabel hasil
- [ ] `w_freq` dikalibrasi lewat probe 500 iterasi
- [ ] Fase 6: `partial` selesai (`--detach`)
- [ ] Fase 7: `full` selesai dengan flag identik kecuali `--mode`
- [ ] `config.json` kedua varian hanya beda `mode` dan `out_dir`
- [ ] Kondisi pembanding (`--tag base`) juga dilatih untuk tabel ablasi
- [ ] Fase 8: tiga kondisi inferensi dijalankan
- [ ] GATE 3: `mean abs diff` bukan nol untuk keduanya, dan `partial != full`
- [ ] Fase 9: metrik ketiga kondisi terkumpul, LPIPS dilaporkan bersama PSNR
- [ ] Set uji tersusun di `testsets/` dan diunggah ke `/vol/testsets` (RealSR-V3 = 100 pasangan)
- [ ] Fase 10: 3 set × 3 kondisi diinferensi, `full` pada LR besar memakai L40S
- [ ] Fase 11: 9 CSV metrik per gambar terkumpul dengan jumlah baris yang benar
- [ ] Fase 12: `out/stat_<Set>.md` untuk ketiga set
- [ ] Artefak diambil ke lokal dan diarsipkan
