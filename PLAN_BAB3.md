# Rencana Penyelesaian Bab III: Hasil dan Pembahasan

Rencana ini disusun untuk melengkapi semua yang dijanjikan Bab II proposal
([`docs/draf_D082252020-1793601404.pdf`](docs/draf_D082252020-1793601404.pdf)), lalu
menyusunnya menjadi Bab III. Hasil yang sudah diperoleh tercatat di
[`RESULTS.md`](RESULTS.md).

Legenda: ✅ selesai · ⚠️ sebagian · ❌ belum · 🧑 dikerjakan kamu · 🤖 dikerjakan Claude

---

## Ringkasan checklist

**Posisi sekarang (14 Desember 2026):** Fase 1 selesai. Hasil 1.1 di
`out/overhead_v2.1m40/`, hasil 1.2 di `out/roundtrip_DIV2K/` dan
`out/stat_roundtrip_DIV2K.md`. 2.1 selesai (`out/figures/baseline_vs_paper.md`).

### Fase 0: Keputusan dan kebersihan repo
- [x] 0.1 D1 diputuskan: tambah FRC-64 (`FRC64_AUC`, `FRC64_TOP25`) di samping pita sepertiga
- [x] 0.2 D2 diputuskan: ablasi, latih ulang tanpa LPIPS (tag `v2.1m40nolp`)
- [x] 0.3 `config.json` asli `v2.1m40` sudah di repo (commit `66600cb7`) dan cocok dengan resep v2.1
- [x] 0.4 Kode FRC-64 dan dokumen di-commit dan di-push (commit `6d4d4fe5`)

### Fase 1: Pengukuran yang belum ada (butuh GPU, biaya kecil)
- [x] 1.1 Overhead komputasi: parameter, waktu per citra, VRAM puncak → **3.8**
- [x] 1.2 Round-trip VAE di DIV2K + FRC → **3.2**
- [x] 1.3 Sweep `gain` pada `v2.1m40` di RealSR-V3 (`partial`, gain −0,5/0,5/1,5), selesai 12 Desember 2026; `out/stat_RealSR-V3_gain.md` → **3.7**
- [x] 1.4 (D1 disetujui, kode sudah ada) hitung ulang FRC pada 6 hasil ber-GT yang ada, selesai 10 Desember 2026; uji statistik ImageNet-Test dan RealSR-V3 sudah diulang dengan FRC-64 → **3.4, 3.5**
- [x] 1.5 Ablasi LPIPS (`v2.1m40nolp`, `--w-lpips 0 --select-by loss`, perintah di `MODAL.md` §10e) → **3.3, 3.4**
  - [x] 1.5a Training `partial` dan `full` selesai (10 Desember 2026); `config.json` dan `history.json` belum dicek
  - [x] 1.5b Infer di ImageNet-Test, RealSR-V3, RealSet80 (6 run; `full` RealSR-V3 pakai L40S), selesai 10 Desember 2026
  - [x] 1.5c Metrik (6 run) dan unduh CSV
  - [x] 1.5d Uji statistik 4 kondisi per set (`partial`, `full`, `partial_nolp`, `full_nolp`); `out/stat_<set>.md`, termasuk FRC-64

### Fase 2: Analisis tanpa GPU
- [x] 2.1 Reproduksi baseline: bandingkan dengan tabel paper InvSR → **3.1** (`out/figures/baseline_vs_paper.md`: ImageNet-Test dan RealSet80 cocok sampai digit terakhir; RealSR-V3 PSNR −1,89 dB, SSIM −0,015, LPIPS +0,020, padahal CLIPIQA/MUSIQ dekat; alignment GT dan setelan default sudah diperiksa, penyebab belum diketahui)
- [x] 2.2 Rangkum kalibrasi loss v2–v7 dan kurva training → **3.3** (`out/figures/kalibrasi_runs.md`, `train_v2.1m40.png`)
- [x] 2.3 Kurva FRC per varian per dataset → **3.5** (`out/figures/frc_{ImageNet-Test,RealSR-V3,roundtrip_DIV2K}.png`, 5 kondisi; `full` punya takik periodik di f ≈ 0,25 / 0,5 / 0,75 = periode 8 / 4 px, sama dengan grid latent VAE)
- [x] 2.4 Panel visual crop GT / baseline / parsial / penuh → **3.9** (`out/figures/panel_RealSR-V3.png` dari `--set RealSR-V3`; `out/figures/panel_ImageNet-Test.png` dari `--set ImageNet-Test --lose_min_hp 0.015`, kandidat kalah yang GT-nya hampir datar dilewati karena FRC_HIGH-nya didominasi noise. Kasus kalah ImageNet `00033440`: partial menghaluskan pori kecil sehingga FRC_HIGH turun, tetapi PSNR crop tetap naik 22,27 → 23,03 dB)
- [x] 2.5 Grafik ringkasan (bar Δ per metrik, kurva trade-off gain) → **3.4, 3.7** (`out/figures/delta_<set>.png`, `gain_RealSR-V3.png`)

### Fase 3: Penulisan
- [x] 3.1 Perbarui `RESULTS.md` dengan semua hasil Fase 1–2 (ringkasan 8 poin, FRC-64, kurva FRC dan takik 8 px, reproduksi baseline, ablasi LPIPS, sweep `gain`, overhead, round-trip DIV2K, panel, kalibrasi, batasan baru)
- [x] 3.2 Tulis draf Bab III (subbab 3.1–3.10) → `docs/BAB3.md` (draf pertama, 12 tabel setelah O.1 dan O.2, 10 gambar; poin konfirmasi penulis di komentar awal berkas)
- [x] 3.3 Tulis Bab IV Kesimpulan dan Saran → `docs/BAB4.md` (draf pertama: 5 kesimpulan, 8 saran; diperbarui setelah O.1 dan O.2)
- [x] 3.4 Selaraskan Bab II dengan yang benar-benar dilakukan (loss, GPU, FRC) → daftar revisi `docs/REVISI_BAB2.md`; penerapan ke naskah Word oleh penulis

### Opsional (proposal menyebutnya "apabila sumber daya dan waktu memungkinkan")
- [x] O.1 Rezim 3 dan 5 langkah sampling → **3.4.6** (Tabel 3.8; ImageNet-Test dan RealSR-V3; baseline cocok dengan Tabel 1 paper; PSNR/LPIPS tetap membaik, FRC tinggi berbalik)
- [x] O.2 Seed training kedua untuk mengukur variasi antar-run → **3.4.7** (Tabel 3.9; seed 2026, ImageNet-Test dan RealSR-V3; vonis stabil, besar efek FRC-64 TOP25 peka seed)

---

## Keputusan (sudah diambil)

### D1: Definisi FRC

| | Proposal (Bab II 2.6) | Kode sekarang |
|---|---|---|
| Jumlah cincin | N = 64 | 1 per jari-jari piksel (±256 pada citra 512) |
| Pita analisis | 25% cincin teratas | sepertiga: rendah / menengah / tinggi |

**Saran: tambahkan FRC-64 dengan pita 25% teratas (`FRC64_TOP25`) di samping
metrik yang sudah ada**, lalu hitung ulang dari citra SR yang tersimpan tanpa
infer ulang. Dengan cara itu Bab III memakai definisi proposal, sedangkan pita
sepertiga tetap dapat dipakai di pembahasan.

### D2: LPIPS di fungsi loss

Proposal (Subbab 2.5.2e) menyebut loss piksel ditambah loss frekuensi, padahal
training juga memakai LPIPS-VGG (w 2,0), sementara LPIPS adalah salah satu metrik
utama hipotesis. Ada dua pilihan:

- **(a) Laporkan secara terbuka (disarankan).** Jelaskan di Bab II dan Bab III, lalu
  tekankan bahwa FRC, metrik utama yang lain, tidak dioptimasi secara langsung
  tetapi tetap naik.
- **(b) Latih ulang tanpa LPIPS sebagai ablasi (dipilih).** Buktinya lebih kuat, tetapi
  membutuhkan 2 run training (±2 jam L4 untuk masing-masing) ditambah inferensi
  dan perhitungan metrik ulang.

---

## Rincian tiap tugas

### 0.3: `config.json` asli v2.1m40

Berkas zip `experiments/fga_full_v2.1m40` di git rusak, sehingga konfigurasinya
perlu diambil langsung dari Volume:

```bash
modal volume get ifga-sr /experiments/fga_full_v2.1m40 ./experiments/ --force
```

```bash
modal volume get ifga-sr /experiments/fga_partial_v2.1m40 ./experiments/ --force
```

Cocokkan `config.json` dengan tabel resep di `TRAINING.md` §6.4. Jika berbeda,
perbaiki `TRAINING.md`, `MODAL.md`, dan `RESULTS.md`.

**Status:** selesai. Kedua `config.json` masuk lewat commit `66600cb7` dan seluruh
field-nya cocok dengan resep v2.1; keduanya hanya berbeda pada `mode` dan `out_dir`.
Checkpoint terbaik `partial` ada di step 8.500, sedangkan `full` di step 10.000
(step terakhir), sehingga LPIPS validasi `full` masih turun ketika training berhenti.

### 1.1: Overhead komputasi → 3.8 🤖 kode, 🧑 jalankan

Kode sudah ada: `scripts/overhead.py` dan fungsi Modal `overhead` (`MODAL.md` §10f).
Fungsi itu mengukur besaran berikut untuk `fga_mode` none, partial, dan full:

| Besaran | Cara |
|---|---|
| Parameter FGA | `sum(numel)` dari `inject_fga` |
| GFLOPs | `torch.utils.flop_counter.FlopCounterMode`, selisih terhadap baseline |
| Waktu per citra | `torch.cuda.Event`, 3 pemanasan + 20 ulangan |
| VRAM puncak | `torch.cuda.max_memory_allocated()` |

Ukuran input yang dipakai adalah LR 128 (ImageNet-Test) dan satu citra RealSR-V3.
Ketiga varian diukur pada GPU yang sama, yaitu L40S, karena `full` tidak muat di L4
untuk LR besar. Biayanya diperkirakan < $1.

### 1.2: Round-trip VAE DIV2K → 3.2 🤖 kode, 🧑 jalankan

Kode sudah ada: `scripts/roundtrip_vae.py` dan fungsi Modal `roundtrip` (`MODAL.md`
§10f). Citra dipotong menjadi ubin 512×512, encode sekali, lalu semua kondisi
men-decode latent yang sama.

Sesuai Subbab 2.3.5 proposal, 100 citra HR DIV2K validation di-encode lalu
langsung di-decode oleh VAE tanpa proses difusi, kemudian FRC hasilnya dihitung
terhadap HR asli. Uji ini menunjukkan seberapa banyak frekuensi tinggi yang sudah
hilang di decoder itu sendiri, sebelum FGA dipasang.

Argumennya diperkuat dengan mengulang decode yang sama setelah FGA `partial` dan
`full` dipasang. Jika FRC pita tinggi naik, FGA terbukti memperbaiki decoder secara
langsung. Biayanya diperkirakan < $0,50.

### 1.3: Sweep `gain` → 3.7 🧑

Fungsinya sudah tersedia lewat `infer_testset --gain`. Contoh berikut untuk
`partial` di RealSR-V3; hasil `gain 0` (sama dengan baseline) dan `gain 1` sudah ada:

```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --color-fix wavelet --gain -0.5
```

```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --color-fix wavelet --gain 0.5
```

```bash
modal run --detach modal_train.py::infer_testset --testset RealSR-V3 --fga-mode partial --tag v2.1m40 --color-fix wavelet --gain 1.5
```

Setelah itu jalankan `metrics --testset RealSR-V3` untuk tiap keluaran (nama
persisnya dapat dicek dengan `modal volume ls ifga-sr /out`). Hasilnya berupa kurva
trade-off PSNR dan FRC terhadap CLIPIQA untuk tiap nilai gain, dengan biaya < $1.

### 1.4: FRC-64 (jika D1 disetujui) 🤖 kode, 🧑 jalankan

Claude menambahkan FRC-64 beserta pita 25% teratas ke `cal_metrics_ref.py`. Kamu
lalu menjalankan ulang `metrics --overwrite` untuk 6 hasil yang memiliki GT
(ImageNet-Test dan RealSR-V3, masing-masing 3 varian), kemudian `stat_tests.py`.
Citra SR tidak perlu diinfer ulang.

### 1.5: Ablasi tanpa LPIPS → 3.3, 3.4 🧑

Keputusan D2: `partial` dan `full` dilatih ulang dengan resep v2.1 tanpa LPIPS
(`--w-lpips 0`) dan checkpoint dipilih menurut loss validasi (`--select-by loss`),
dengan tag `v2.1m40nolp`. Seluruh perintahnya, dari training sampai uji statistik,
ada di `MODAL.md` §10e. Syaratnya, `config.json` v2.1m40 (tugas 0.3) sudah dicocokkan
lebih dulu dan kode FRC-64 sudah ada di mesin yang menjalankan Modal.

Biayanya kira-kira 2 run training (±2 jam L4 masing-masing), 6 inferensi, dan 6
perhitungan metrik. Hasilnya dibandingkan dengan baseline dan `v2.1m40` dalam satu
laporan `stat_tests.py` per set.

### 2.1: Reproduksi baseline → 3.1 🧑

Ambil tabel 1 langkah dari paper InvSR (Yue et al., CVPR 2025) untuk ImageNet-Test,
RealSR, dan RealSet80, lalu bandingkan dengan baseline kita di `out/stat_*.md`.
Selisih kecil masih wajar karena versi pustaka, GPU, dan color fix dapat berbeda,
tetapi selisih yang besar perlu dijelaskan sebelum hasil FGA dibahas.

### 2.2: Kalibrasi loss → 3.3 🤖

Claude merangkum run v2 sampai v7 dan probe `w_freq` dari `out/metrics_*.log` dan
`history.json` menjadi tabel "konfigurasi → hasil → alasan dipilih atau ditolak",
ditambah kurva loss dan LPIPS validasi `v2.1m40`. Tugas ini membutuhkan
`history.json` dari tugas 0.3.

### 2.3 sampai 2.5: Grafik dan panel visual → 3.5, 3.7, 3.9 🤖

Claude menulis `scripts/make_figures.py` untuk menghasilkan gambar berikut:

- **Kurva FRC** rata-rata per varian (sumbu x: frekuensi relatif Nyquist), per
  dataset ber-GT.
- **Panel crop**: 4–6 contoh RealSR-V3 dan ImageNet-Test, dipilih otomatis dari
  CSV (selisih FRC tinggi terbesar, plus satu kasus FGA kalah supaya jujur).
- **Bar Δ%** per metrik per dataset, dengan tanda signifikansi.
- **Kurva gain** (setelah 1.3).

Skrip ini membutuhkan citra SR di lokal. Citra RealSR-V3 sudah ada di `out/`,
sedangkan untuk ImageNet-Test cukup diunduh sebagian.

---

## Urutan kerja yang disarankan

```
1.5a training ulang tanpa LPIPS  ◄── posisi sekarang
   │   (paralel: 0.4 commit + push kode FRC-64, wajib sebelum 1.5c)
   │
   ├──► 1.5b–d infer, metrik, uji statistik ablasi ─┐
   ├──► 1.4 FRC-64 pada hasil v2.1m40 ─────────────┤
   ├──► 1.1 overhead ──────────────────────────────┼──► 2.3–2.5 grafik ──► 3.1 RESULTS.md ──► 3.2 Bab III ──► 3.3 Bab IV
   ├──► 1.2 round-trip ────────────────────────────┤
   ├──► 1.3 sweep gain ────────────────────────────┘
   └──► 2.1 baseline vs paper, 2.2 kalibrasi loss (tanpa GPU)
```

Setelah 1.5a selesai, tugas Fase 1 lainnya dapat dijalankan paralel di Modal.
Di luar ablasi, total biaya GPU Fase 1 diperkirakan < $5; ablasi menambah
±4 jam L4 untuk training ditambah infer dan metrik di 3 set.

## Pemetaan ke Bab III

| Subbab | Sumber | Tugas |
|---|---|---|
| 3.1 Reproduksi baseline | paper InvSR vs baseline kita | 2.1 |
| 3.2 Karakterisasi decoder | round-trip DIV2K | 1.2 |
| 3.3 Training dan kalibrasi FGA | config, history, run v2–v7 | 0.3, 2.2 |
| 3.4 Hasil kuantitatif | `RESULTS.md` + FRC-64 | ✅ + 1.4 |
| 3.5 Analisis domain frekuensi | kurva FRC | 1.4, 2.3 |
| 3.6 Ablasi parsial vs penuh | `RESULTS.md` | ✅ |
| 3.7 Pengaruh `gain` | sweep v2.1m40 | 1.3, 2.5 |
| 3.8 Overhead komputasi | fungsi `overhead` | 1.1 |
| 3.9 Hasil kualitatif | panel crop | 2.4 |
| 3.10 Pembahasan | semua di atas | 3.2 |
