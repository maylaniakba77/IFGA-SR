<!--
Draf Bab III. Sumber angka: RESULTS.md dan out/ (commit d9148190 ke atas).
Gambar dirujuk relatif ke folder docs/, jadi tautannya bekerja di GitHub.

Poin yang perlu dikonfirmasi penulis sebelum dipindah ke Word:
1. Wilcoxon signed-rank, koreksi Benjamini-Hochberg, Cohen's dz, dan PyIQA belum ada di
   Daftar Pustaka proposal. Tambahkan rujukannya atau hapus penyebutan nama metodenya.
2. Bab II proposal menyebut GPU T4 (Colab) dan L4 (Modal). Kenyataannya training dan
   inferensi memakai L4 di Modal, sedangkan inferensi `full` pada LR besar dan pengukuran
   overhead memakai L40S. Selaraskan di Bab II (PLAN 3.4).
3. Bab II 2.5.2 e menyebut loss piksel + loss frekuensi. Resep akhir menambahkan LPIPS-VGG
   dan memakai loss frekuensi magnitudo. Subbab 3.3 menjelaskan alasannya; Bab II perlu
   disesuaikan.
4. Bab II 2.7 menyebut uji statistik sebagai opsional. Bab III memakainya untuk semua vonis.
5. Penyebab selisih baseline RealSR-V3 dengan paper (Subbab 3.1) dan penyebab takik periode
   8 piksel pada varian penuh (Subbab 3.5) masih berupa dugaan.
-->

# BAB III HASIL DAN PEMBAHASAN

Bab ini menyajikan hasil penelitian dalam urutan yang sama dengan tahapan pada Bab II.
Subbab 3.1 memastikan bahwa baseline InvSR yang dipakai sudah sesuai dengan paper asli.
Subbab 3.2 mengukur keterbatasan decoder VAE melalui uji round-trip, dan Subbab 3.3
menguraikan pelatihan serta kalibrasi modul FGA. Hasil kuantitatif pada tiga set uji
disajikan pada Subbab 3.4, kemudian dianalisis dari sisi domain frekuensi (Subbab 3.5),
cakupan integrasi (Subbab 3.6), dan parameter `gain` (Subbab 3.7). Subbab 3.8 mengukur
overhead komputasi, Subbab 3.9 menampilkan hasil kualitatif, dan Subbab 3.10 membahas
seluruh temuan terhadap hipotesis penelitian.

Kecuali pada Subbab 3.4.6, seluruh hasil diperoleh pada mode sampling satu langkah
(timestep 200) dengan faktor pembesaran ×4. Varian parsial memasang FGA pada upsampler terakhir decoder (595.876
parameter terlatih), sedangkan varian penuh memasangnya pada ketiga upsampler
(2.377.964 parameter). Pada tabel dan gambar, kedua varian juga ditulis dengan nama
konfigurasinya di kode, yaitu `partial` dan `full`.

## 3.1 Reproduksi Baseline

Sebelum FGA dievaluasi, keluaran baseline InvSR dibandingkan dengan Tabel 2 dan Tabel 3
pada paper InvSR (Yue et al., 2025). Baseline dijalankan dengan kode dan checkpoint resmi
(`noise_predictor_sd_turbo_v5.pth`) tanpa perubahan setelan, yaitu chopping 128 piksel
dengan stride 64, decoder VAE fp16, dan color fix wavelet untuk ImageNet-Test dan
RealSR-V3 sesuai README repositori InvSR. PSNR dan SSIM dihitung pada kanal Y ruang
YCbCr seperti pada paper. Hasilnya tercantum pada Tabel 3.1.

**Tabel 3.1** Perbandingan baseline penelitian ini dengan InvSR-1 pada paper asli

| Set uji | Metrik | Paper | Penelitian ini | Selisih |
|---|---|---:|---:|---:|
| ImageNet-Test | PSNR (dB) | 24,14 | 24,14 | 0,00 |
| | SSIM | 0,6789 | 0,6789 | 0,0000 |
| | LPIPS | 0,2517 | 0,2518 | +0,0001 |
| | CLIPIQA | 0,7093 | 0,7094 | +0,0001 |
| | MUSIQ | 72,2900 | 72,2918 | +0,0018 |
| RealSR-V3 | PSNR (dB) | 24,50 | 22,61 | −1,89 |
| | SSIM | 0,7262 | 0,7114 | −0,0148 |
| | LPIPS | 0,2872 | 0,3067 | +0,0195 |
| | CLIPIQA | 0,6918 | 0,6885 | −0,0033 |
| | MUSIQ | 67,4586 | 68,0342 | +0,5756 |
| RealSet80 | CLIPIQA | 0,7291 | 0,7271 | −0,0020 |
| | MUSIQ | 69,8055 | 69,7983 | −0,0072 |

Pada ImageNet-Test dan RealSet80, baseline mereproduksi angka paper sampai digit terakhir
yang dicetak. Kecocokan LPIPS juga menunjukkan bahwa paper memakai LPIPS dengan backbone
AlexNet, walaupun hal itu tidak disebutkan di dalam paper. LPIPS-VGG baseline pada
ImageNet-Test bernilai 0,3422 dan jelas tidak cocok dengan angka paper.

Pada RealSR-V3, metrik tanpa referensi tetap dekat dengan paper, tetapi metrik berreferensi
lebih rendah, dengan PSNR terpaut 1,89 dB. Tiga kemungkinan penyebab sudah diperiksa.
Sumber datanya sama, yaitu RealSR versi 3 dari repositori `csjcai/RealSR` yang ditunjuk
README InvSR. Setelan inferensinya juga sama dengan default repositori publik. Alignment
GT bukan penyebabnya, karena pencarian pergeseran GT sampai ±6 piksel hanya menaikkan PSNR
rata-rata sebesar 0,03 dB dan 73 dari 100 citra paling cocok tanpa pergeseran. Perbedaan
yang tersisa antara kedua set adalah ukuran masukan: LR ImageNet-Test (128 × 128)
diproses sebagai satu patch, sedangkan LR RealSR-V3 (misalnya 350 × 250) dipecah oleh
mekanisme chopping. Dugaan penelitian ini, angka RealSR pada paper dihasilkan dengan
setelan atau versi kode yang berbeda dari repositori publik, tetapi dugaan itu belum dapat
diuji.

Selisih tersebut tidak memengaruhi kesimpulan penelitian. Baseline dan kedua varian FGA
dijalankan dengan pipeline, data, setelan, dan skrip metrik yang identik, sehingga selisih
di antara keduanya hanya berasal dari FGA. Angka absolut RealSR-V3 pada bab ini memang
tidak dapat dibandingkan langsung dengan paper InvSR, tetapi perbandingan terhadap
baseline tetap sah.

## 3.2 Karakterisasi Decoder VAE

Uji round-trip mengukur kemampuan decoder VAE tanpa pengaruh proses difusi. Sebanyak 100
citra HR DIV2K validation dipotong menjadi 660 ubin berukuran 512 × 512, di-encode oleh
encoder VAE SD-Turbo, lalu langsung di-decode kembali. Laten yang dihasilkan dengan cara
ini merupakan kondisi ideal, sehingga penurunan kualitas yang teramati mencerminkan
keterbatasan decoder itu sendiri. Uji yang sama diulang dengan decoder yang telah
dipasangi FGA, dan hasilnya dirangkum pada Tabel 3.2 serta Gambar 3.1.

**Tabel 3.2** Hasil round-trip VAE pada DIV2K validation (n = 100 citra)

| Decoder | PSNR (dB) | FRC-AUC | FRC rendah | FRC menengah | FRC tinggi | FRC-64 TOP25 |
|---|---:|---:|---:|---:|---:|---:|
| Bawaan (tanpa FGA) | **27,78** | **0,6241** | **0,9229** | **0,5695** | 0,3828 | **0,3637** |
| FGA parsial | 26,29 | 0,6115 | 0,9063 | 0,5480 | **0,3830** ≈ | 0,3629 ≈ |
| FGA penuh | 25,37 | 0,5758 | 0,8974 | 0,4946 | 0,3382 | 0,3293 |
| FGA parsial tanpa LPIPS | 26,27 | 0,5987 | 0,9123 | 0,5407 | 0,3461 | 0,3435 |
| FGA penuh tanpa LPIPS | 25,36 | 0,5654 | 0,8829 | 0,4964 | 0,3198 | 0,3145 |

Keterangan: tanda ≈ berarti tidak berbeda nyata dari decoder bawaan (Wilcoxon, q-BH ≥
0,05). Semua sel lain pada baris FGA berbeda nyata dan lebih buruk.

![Gambar 3.1](../out/figures/frc_roundtrip_DIV2K.png)

**Gambar 3.1** Kurva FRC rata-rata uji round-trip DIV2K (kiri) dan selisihnya terhadap
decoder bawaan (kanan)

Baris pertama Tabel 3.2 mengonfirmasi masalah yang dirumuskan pada Subbab 1.3. Bahkan
dengan laten ideal, decoder bawaan hanya mencapai FRC 0,38 pada pita frekuensi tinggi,
jauh di bawah FRC 0,92 pada pita rendah. Struktur global citra hampir utuh setelah
round-trip, tetapi lebih dari separuh korelasi pada detail halus hilang. Kurva pada
Gambar 3.1 menunjukkan FRC decoder bawaan mulai turun tajam sekitar 0,2 Nyquist dan
mendatar di sekitar 0,35 menjelang Nyquist.

Hasil yang tidak diduga muncul pada baris berikutnya. Tidak ada varian FGA yang
memperbaiki round-trip. Semua varian menurunkan PSNR sebesar 1,5 sampai 2,4 dB, dan
hanya varian parsial yang mempertahankan pita tinggi pada tingkat decoder bawaan.
Kerugian varian parsial terpusat di sekitar 0,35 Nyquist, sedangkan di atas 0,7 Nyquist
kurvanya berimpit dengan decoder bawaan.
Penjelasan yang paling sesuai dengan cara FGA dilatih adalah sebagai berikut. Selama
pelatihan, FGA hanya menerima laten keluaran pipeline InvSR dari citra LR terdegradasi
(Subbab 3.3), sehingga yang dipelajari modul ini adalah koreksi terhadap galat yang khas
pada laten tersebut. Laten hasil encode citra bersih tidak memiliki galat itu, dan koreksi
FGA justru menjadi gangguan. Temuan ini membatasi tafsiran hasil pada subbab-subbab
berikutnya: perbaikan yang diberikan FGA bergantung pada pasangan modul tersebut dengan
laten InvSR, dan tidak berarti decoder VAE menjadi lebih baik secara umum.

## 3.3 Pelatihan dan Kalibrasi FGA

### 3.3.1 Konfigurasi Pelatihan

Seluruh backbone InvSR dibekukan, sehingga laten untuk setiap citra LR tidak berubah
selama pelatihan. Laten tersebut di-cache satu kali, lalu FGA dilatih untuk memetakan
laten ke citra HR melalui decoder. Data latih terdiri atas 20.000 citra LSDIR dan 20.000
citra FFHQ, masing-masing dengan satu undian degradasi Real-ESRGAN yang dibangkitkan oleh
kode degradasi InvSR. Sebanyak 20 scene dipisahkan sebagai data validasi. Konfigurasi
akhirnya tercantum pada Tabel 3.3.

**Tabel 3.3** Konfigurasi pelatihan FGA (resep v2.1, tag `v2.1m40`)

| Komponen | Nilai |
|---|---|
| Fungsi kerugian | 0,1 · L1 + 2,0 · L_freq (magnitudo FFT, di atas 0,5 Nyquist) + 2,0 · LPIPS-VGG |
| Iterasi | 10.000 |
| Ukuran crop dan batch | 256 × 256, batch efektif 4 (1 × akumulasi 4) |
| Optimizer | AdamW, lr 1 × 10⁻⁴, weight decay 0,01, warmup 500 iterasi, cosine decay |
| Presisi | bf16 mixed precision, bobot dan loss dalam float32 |
| Pemilihan checkpoint | LPIPS validasi terendah (parsial: iterasi 8.500; penuh: iterasi 10.000) |
| Seed | 123456 (run ulang dengan seed 2026 pada Subbab 3.4.7) |
| GPU | NVIDIA L4 24 GB (Modal) |

Fungsi kerugian ini berbeda dari rancangan awal pada Subbab 2.5.2, yang hanya memuat
kerugian piksel dan kerugian frekuensi. Dua perubahan dilakukan berdasarkan kalibrasi
pada Subbab 3.3.2. Pertama, kerugian frekuensi diubah dari selisih spektrum kompleks
menjadi selisih magnitudo spektrum di atas 0,5 Nyquist. Selisih spektrum kompleks peka
terhadap fase, sehingga menurut teorema Parseval nilainya setara dengan kerugian piksel
dan justru menguntungkan keluaran yang kabur ketika detail tidak sejajar piksel demi
piksel. Kerugian magnitudo membuang fase, sehingga nilainya naik ketika energi pita tinggi
keluaran lebih kecil daripada energi pita tinggi GT. Kedua, LPIPS-VGG ditambahkan sebagai
kerugian perseptual dan dipakai untuk memilih checkpoint, karena pemilihan berdasarkan
PSNR cenderung memilih checkpoint yang paling halus.

![Gambar 3.2](../out/figures/train_v2.1m40.png)

**Gambar 3.2** Kurva pelatihan keempat varian: komponen kerugian latih 0,1 · L1 +
2 · L_freq (rata-rata bergerak 20 catatan), serta PSNR, LPIPS-VGG, dan rasio energi
Laplacian pada data validasi. LPIPS validasi tidak tercatat pada varian tanpa LPIPS

Gambar 3.2 menunjukkan bahwa keempat varian berlatih tanpa divergensi. Kerugian latih
berfluktuasi karena batch efektifnya kecil, tetapi metrik validasi bergerak stabil. LPIPS
validasi varian parsial melandai setelah sekitar iterasi 7.500 dan mencapai titik
terendah pada iterasi 8.500, sedangkan LPIPS varian penuh masih turun sampai iterasi
terakhir. Varian penuh dengan demikian mungkin masih dapat membaik jika dilatih lebih
lama. Pada run ulang dengan seed kedua (Subbab 3.4.7), LPIPS validasi varian penuh sudah
mendatar di 0,2635 pada iterasi 9.500 dan 10.000, sehingga dugaan ini belum dapat
dipastikan. Varian tanpa LPIPS mencapai PSNR validasi lebih tinggi dan rasio energi Laplacian
lebih rendah, yang menandakan keluaran lebih halus (Subbab 3.4.5).

### 3.3.2 Kalibrasi Resep

Resep pada Tabel 3.3 dipilih setelah serangkaian run kalibrasi yang dirangkum di
`out/figures/kalibrasi_runs.md`. Angka validasi antarrun hanya dapat dibandingkan jika set
validasinya sama, sehingga kalibrasi dibaca per kelompok data.

Pada kelompok awal yang memakai data DIV2K, konfigurasi bawaan skrip (kerugian frekuensi
kompleks dan pemilihan checkpoint menurut PSNR) menghasilkan kemiripan spektrum terendah
(0,415). Penggantian ke kerugian magnitudo bersama LPIPS menaikkan kemiripan spektrum ke
0,49 sampai 0,50. Pada kelompok data campuran LSDIR dan FFHQ, resep v2.1 dibandingkan
dengan tiga arah lain. Varian v4, v5, dan v7 menambahkan kerugian ketajaman Laplacian dan
GAN, lalu memilih checkpoint menurut ketajaman. Keluarannya menjadi jauh lebih tajam
daripada GT (rasio energi Laplacian 1,41 sampai 2,83, sedangkan GT bernilai 1), tetapi
LPIPS validasinya memburuk dari 0,267 menjadi 0,315 sampai 0,369 untuk varian parsial.
Varian v6 menambahkan kerugian kroma dan rentang nilai pada v2.1, dan LPIPS-nya tidak
berbeda berarti dari v2.1 (0,2687 lawan 0,2674). Karena tidak ada tambahan yang
memperbaiki LPIPS, resep v2.1 dipertahankan dan dilatih ulang pada data yang lebih besar
(40.000 citra), menghasilkan model `v2.1m40` yang dievaluasi pada bab ini.

Rasio energi Laplacian `v2.1m40` pada validasi sekitar 0,55, artinya keluaran FGA masih
lebih halus daripada GT. Kalibrasi menunjukkan bahwa mendorong rasio itu ke atas dengan
kerugian ketajaman atau GAN selalu dibayar dengan LPIPS yang lebih buruk, sehingga
penelitian ini memprioritaskan fidelitas persepsi terhadap GT.

## 3.4 Hasil Kuantitatif

### 3.4.1 Prosedur Analisis

Setiap metrik dihitung per citra, lalu setiap varian dibandingkan dengan baseline pada
daftar citra yang identik. Uji utamanya adalah uji Wilcoxon signed-rank dua sisi. Koreksi
uji ganda Benjamini-Hochberg (q-BH) dipakai untuk vonis, dihitung atas seluruh uji dalam
satu set, sedangkan koreksi Bonferroni dilaporkan sebagai pembanding yang lebih ketat.
Besar efek dinyatakan dengan Cohen's dz (sekitar 0,2 kecil, 0,5 sedang, 0,8 besar) dan
win rate, yaitu persentase citra yang membaik. Laporan lengkap, termasuk interval
kepercayaan 95%, tersimpan di `out/stat_<set>.md`.

Metrik utama untuk menjawab hipotesis adalah FRC dan LPIPS (Subbab 2.6). FRC dilaporkan
dalam dua bentuk. FRC-64 mengikuti protokol Choi et al. (2025), dengan 64 cincin yang
masing-masing memuat jumlah titik frekuensi yang kurang lebih sama. FRC-64 TOP25 adalah
rata-rata 16 cincin terluar, yang mencakup kira-kira 0,87 sampai 1,0 Nyquist. FRC pita
memakai satu cincin per piksel jari-jari dan merata-ratakannya per sepertiga rentang
frekuensi, sehingga pita tinggi mencakup 0,67 sampai 1,0 Nyquist. LPIPS dilaporkan dengan
backbone VGG dan AlexNet.

### 3.4.2 ImageNet-Test

**Tabel 3.4** Hasil pada ImageNet-Test (n = 3.000). Setiap sel memuat rata-rata dan Δ%
terhadap baseline; kolom dz · win memuat ukuran efek dan win rate

| Metrik | Baseline | Parsial | dz · win | Penuh | dz · win |
|---|---:|---:|---|---:|---|
| PSNR ↑ | 24,14 | 25,40 · +5,2% | 1,95 · 99% | **25,45** · +5,4% | 1,70 · 97% |
| SSIM ↑ | 0,6789 | 0,7083 · +4,3% | 1,50 · 96% | **0,7127** · +5,0% | 1,50 · 97% |
| LPIPS-VGG ↓ | 0,3422 | 0,3273 · −4,3% | −1,26 · 93% | **0,3233** · −5,5% | −1,39 · 93% |
| LPIPS-ALEX ↓ | 0,2518 | **0,2383** · −5,4% | −0,64 · 75% | 0,2404 · −4,5% | −0,41 · 69% |
| FRC-64 AUC ↑ | 0,2379 | **0,2577** · +8,3% | 0,68 · 79% | 0,2554 · +7,4% | 0,56 · 76% |
| FRC-64 TOP25 ↑ | 0,2217 | **0,2310** · +4,2% | 0,18 · 61% | 0,2185 · −1,5% ≈ | −0,05 · 53% |
| FRC-AUC ↑ | 0,3749 | 0,3932 · +4,9% | 0,87 · 86% | **0,3946** · +5,3% | 0,89 · 88% |
| FRC rendah ↑ | 0,7518 | 0,7629 · +1,5% | 1,20 · 92% | **0,7701** · +2,4% | 1,62 · 98% |
| FRC menengah ↑ | 0,1869 | 0,2125 · +13,7% | 1,02 · 89% | **0,2190** · +17,2% | 1,04 · 89% |
| FRC tinggi ↑ | 0,1881 | **0,2064** · +9,7% | 0,44 · 71% | 0,1970 · +4,7% | 0,19 · 63% |
| CLIPIQA ↑ | **0,7094** | 0,6434 · −9,3% | −1,08 · 11% | 0,6598 · −7,0% | −0,71 · 21% |
| MUSIQ ↑ | 72,29 | **72,39** · +0,1% | 0,06 · 56% | 71,44 · −1,2% | −0,44 · 30% |

Keterangan: ≈ tidak berbeda nyata (q-BH 0,85). Semua selisih lain signifikan dengan
q-BH < 0,0001.

Pada ImageNet-Test, kedua varian memperbaiki semua metrik berreferensi dengan efek besar.
PSNR naik sekitar 1,3 dB dan LPIPS-VGG turun 4 sampai 6%, dengan win rate di atas 90%.
Pada pita frekuensi tertinggi (FRC-64 TOP25), hanya varian parsial yang membaik, dan
efeknya kecil (dz 0,18). Ketika pelatihan diulang dengan seed lain, efek ini mengecil
menjadi +0,9% dengan dz 0,04 (Subbab 3.4.7). Karena n = 3.000, efek yang sangat kecil pun lolos uji
signifikansi, misalnya kenaikan MUSIQ varian parsial sebesar 0,1% dengan dz 0,06. Besar
perubahan pada set ini karena itu dibaca dari dz dan Δ, sedangkan nilai p hanya
menunjukkan bahwa arahnya bukan kebetulan.

### 3.4.3 RealSR-V3

**Tabel 3.5** Hasil pada RealSR-V3 (n = 100)

| Metrik | Baseline | Parsial | dz · win | Penuh | dz · win |
|---|---:|---:|---|---:|---|
| PSNR ↑ | 22,61 | **23,10** · +2,2% | 1,46 · 97% | 22,82 · +1,0% | 0,63 · 79% |
| SSIM ↑ | 0,7114 | **0,7306** · +2,7% | 1,59 · 97% | 0,7291 · +2,5% | 1,42 · 94% |
| LPIPS-VGG ↓ | 0,4056 | 0,3931 · −3,1% | −1,35 · 94% | **0,3912** · −3,5% | −1,40 · 94% |
| LPIPS-ALEX ↓ | 0,3067 | **0,3010** · −1,9% | −0,38 · 69% | 0,3063 · −0,2% ≈ | −0,03 · 52% |
| FRC-64 AUC ↑ | 0,2244 | **0,2386** · +6,3% | 0,89 · 86% | 0,2371 · +5,6% | 0,67 · 82% |
| FRC-64 TOP25 ↑ | 0,1609 | **0,1708** · +6,1% | 0,30 · 74% | 0,1592 · −1,1% ≈ | −0,04 · 59% |
| FRC-AUC ↑ | 0,3717 | 0,3843 · +3,4% | 1,12 · 89% | **0,3854** · +3,7% | 1,03 · 86% |
| FRC rendah ↑ | 0,7572 | 0,7636 · +0,9% | 1,16 · 89% | **0,7679** · +1,4% | 1,46 · 94% |
| FRC menengah ↑ | 0,2151 | 0,2321 · +7,9% | 1,31 · 87% | **0,2372** · +10,3% | 1,35 · 92% |
| FRC tinggi ↑ | 0,1449 | **0,1590** · +9,7% | 0,61 · 81% | 0,1529 · +5,5% | 0,28 · 73% |
| CLIPIQA ↑ | **0,6885** | 0,6538 · −5,0% | −1,01 · 13% | 0,6631 · −3,7% | −0,54 · 29% |
| MUSIQ ↑ | 68,03 | **69,49** · +2,1% | 0,49 · 80% | 68,92 · +1,3%¹ | 0,27 · 62% |

Keterangan: ≈ tidak berbeda nyata (LPIPS-ALEX penuh q-BH 0,45; FRC-64 TOP25 penuh q-BH
0,18). ¹ Signifikan menurut BH (q 0,010) tetapi tidak menurut Bonferroni.

RealSR-V3 berisi pasangan foto kamera nyata, dan degradasinya tidak pernah dilihat FGA
selama pelatihan. Seluruh metrik berreferensi tetap membaik, dengan win rate PSNR, SSIM,
dan LPIPS-VGG antara 79 dan 97%. Besarnya memang lebih kecil daripada ImageNet-Test
(PSNR varian parsial +0,49 dB lawan +1,26 dB), dan penurunan ini wajar untuk data di luar
distribusi pelatihan. Pada set ini, varian parsial lebih unggul daripada varian penuh di
hampir semua metrik berreferensi, dan sekali lagi hanya varian parsial yang memperbaiki
FRC-64 TOP25. Perbaikan ini tetap ada pada seed kedua, walaupun turun menjadi +4,9%
(Subbab 3.4.7).

### 3.4.4 RealSet80

**Tabel 3.6** Hasil pada RealSet80 (n = 80, tanpa GT)

| Metrik | Baseline | Parsial | dz · win | Penuh | dz · win |
|---|---:|---:|---|---:|---|
| CLIPIQA ↑ | **0,7271** | 0,6879 · −5,4% | −0,98 · 12% | 0,7055 · −3,0% | −0,50 · 29% |
| MUSIQ ↑ | 69,80 | **69,91** · +0,2% ≈ | 0,07 · 57% | 69,43 · −0,5%¹ | −0,21 · 35% |
| MANIQA ↑ | **0,4656** | 0,4443 · −4,6% | −0,56 · 28% | 0,4580 · −1,6% ≈ | −0,16 · 36% |

Keterangan: ≈ tidak berbeda nyata. ¹ Signifikan menurut BH (q 0,028) tetapi tidak
menurut Bonferroni; efeknya kecil.

RealSet80 tidak memiliki GT, sehingga keuntungan fidelitas tidak dapat diukur dan hanya
sisi persepsi yang terlihat. CLIPIQA turun pada kedua varian, MANIQA turun pada varian
parsial, dan MUSIQ tidak berubah atau sedikit turun. Tidak ada metrik tanpa referensi yang
membaik secara signifikan pada set ini.

![Gambar 3.3](../out/figures/delta_ImageNet-Test.png)

**Gambar 3.3** Δ% terhadap baseline pada ImageNet-Test untuk keempat varian FGA. Batang
pucat menandai selisih yang tidak berbeda nyata (q-BH ≥ 0,05); tanda LPIPS dibalik
sehingga batang ke kanan selalu berarti lebih baik

![Gambar 3.4](../out/figures/delta_RealSR-V3.png)

**Gambar 3.4** Δ% terhadap baseline pada RealSR-V3

![Gambar 3.5](../out/figures/delta_RealSet80.png)

**Gambar 3.5** Δ% terhadap baseline pada RealSet80

### 3.4.5 Ablasi Komponen LPIPS

LPIPS dipakai sekaligus sebagai kerugian pelatihan, kriteria pemilihan checkpoint, dan
metrik utama evaluasi. Untuk memastikan perbaikan LPIPS bukan sekadar akibat FGA
dioptimalkan langsung terhadap metrik tersebut, kedua varian dilatih ulang tanpa LPIPS
(bobot LPIPS 0, checkpoint dipilih menurut kerugian total). Komponen lain identik dengan
Tabel 3.3. Perlu dicatat bahwa dua setelan berubah sekaligus, yaitu fungsi kerugian dan
kriteria pemilihan checkpoint. Hasilnya tercantum pada Tabel 3.7.

**Tabel 3.7** Δ terhadap baseline untuk varian dengan dan tanpa LPIPS

| Set | Metrik | Parsial | Parsial tanpa LPIPS | Penuh | Penuh tanpa LPIPS |
|---|---|---:|---:|---:|---:|
| ImageNet-Test | PSNR | +1,26 dB | **+1,79 dB** | +1,31 dB | **+2,10 dB** |
| | LPIPS-VGG | **−4,3%** | +3,5% | **−5,5%** | +8,9% |
| | LPIPS-ALEX | **−5,4%** | +3,9% | −4,5% | +26,3% |
| | FRC-64 TOP25 | +4,2% | **+10,9%** | −1,5% ≈ | +3,6% |
| | CLIPIQA | −9,3% | −8,7% | −7,0% | −15,9% |
| RealSR-V3 | PSNR | +0,49 dB | **+0,79 dB** | +0,22 dB | +0,78 dB |
| | LPIPS-VGG | −3,1% | +4,4% | **−3,5%** | +6,2% |
| | LPIPS-ALEX | **−1,9%** | +6,3% | −0,2% ≈ | +17,3% |
| | FRC-64 TOP25 | **+6,1%** | +6,1% | −1,1% ≈ | +1,3%¹ |
| | CLIPIQA | −5,0% | −4,8% | −3,7% | −10,4% |

Keterangan: ≈ tidak berbeda nyata. ¹ Signifikan menurut BH (q 0,045) tetapi tidak menurut
Bonferroni. Pada LPIPS, nilai positif berarti lebih buruk.

Tanpa LPIPS, FGA mengejar fidelitas piksel. PSNR naik lebih jauh (sampai +2,10 dB pada
ImageNet-Test) dan FRC-64 TOP25 varian parsial naik sampai +10,9%, tetapi LPIPS memburuk
secara signifikan di kedua set, dengan win rate LPIPS-VGG hanya 3 sampai 22%. Kerugian
paling besar terjadi pada varian penuh tanpa LPIPS, yang menaikkan LPIPS-ALEX 26% di
ImageNet-Test dan menurunkan CLIPIQA hampir 16%. Pada RealSet80, kedua varian tanpa LPIPS
juga menurunkan CLIPIQA dan MUSIQ secara signifikan.

Hasil ablasi ini menunjukkan bahwa perbaikan LPIPS pada `v2.1m40` memang bergantung pada
kerugian LPIPS, tetapi kerugian itu tidak sekadar "mengajari" model untuk lolos metrik.
Tanpa LPIPS, FGA menghasilkan keluaran yang lebih halus: lebih dekat ke GT menurut
ukuran piksel, tetapi lebih jauh menurut ukuran persepsi. Komponen LPIPS menahan FGA dari
kecenderungan itu, sehingga perbaikan fidelitas `v2.1m40` tidak dibayar dengan keluaran
yang lebih kabur.

### 3.4.6 Sampling Tiga dan Lima Langkah

Subbab 2.7 menyebut sampling tiga dan lima langkah sebagai analisis opsional. Kedua mode
dijalankan dengan timestep bawaan InvSR, yaitu {200, 100, 50} untuk tiga langkah dan
{250, 200, 150, 100, 50} untuk lima langkah, pada ImageNet-Test dan RealSR-V3. Checkpoint
FGA yang dipakai sama dengan Subbab 3.4.2, padahal laten pelatihannya berasal dari sampling
satu langkah. Pengujian ini dengan demikian juga mengukur seberapa jauh FGA bertahan di
luar rezim pelatihannya.

Baseline lebih dulu dicocokkan dengan Tabel 1 paper InvSR. PSNR baseline pada ImageNet-Test
adalah 23,41 dB untuk tiga langkah dan 22,70 dB untuk lima langkah, sama dengan angka paper
sampai digit yang dicetak. Pipeline multi-langkah penelitian ini dengan demikian setara
dengan pipeline paper. Selisih FGA terhadap baseline tercantum pada Tabel 3.8.

**Tabel 3.8** Δ terhadap baseline pada 1, 3, dan 5 langkah sampling

| Set | Varian | Langkah | PSNR | LPIPS-VGG | LPIPS-ALEX | FRC pita tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-Test | Parsial | 1 | +1,26 dB | −4,3% | −5,4% | **+9,7%** | **+4,2%** | −9,3% | +0,1% |
| | | 3 | +1,45 dB | −4,3% | −8,0% | −5,5% ✗ | −12,5% ✗ | −7,9% | +1,7% |
| | | 5 | +1,45 dB | −4,9% | −10,1% | −15,4% ✗ | −22,4% ✗ | −7,2% | +2,8% |
| | Penuh | 1 | +1,31 dB | −5,5% | −4,5% | **+4,7%** | −1,5% ≈ | −7,0% | −1,2% ✗ |
| | | 3 | +1,77 dB | −6,3% | −8,6% | −10,3% ✗ | −17,1% ✗ | −4,9% | +0,2% ≈ |
| | | 5 | **+1,94 dB** | **−7,3%** | **−12,0%** | −20,1% ✗ | −25,9% ✗ | −2,7% | +1,7% |
| RealSR-V3 | Parsial | 1 | +0,49 dB | −3,1% | −1,9% | **+9,7%** | **+6,1%** | −5,0% | +2,1% |
| | | 3 | **+0,60 dB** | −3,3% | −1,9% | +3,0% | −3,5% ≈ | −4,0% | +2,8% |
| | | 5 | **+0,60 dB** | −3,8% | **−3,5%** | −6,1% ≈ | −14,6% ✗ | −3,3% | +3,3% |
| | Penuh | 1 | +0,22 dB | −3,5% | −0,2% ≈ | +5,5% | −1,1% ≈ | −3,7% | +1,3% |
| | | 3 | +0,45 dB | −4,2% | +0,2% ≈ | −1,6% ≈ | −11,5% ✗ | −0,9% ≈ | +2,6% |
| | | 5 | +0,59 dB | **−5,2%** | −1,8% | −11,5% ✗ | −22,8% ✗ | +1,6% ≈ | **+4,4%** |

Keterangan: semua sel signifikan menurut q-BH < 0,05 kecuali yang bertanda ≈. Tanda ✗
menandai perubahan signifikan ke arah yang lebih buruk pada metrik yang semula membaik di
satu langkah. Pada LPIPS, nilai negatif berarti lebih baik. Keluarga uji BH pada satu
langkah mencakup varian tanpa LPIPS (Subbab 3.4.5), sedangkan pada tiga dan lima langkah
hanya mencakup varian parsial dan penuh. Sumber: `out/stat_<Set>_s3.md` dan
`out/stat_<Set>_s5.md`.

Tabel 3.8 memisahkan dua kelompok metrik yang bergerak ke arah berlawanan ketika jumlah
langkah bertambah. Kelompok pertama adalah PSNR, SSIM, dan LPIPS. Perbaikan FGA pada
kelompok ini bertahan, bahkan membesar. Pada ImageNet-Test, baseline kehilangan sekitar
0,7 dB setiap kali langkah ditambah, sedangkan keluaran FGA kehilangan lebih sedikit,
sehingga selisih PSNR varian penuh naik dari +1,31 dB menjadi +1,94 dB. LPIPS-ALEX varian
penuh membaik dari −4,5% menjadi −12,0% pada set yang sama. MUSIQ juga ikut naik, dan
penurunan CLIPIQA mengecil sampai tidak berbeda nyata pada varian penuh di RealSR-V3.

Kelompok kedua adalah FRC pita tinggi dan FRC-64 TOP25, yang berbalik arah. Keunggulan
FGA pada satu langkah berubah menjadi kekalahan yang signifikan pada lima langkah, dengan
win rate FRC-64 TOP25 hanya 12 sampai 15% pada ImageNet-Test. Penyebabnya terlihat pada
nilai absolut. FRC pita tinggi baseline pada ImageNet-Test naik dari 0,188 (satu langkah)
ke 0,214 dan 0,236, sedangkan nilai varian parsial bertahan di 0,206, 0,202, dan 0,200.
FRC-64 TOP25 baseline juga naik dari 0,222 ke 0,284, sementara varian parsial tetap di
kisaran 0,22. Langkah tambahan membuat baseline menghasilkan detail frekuensi tinggi yang
lebih berkorelasi dengan GT, dan FGA tidak ikut naik.

Dugaan penelitian ini, FGA belajar mengoreksi laten satu langkah dan membawa keluaran ke
tingkat detail frekuensi tinggi yang ia pelajari dari rezim itu. Pada laten multi-langkah
yang sudah lebih kaya detail, koreksi yang sama justru meredam sebagian detail yang benar.
Dugaan ini belum diuji, misalnya dengan melatih FGA pada laten tiga langkah. Hasil tabel ini
membatasi klaim perbaikan frekuensi tinggi pada rezim satu langkah, yaitu rezim tempat FGA
dilatih dan rezim utama InvSR.

### 3.4.7 Variasi Antar-Seed Pelatihan

Setiap varian pada Subbab 3.4.2 sampai 3.4.6 berasal dari satu run pelatihan dengan seed
123456. Uji Wilcoxon pada subbab-subbab itu hanya mencakup variasi antarcitra, sehingga
belum terlihat apakah selisih yang dilaporkan tetap muncul jika pelatihan diulang. Kedua
varian karena itu dilatih sekali lagi dengan seed 2026. Konfigurasi run kedua sama dengan
Tabel 3.3 kecuali seed dan folder keluaran. Kedua puluh scene validasinya juga sama, karena
scene itu dipilih berdasarkan nama, bukan seed. Checkpoint terbaik menurut LPIPS validasi
jatuh pada iterasi yang berdekatan, yaitu 8.500 dan 10.000 untuk varian parsial serta
10.000 dan 9.500 untuk varian penuh. LPIPS validasinya baru berbeda di digit keempat
(0,2750 dan 0,2760 untuk varian parsial, 0,2634 dan 0,2635 untuk varian penuh). Kedua run
dievaluasi dengan sampling satu langkah pada ImageNet-Test dan RealSR-V3, dan hasilnya
tercantum pada Tabel 3.9.

**Tabel 3.9** Δ terhadap baseline untuk dua seed pelatihan, sampling satu langkah

| Set | Varian | Seed | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC pita tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet-Test | Parsial | 1 | +1,26 dB | +0,029 | −4,3% | −5,4% | +9,7% | +4,2% | −9,3% | +0,1% |
| | | 2 | +1,26 dB | +0,029 | −4,2% | −5,3% | +7,0% | +0,9% | −7,9% | +0,3% |
| | Penuh | 1 | +1,31 dB | +0,034 | −5,5% | −4,5% | +4,7% | −1,5% ≈ | −7,0% | −1,2% |
| | | 2 | +1,43 dB | +0,036 | −5,6% | −4,7% | +6,2% | −0,1%¹ | −7,7% | −1,2% |
| RealSR-V3 | Parsial | 1 | +0,49 dB | +0,019 | −3,1% | −1,9% | +9,7% | +6,1% | −5,0% | +2,1% |
| | | 2 | +0,50 dB | +0,020 | −3,0% | −1,8% | +8,8% | +4,9% | −3,7% | +1,9% |
| | Penuh | 1 | +0,22 dB | +0,018 | −3,5% | −0,2% ≈ | +5,5% | −1,1% ≈ | −3,7% | +1,3% |
| | | 2 | +0,29 dB | +0,020 | −3,7% | −0,4% ≈ | +7,5% | +0,0%² | −3,8% | +1,1% ≈ |

Keterangan: seed 1 adalah 123456 (Tabel 3.4 dan 3.5), seed 2 adalah 2026. Semua sel
signifikan menurut q-BH < 0,05 kecuali yang bertanda ≈. Keluarga uji BH memuat keempat run
pada set yang sama (m = 48). ¹ Signifikan lebih buruk (q-BH 0,011) dengan dz 0,00.
² Signifikan lebih baik (q-BH 0,045) dengan dz 0,00. Sumber: `out/stat_<Set>_seed.md`.

Vonis terhadap baseline hampir seluruhnya sama pada kedua seed. PSNR, SSIM, LPIPS-VGG, dan
FRC pita tinggi membaik secara signifikan pada keempat run di kedua set, sedangkan CLIPIQA
turun pada keempat run itu. LPIPS-ALEX varian penuh di RealSR-V3 tetap tidak berbeda nyata
pada kedua seed. Di luar FRC-64 TOP25, vonis hanya berubah pada MUSIQ varian penuh di
RealSR-V3, yang signifikan pada seed pertama (+1,3%) dan tidak berbeda nyata pada seed
kedua (+1,1%).

Besar selisih antar-seed juga diuji langsung dengan membandingkan run seed kedua terhadap
run seed pertama secara berpasangan (`out/stat_<Set>_<varian>_seed2vs1.md`). Pada
ImageNet-Test hampir semua selisih itu signifikan karena n = 3.000, sehingga ukurannya
lebih bermakna jika dibandingkan dengan efek FGA. Untuk PSNR, SSIM, dan kedua LPIPS,
selisih antar-seed pada ImageNet-Test paling besar 9% dari efek FGA. Pada RealSR-V3
selisih itu di bawah 15%, kecuali PSNR varian penuh (31%, yaitu +0,22 dB lawan +0,29 dB)
dan LPIPS-ALEX varian penuh yang efeknya sendiri tidak berbeda nyata. Selisih antar-seed
FRC pita tinggi lebih besar, yaitu 9 sampai 35% dari efeknya. Arah perbaikan FRC pita
tinggi dengan demikian stabil, tetapi besarnya lebih tepat dibaca sebagai kisaran,
misalnya +7,0 sampai +9,7% untuk varian parsial pada ImageNet-Test.

FRC-64 TOP25 adalah metrik yang paling peka terhadap seed. Pada varian parsial, arah
perbaikannya sama pada kedua seed, tetapi besarnya turun dari +4,2% menjadi +0,9% pada
ImageNet-Test (dz 0,18 menjadi 0,04) dan dari +6,1% menjadi +4,9% pada RealSR-V3. Pada
varian penuh, Δ kedua seed berada di sekitar nol. Vonis seed kedua memang berbeda dari
seed pertama, yaitu lebih buruk pada ImageNet-Test dan lebih baik pada RealSR-V3, tetapi
dz keduanya 0,00. Perbedaan vonis itu muncul karena Wilcoxon menangkap pergeseran kecil
pada median selisih, bukan karena efeknya berarti. Perbaikan FRC-64 TOP25 oleh varian
parsial karena itu bertahan dari sisi arah, sedangkan besarnya bergantung pada run
pelatihan.

Urutan kedua varian juga sebagian besar stabil. Varian parsial unggul pada FRC pita
tinggi, FRC-64 TOP25, LPIPS-ALEX, dan MUSIQ di kedua set pada kedua seed, sedangkan varian
penuh unggul pada LPIPS-VGG, FRC-AUC, serta FRC pita rendah dan menengah. Urutan FRC-64 AUC
pada kedua set, serta SSIM dan CLIPIQA pada RealSR-V3, bergantian antar-seed.

## 3.5 Analisis Domain Frekuensi

Tabel 3.4 dan 3.5 menunjukkan pola yang sama pada kedua set ber-GT. Kenaikan FRC terbesar
terjadi pada pita menengah (+8 sampai +17%) dan pita tinggi (+5 sampai +10%), sedangkan
pita rendah hanya naik 1 sampai 2%. Pola ini sesuai dengan rancangan modul. FGA bekerja
di dalam upsampler, tempat detail halus seharusnya direkonstruksi, sementara struktur
global citra sudah dibawa oleh jalur bawaan decoder. Gambar 3.6 dan 3.7 menampilkan bentuk
kenaikan itu di sepanjang spektrum.

![Gambar 3.6](../out/figures/frc_ImageNet-Test.png)

**Gambar 3.6** Kurva FRC rata-rata pada ImageNet-Test (kiri) dan selisihnya terhadap
baseline (kanan). Garis titik-titik menandai batas pita rendah, menengah, dan tinggi

![Gambar 3.7](../out/figures/frc_RealSR-V3.png)

**Gambar 3.7** Kurva FRC rata-rata pada RealSR-V3 (kiri) dan selisihnya terhadap
baseline (kanan)

Keempat varian FGA berada di atas baseline hampir di sepanjang spektrum. Selisihnya tumbuh
perlahan dari frekuensi rendah, memuncak di pita menengah (sekitar 0,35 sampai 0,6
Nyquist), lalu mengecil menuju Nyquist. Ada dua perbedaan antarvarian yang penting.

Pertama, varian parsial paling stabil di ujung atas spektrum dan tetap di atas baseline
sampai f ≈ 1. Varian penuh turun ke bawah baseline di atas sekitar 0,9 Nyquist pada
ImageNet-Test, dan inilah sebabnya FRC-64 TOP25 varian penuh tidak berbeda nyata dari
baseline walaupun FRC pita tingginya membaik. Kedua bentuk FRC dengan demikian saling
melengkapi: FRC pita tinggi mencakup 0,67 sampai 1,0 Nyquist dan masih menangkap kenaikan
di bagian bawah pita itu, sedangkan FRC-64 TOP25 hanya mengukur bagian paling dekat
Nyquist.

Kedua, kurva varian penuh memiliki takik sempit, terutama di f ≈ 0,25, 0,5, dan 0,75
Nyquist, ditambah satu takik di 0,35 yang tidak mengikuti pola tersebut. Ketiga posisi
utama adalah harmonik periode 8 piksel. Periode ini sama dengan faktor turun-sampel laten
VAE, dan takik yang sama muncul pada ImageNet-Test, RealSR-V3, maupun round-trip DIV2K
(Gambar 3.1). Varian parsial tidak memiliki takik ini. Dugaan penelitian ini, FGA pada
upsampler awal, yang bekerja pada resolusi 64 dan 128 piksel, menyisipkan pola berkala yang
sejajar dengan grid laten. Dugaan ini belum diuji secara langsung, misalnya dengan
menganalisis spektrum selisih keluaran varian penuh dan baseline.

Kurva varian tanpa LPIPS memberi kenaikan terbesar di pita menengah, sekitar 0,4
Nyquist (+0,09 pada ImageNet-Test untuk varian penuh tanpa LPIPS). Kenaikan ini konsisten
dengan Tabel 3.7: tanpa LPIPS, keluaran FGA lebih halus tetapi lebih sejajar dengan GT
pada skala tekstur sedang.

## 3.6 Ablasi Cakupan Integrasi: Parsial dan Penuh

Tabel 3.10 merangkum metrik tempat masing-masing varian lebih unggul.

**Tabel 3.10** Varian yang lebih unggul per metrik

| Set | Parsial lebih unggul | Penuh lebih unggul |
|---|---|---|
| ImageNet-Test | LPIPS-ALEX, FRC-64 AUC\*, FRC-64 TOP25, FRC tinggi, MUSIQ | PSNR, SSIM, LPIPS-VGG, FRC-AUC, FRC rendah dan menengah, CLIPIQA (turun lebih sedikit) |
| RealSR-V3 | PSNR, SSIM\*, LPIPS-ALEX, FRC-64 AUC\*, FRC-64 TOP25, FRC tinggi, MUSIQ | LPIPS-VGG, FRC-AUC, FRC rendah dan menengah, CLIPIQA\* (turun lebih sedikit) |
| RealSet80 | MUSIQ | CLIPIQA, MANIQA (turun lebih sedikit) |

Keterangan: urutan berdasarkan run seed 123456. Metrik bertanda \* bertukar urutan pada
run seed 2026, sedangkan urutan metrik lain sama pada kedua seed (Subbab 3.4.7). RealSet80
hanya dievaluasi dengan seed 123456.

Tidak ada varian yang unggul di semua metrik. Varian penuh sedikit lebih baik pada pita
rendah dan menengah, yang masuk akal karena modulnya juga bekerja pada resolusi fitur
yang lebih kasar. Namun, pada sasaran utama penelitian, yaitu detail frekuensi tinggi,
varian parsial lebih unggul di kedua set ber-GT. Varian parsial juga lebih baik pada data
kamera nyata RealSR-V3, dengan PSNR +0,49 dB lawan +0,22 dB (+0,50 dB lawan +0,29 dB
pada seed kedua).

Biaya kedua varian juga berbeda. Varian penuh memakai sekitar empat kali parameter FGA,
lebih lambat (Subbab 3.8), dan meninggalkan takik periode 8 piksel pada kurva FRC. Hasil
ini menjawab pertanyaan pada Subbab 2.5.2 d: koreksi pada upsampler terakhir saja sudah
memberi sebagian besar manfaat FGA, dan pada pita tertinggi justru memberi manfaat yang
lebih besar. Varian parsial karena itu direkomendasikan sebagai konfigurasi utama.

## 3.7 Pengaruh Parameter Gain

Parameter `gain` mengalikan cabang residual FGA saat inferensi (output = base + gain ×
delta). Nilai 0 melewati FGA sepenuhnya dan menghasilkan baseline yang identik, sedangkan
nilai 1 adalah kondisi pelatihan. Satu checkpoint varian parsial dievaluasi pada RealSR-V3
dengan lima nilai `gain` tanpa pelatihan ulang, dan hasilnya tercantum pada Tabel 3.11
serta Gambar 3.8.

**Tabel 3.11** Pengaruh `gain` pada varian parsial, RealSR-V3 (n = 100)

| gain | PSNR | SSIM | LPIPS-VGG | LPIPS-ALEX | FRC tinggi | FRC-64 TOP25 | CLIPIQA | MUSIQ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −0,5 | 22,29 | 0,6979 | 0,4173 | 0,3115 | 0,1424 | 0,1600 ≈ | 0,6699 | 67,24 |
| 0 (baseline) | 22,61 | 0,7114 | 0,4056 | 0,3067 | 0,1449 | 0,1609 | **0,6885** | 68,03 |
| 0,5 | 22,90 | 0,7229 | 0,3965 | 0,3029 | 0,1504 | 0,1637 | 0,6728 | 69,07 |
| 1,0 | 23,10 | 0,7306 | **0,3931** | **0,3010** | 0,1590 | 0,1708 | 0,6538 | **69,49** |
| 1,5 | **23,19** | **0,7336** | 0,3978 | 0,3030¹ | **0,1669** | **0,1782** | 0,6416 | 69,15 |

Keterangan: ≈ tidak berbeda nyata dari baseline. ¹ Signifikan menurut BH (q 0,049)
tetapi tidak menurut Bonferroni. Semua sel lain berbeda nyata dari baseline.

![Gambar 3.8](../out/figures/gain_RealSR-V3.png)

**Gambar 3.8** Δ% terhadap baseline sebagai fungsi `gain` pada RealSR-V3

PSNR, SSIM, dan FRC naik monoton dari `gain` −0,5 sampai 1,5, sedangkan CLIPIQA turun
monoton dari `gain` 0 ke atas. LPIPS dan MUSIQ berperilaku berbeda: keduanya mencapai
nilai terbaik pada `gain` 1,0, lalu memburuk lagi pada 1,5. Titik pelatihan dengan
demikian merupakan optimum persepsi, dan menaikkan `gain` di atas 1 hanya menambah
fidelitas piksel serta energi frekuensi tinggi dengan biaya persepsi. Nilai `gain` −0,5,
yang membalik arah koreksi FGA, memperburuk semua metrik termasuk CLIPIQA (−2,7%),
sehingga penurunan CLIPIQA akibat FGA tidak dapat dipulihkan dengan cara ini.

Secara praktis, `gain` menyediakan kendali kontinu atas posisi model pada trade-off
fidelitas-persepsi tanpa pelatihan ulang. Pengguna yang mengutamakan kesetiaan piksel
dapat memakai `gain` sekitar 1,5, sedangkan nilai di antara 0 dan 1 mengurangi penurunan
CLIPIQA dengan mengorbankan sebagian perbaikan fidelitas.

## 3.8 Overhead Komputasi

Overhead diukur pada NVIDIA L40S dengan satu langkah sampling, color fix wavelet, tiga
kali pemanasan, dan 20 kali pengulangan. GFLOPs decoder dihitung untuk laten 64 × 64
(keluaran 512 × 512). Waktu dan memori per citra diukur pada satu citra ImageNet-Test
(LR 128 × 128) dan satu citra RealSR-V3 (LR 250 × 350). Hasilnya tercantum pada
Tabel 3.12.

**Tabel 3.12** Overhead komputasi FGA

| Ukuran | Baseline | Parsial | Penuh |
|---|---:|---:|---:|
| Parameter FGA | 0 | 595.876 | 2.377.964 |
| GFLOPs decoder | 2.514,5 | 2.656,9 (+5,7%) | 2.731,5 (+8,6%) |
| GFLOPs pipeline (LR 128) | 5.808,9 | 5.951,3 (+2,5%) | 6.025,9 (+3,7%) |
| Waktu decoder (ms) | 30,0 | 50,0 (+66,9%) | 58,6 (+95,3%) |
| Waktu per citra, LR 128 (ms) | 100,7 | 123,9 (+23,1%) | 136,2 (+35,2%) |
| Waktu per citra, LR 250 × 350 (ms) | 1.147 | 1.453 (+26,7%) | 1.581 (+37,8%) |
| VRAM puncak, LR 128 (MiB) | 3.229 | 4.687 (+45,1%) | 4.696 (+45,4%) |
| VRAM puncak, LR 250 × 350 (MiB) | 6.800 | 19.218 (+182,6%) | 19.228 (+182,7%) |

Tambahan GFLOPs kecil, tetapi waktu decoder naik jauh lebih besar daripada GFLOPs-nya.
Dugaan penelitian ini, penyebabnya adalah FGA yang berjalan dalam float32, karena
softmax attention dan LayerNorm-nya tidak stabil dalam presisi setengah, sementara
decoder bawaan berjalan dalam fp16. Attention berjendela dan Fourier feature (sin dan
cos) pada SubPixelMLP juga kurang efisien di GPU dibandingkan konvolusi. Dugaan ini belum
dibuktikan dengan profiling per operasi. Pada tingkat pipeline, overhead waktu per citra
berada di antara 23 dan 38%.

Biaya praktis terbesar adalah memori. Pada LR 250 × 350, memori puncak naik hampir tiga
kali lipat, dari 6,8 GB menjadi 19,2 GB. Dalam pelaksanaan penelitian, inferensi varian
penuh pada RealSR-V3 dan RealSet80 gagal di GPU L4 24 GB sehingga dijalankan di L40S
48 GB, sedangkan varian parsial berjalan di L4. Pengukuran memori puncak satu citra pada
Tabel 3.12 memberi angka yang hampir sama untuk kedua varian, jadi kegagalan itu belum
dapat dijelaskan dari memori puncak saja.

## 3.9 Hasil Kualitatif

Gambar 3.9 dan 3.10 menampilkan potongan 128 × 128 piksel dari GT, baseline, varian
parsial, dan varian penuh. Agar contoh tidak dipilih secara subjektif, citra dan posisi
potongan dipilih secara otomatis. Empat citra diambil dari kenaikan FRC pita tinggi
varian parsial terbesar ("menang"), dan satu citra dari penurunan terbesar ("kalah").
Posisi potongan dipilih di area bertekstur tempat galat frekuensi tinggi paling berubah.
Pada ImageNet-Test, kandidat "kalah" yang GT-nya hampir datar dilewati, karena FRC pita
tinggi pada citra gelap atau datar didominasi noise.

![Gambar 3.9](../out/figures/panel_ImageNet-Test.png)

**Gambar 3.9** Perbandingan visual pada ImageNet-Test. Angka di atas tiap potongan adalah
PSNR potongan tersebut

![Gambar 3.10](../out/figures/panel_RealSR-V3.png)

**Gambar 3.10** Perbandingan visual pada RealSR-V3

Pada citra "menang", baseline membangkitkan tekstur yang tidak ada pada GT: helai bulu
yang terlalu kontras, serat kayu yang terlalu tegas, dan butiran permukaan yang kasar.
Kedua varian FGA meredam tekstur itu sehingga hasilnya lebih dekat ke GT, dengan PSNR
potongan naik 3 sampai 6 dB pada ImageNet-Test dan 1 sampai 2 dB pada RealSR-V3. Pada
citra "kalah" ImageNet-Test, varian parsial menghaluskan pori dan serat kecil yang
memang ada pada GT, sehingga FRC pita tinggi turun 0,137 walaupun PSNR potongan masih naik
dari 22,27 menjadi 23,03 dB. Bahkan 15 citra dengan penurunan FRC pita tinggi terbesar di
ImageNet-Test masih memiliki PSNR yang lebih tinggi daripada baseline.

Pengamatan visual ini menjelaskan pola kuantitatif pada Subbab 3.4. FGA terutama bekerja
dengan menekan detail halusinasi dari prior generatif SD-Turbo dan menggantinya dengan
detail yang lebih sejajar dengan GT. Penekanan itu menaikkan FRC dan menurunkan LPIPS,
tetapi juga mengurangi "kesan tajam" yang dinilai tinggi oleh CLIPIQA. Pada sebagian
kecil citra, FGA ikut menekan detail asli.

## 3.10 Pembahasan

### 3.10.1 Jawaban atas Hipotesis

Hipotesis penelitian menyatakan bahwa integrasi FGA pada decoder VAE InvSR meningkatkan
fidelitas rekonstruksi detail frekuensi tinggi terhadap ground truth, yang tercermin pada
perbaikan FRC dan LPIPS (Subbab 1.4). Untuk varian parsial, hipotesis ini diterima. Pada
kedua set ber-GT, varian parsial memperbaiki FRC-64 TOP25 (+4,2% dan +6,1%), FRC pita
tinggi (+9,7% pada keduanya), LPIPS-VGG (−4,3% dan −3,1%), dan LPIPS-ALEX (−5,4% dan
−1,9%). Semua perbaikan itu signifikan setelah koreksi uji ganda. Efek pada FRC-64 TOP25
tergolong kecil (dz 0,18 dan 0,30), sedangkan efek pada LPIPS-VGG dan FRC pita lainnya
tergolong besar. Ketika pelatihan diulang dengan seed lain (Subbab 3.4.7), semua perbaikan
itu tetap signifikan. Hanya besar efek FRC-64 TOP25 yang turun cukup jauh, yaitu menjadi
+0,9% dan +4,9%, sehingga bagian hipotesis pada pita tertinggi diterima dari sisi arah,
tetapi besarnya bergantung pada run pelatihan.

Untuk varian penuh, hipotesis hanya diterima sebagian. LPIPS-VGG dan FRC pita tinggi
membaik, tetapi FRC-64 TOP25 tidak berbeda nyata dari baseline pada kedua set, dan
LPIPS-ALEX tidak berbeda nyata pada RealSR-V3. Pada seed kedua, Δ FRC-64 TOP25 varian penuh
juga berada di sekitar nol (dz 0,00 pada kedua set).

Kedua vonis di atas berlaku untuk sampling satu langkah. Pada tiga dan lima langkah
(Subbab 3.4.6), LPIPS kedua varian tetap membaik secara signifikan, tetapi FRC pita tinggi
dan FRC-64 TOP25 berbalik menjadi lebih buruk daripada baseline. Pada rezim multi-langkah,
hipotesis tidak diterima untuk komponen frekuensi tinggi, sedangkan komponen LPIPS-nya
tetap diterima.

Uji round-trip (Subbab 3.2) membatasi tafsiran hasil ini. Perbaikan tersebut tidak berasal
dari decoder yang menjadi lebih baik secara umum, karena pada laten bersih semua varian
FGA justru menurunkan kualitas. Perbaikan itu berasal dari kemampuan FGA mengoreksi galat
yang khas pada laten keluaran InvSR. Tafsiran yang lebih tepat atas hasil penelitian ini
adalah bahwa FGA yang dilatih pada laten InvSR meningkatkan fidelitas frekuensi tinggi
pipeline InvSR.

### 3.10.2 Trade-off Fidelitas dan Persepsi

CLIPIQA turun pada semua set dan pada semua varian, dengan win rate hanya 11 sampai 29%
untuk varian utama dan 5 sampai 18% untuk varian tanpa LPIPS.
Pada saat yang sama, LPIPS, yang mengukur jarak persepsi terhadap GT, membaik. Kedua arah
yang berlawanan ini sesuai dengan trade-off persepsi-distorsi yang dirumuskan oleh Blau &
Michaeli (2018): keluaran yang lebih dekat ke GT tidak harus dinilai lebih realistis oleh
metrik tanpa referensi. CLIPIQA cenderung menyukai tekstur yang kaya walaupun tekstur itu
tidak setia pada GT, sedangkan Subbab 3.9 menunjukkan bahwa yang dihilangkan FGA justru
tekstur semacam itu. Sweep `gain` (Subbab 3.7) memperlihatkan trade-off yang sama secara
kontinu: semakin besar kontribusi FGA, semakin tinggi PSNR dan semakin rendah CLIPIQA.

Konsekuensi praktisnya terlihat pada RealSet80. Pada citra dunia nyata tanpa GT,
keuntungan fidelitas tidak dapat diukur, dan yang terlihat hanya penurunan metrik persepsi
tanpa referensi. Penelitian ini belum memiliki bukti bahwa FGA meningkatkan kualitas yang
dipersepsi manusia pada citra semacam itu, karena studi pengguna belum dilakukan.

### 3.10.3 Perbandingan dengan FGA-SR

Pada FGA-SR, Choi et al. (2025) melaporkan kenaikan PSNR rata-rata 0,12 sampai 0,14 dB
ketika FGA menggantikan upsampler pada backbone SR regresi. Penelitian ini memperoleh
kenaikan yang jauh lebih besar, yaitu +1,26 dB pada ImageNet-Test dan +0,49 dB pada
RealSR-V3 untuk varian parsial. Kedua angka tidak dapat dibandingkan langsung, karena
konteksnya berbeda. Backbone regresi pada FGA-SR sudah dioptimalkan terhadap fidelitas
piksel, sehingga ruang perbaikannya kecil. Pipeline InvSR satu langkah memakai prior
generatif yang menghasilkan detail halusinasi, dan ruang perbaikan fidelitasnya jauh
lebih besar. Penempatan FGA juga berbeda. Pada FGA-SR modul itu menggantikan upsampler,
sedangkan pada penelitian ini modul disisipkan sebagai cabang residual di samping
upsampler bawaan yang dibekukan.

### 3.10.4 Keterbatasan

Beberapa keterbatasan perlu diperhatikan dalam membaca hasil bab ini.

1. FGA hanya dilatih pada laten sampling satu langkah. Pada tiga dan lima langkah
   (Subbab 3.4.6) checkpoint yang sama dipakai tanpa pelatihan ulang, dan perbaikan
   frekuensi tinggi tidak bertahan. Analisis multi-langkah juga belum mencakup RealSet80,
   panel kualitatif, maupun overhead.
2. Variasi antarrun pelatihan hanya diukur dengan dua seed (Subbab 3.4.7). Dua seed cukup
   untuk menunjukkan bahwa arah perbaikan stabil, tetapi belum cukup untuk menaksir
   sebaran efek antarrun, misalnya simpangan baku antarseed. Run seed kedua juga hanya
   dievaluasi pada sampling satu langkah di ImageNet-Test dan RealSR-V3. RealSet80,
   sampling multi-langkah, ablasi LPIPS, dan sweep `gain` hanya memakai seed 123456.
3. Ablasi LPIPS mengubah dua setelan sekaligus, yaitu fungsi kerugian dan kriteria
   pemilihan checkpoint, sehingga efek masing-masing tidak dapat dipisahkan.
4. Angka absolut RealSR-V3 lebih rendah daripada paper InvSR, dan penyebabnya belum
   ditemukan (Subbab 3.1).
5. Overhead diukur pada satu jenis GPU dengan satu citra per ukuran masukan. Penyebab
   kenaikan memori pada LR besar dan penyebab takik periode 8 piksel pada varian penuh
   belum diprofil.
6. Metrik saling berkorelasi, misalnya PSNR dengan SSIM dan FRC-AUC dengan pita-pitanya,
   sehingga koreksi uji ganda yang dipakai bersifat konservatif.
