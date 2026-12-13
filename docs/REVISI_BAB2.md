# Daftar Revisi Bab II (PLAN 3.4)

Acuan teks lama: `docs/draf_D082252020-1793601404.pdf` (proposal). Setiap butir memuat
teks lama yang diringkas, usulan teks baru, dan alasannya beserta sumber faktanya di repo.
Butir bertanda **[Konfirmasi]** memuat hal yang hanya diketahui penulis.

Prioritas:
- **Wajib** berarti Bab II bertentangan dengan apa yang dilakukan dan dilaporkan di Bab III.
- **Disarankan** berarti Bab II tidak salah, tetapi kurang lengkap.

---

## 2.2 Waktu dan Lokasi Penelitian (Wajib)

**Lama.** Eksperimen memakai Google Colab untuk eksplorasi dan pengujian, serta Modal untuk
pelatihan.

**Usulan.** "… seluruh eksperimen dilaksanakan secara daring memanfaatkan layanan
komputasi awan Modal, baik untuk pembuatan cache laten, pelatihan (fine-tuning), inferensi,
maupun perhitungan metrik."

**Alasan.** Seluruh perintah di `MODAL.md` berjalan di Modal. **[Konfirmasi]** Jika Colab
benar dipakai pada tahap eksplorasi awal (folder `notebooks/`), sebutan Colab boleh
dipertahankan khusus untuk eksplorasi.

## 2.3.4 Implementasi Sistem (Wajib)

**Lama.** "… memungkinkan eksperimen dijalankan pada GPU kelas menengah, yaitu NVIDIA T4
pada Google Colab dan NVIDIA L4 pada Modal."

**Usulan.** "… memungkinkan pelatihan dijalankan pada GPU kelas menengah, yaitu NVIDIA L4
24 GB pada Modal."

**Alasan.** `modal_train.py` memakai L4 sebagai GPU bawaan (`GPU_TRAIN = "L4"`).

## 2.3.5 Analisis dan Pengujian (Disarankan)

**Tambahan pada paragraf round-trip.** "Sebanyak 100 citra DIV2K validation dipotong
menjadi 660 ubin 512 × 512. Uji yang sama juga dijalankan pada decoder yang telah dipasangi
FGA, untuk memeriksa apakah FGA mengubah kemampuan decoder pada laten ideal."

**Alasan.** Bab III Subbab 3.2 melaporkan round-trip untuk decoder bawaan dan keempat varian
FGA. Sumber: `out/roundtrip_DIV2K/roundtrip.md`.

**Tambahan pada paragraf skenario.** Sebutkan bahwa skenario juga mencakup ablasi fungsi
kerugian (varian tanpa LPIPS) dan pengukuran overhead. Lihat butir 2.7.

## 2.4.1 Perangkat Keras (Wajib)

**Lama.**
1. GPU NVIDIA Tesla T4 (Colab) dan L4 (Modal).
2. RAM dari platform awan.
3. Penyimpanan di Google Drive.

**Usulan.**
1. GPU NVIDIA L4 24 GB pada Modal untuk cache laten, pelatihan, dan sebagian besar
   inferensi, serta NVIDIA L40S 48 GB untuk inferensi varian penuh pada citra LR berukuran
   besar (RealSR-V3, RealSet80) dan untuk pengukuran overhead.
2. RAM disediakan oleh platform Modal.
3. Penyimpanan berupa Modal Volume untuk dataset, cache laten, checkpoint, dan hasil.
4. (tetap) Perangkat lokal untuk pengembangan skrip, analisis, dan penulisan.

**Alasan.**
- Varian penuh gagal di L4 pada LR besar (`MODAL.md` §10c).
- Overhead diukur di L40S (`out/overhead_v2.1m40/overhead.md`).
- **[Konfirmasi]** Hapus Google Drive jika memang tidak dipakai.

## 2.4.2 Perangkat Lunak (Wajib)

**Usulan daftar:**
1. Python 3.10.
2. PyTorch 2.4.0 dan torchvision 0.19.0.
3. Hugging Face diffusers 0.32.0.dev0 yang disertakan (vendored) di repositori InvSR,
   bersama transformers 4.37.2.
4. BasicSR untuk utilitas dataset dan pipeline degradasi Real-ESRGAN.
5. PyIQA 0.1.12 dan paket `lpips` untuk metrik PSNR, SSIM, LPIPS, CLIPIQA, MUSIQ, dan
   MANIQA.
6. NumPy, OpenCV, dan SciPy untuk pemrosesan citra serta uji statistik.
7. Matplotlib untuk visualisasi.
8. Modal untuk orkestrasi komputasi awan.

**Hapus:**
- xformers 0.0.27, karena tidak dipasang di image Modal;
- Seaborn;
- Weights & Biases / TensorBoard, karena pencatatan pelatihan memakai berkas JSON
  (`history.json`, `config.json`) dan loguru.

**Alasan.** Versi diambil dari `modal_train.py` (definisi image) dan
`src/diffusers/__init__.py`.

## 2.4.3 Data Penelitian (Wajib)

**Butir 2, usulan.** "Data pelatihan: 20.000 citra dari dataset LSDIR dan 20.000 citra wajah
dari FFHQ. Setiap citra didegradasi satu kali dengan pipeline Real-ESRGAN milik InvSR
menjadi pasangan LR 128 × 128 dan HR 512 × 512. Sebanyak 20 scene dipisahkan sebagai data
validasi untuk pemilihan checkpoint."

**Alasan.** Proposal hanya menyebut "subset LSDIR". Angka diambil dari `TRAINING.md` §5.1 dan
§6.4 (tag `mix40k`).

**Butir 4, tambahan.** "… 100 pasangan citra (50 Canon, 50 Nikon) dari arsip RealSR versi 3
(Cai et al., 2019), dengan LR berukuran seperempat HR."

**Paragraf penutup, usulan.** RealSet80 dievaluasi dengan CLIPIQA, MUSIQ, dan MANIQA.
MANIQA ditambahkan karena dilaporkan di Bab III Tabel 3.6.

## 2.5.1 Gambaran Umum Arsitektur (Disarankan)

Teksnya sudah sesuai kode. Interpolasi bicubic LR ke ukuran target terverifikasi di
`pipeline_stable_diffusion_inversion_sr.py` baris 1043.

Tambahkan satu kalimat: "Citra LR yang lebih besar dari 128 × 128 diproses per patch 128
dengan stride 64 (chopping), lalu digabungkan kembali dengan pembobotan Gaussian."

**Alasan.** Mekanisme chopping dipakai dalam diskusi selisih baseline RealSR-V3 pada
Subbab 3.1.

## 2.5.2 Perancangan Komponen Utama

### b. Cross-Resolution Correlation Attention Layer (Disarankan)

**Lama.** "Ukuran jendela atensi ditetapkan kecil menyesuaikan dimensi spasial fitur pada
decoder."

**Usulan.** "Setiap posisi resolusi tinggi (query) memperhatikan lingkungan 5 × 5 posisi
resolusi rendah (key dan value), dengan window size 1 dan overlap ratio 4, sehingga biaya
komputasinya linear terhadap ukuran citra."

**Alasan.** Lihat `TRAINING.md` §3.1 dan `COMPLEXITY.md`.

### c. Integrasi Residual dan Parameter Gain (Disarankan)

Pada kalimat "Nilai gain saat pelatihan ditetapkan tetap", tambahkan "yaitu 1,0". Tambahkan
pula: "Modul FGA dijalankan dalam presisi float32 karena softmax attention dan LayerNorm
tidak stabil dalam presisi setengah, sementara jalur bawaan decoder tetap berjalan dalam
fp16."

**Alasan.** `TRAINING.md` §3.2; fakta float32 ini dipakai di Bab III Subbab 3.8.

### d. Dua Varian Integrasi (Disarankan)

Tambahkan jumlah parameter terlatih: varian parsial 595.876 dan varian penuh 2.377.964.

### e. Fungsi Kerugian untuk Fine-Tuning (Wajib)

**Lama.** Kerugian rekonstruksi piksel (L1/L2) ditambah kerugian domain frekuensi mengikuti
FGA-SR, dengan bobot dikalibrasi pada subset validasi kecil.

**Usulan.** "Fine-tuning modul FGA menggunakan fungsi kerugian gabungan

L = 0,1 · L1 + 2,0 · L_freq + 2,0 · L_LPIPS,

dengan L1 sebagai kerugian rekonstruksi piksel. L_freq adalah selisih L1 antara magnitudo
spektrum Fourier keluaran dan ground truth pada frekuensi di atas 0,5 Nyquist, sedangkan
L_LPIPS adalah LPIPS dengan backbone VGG (Zhang et al., 2018). Kerugian frekuensi memakai
magnitudo, bukan spektrum kompleks, karena selisih spektrum kompleks peka terhadap fase dan
menurut teorema Parseval setara dengan kerugian piksel, sehingga justru menguntungkan
keluaran yang kabur. Bobot antarkomponen dikalibrasi melalui serangkaian run pada data
validasi sebelum pelatihan penuh dijalankan, dan checkpoint dipilih berdasarkan LPIPS
validasi terendah."

**Alasan.** Resep akhir (`TRAINING.md` §6.3 dan §6.4) dan pembahasannya di Bab III
Subbab 3.3.

**Catatan.** Formulasi FGA-SR asli tidak memuat LPIPS. Penambahan ini merupakan
penyimpangan dari rancangan proposal dan dijelaskan di Bab III.

## 2.6 Metrik Penilaian (Wajib)

### Butir 1 (FRC): hapus klaim yang tidak terbukti

**Lama.** "Pada umumnya, 75% cincin pertama bernilai mendekati 1 untuk seluruh metode
karena didominasi struktur global citra, sedangkan perbedaan antarmetode muncul pada 25%
cincin teratas."

**Usulan.** "Karena tiap cincin memuat jumlah titik frekuensi yang sama, 25% cincin terluar
(FRC-64 TOP25) mencakup kira-kira 0,87 sampai 1,0 Nyquist dan dipakai sebagai ukuran
fidelitas detail paling halus. Selain FRC-64, penelitian ini juga melaporkan FRC pita, yaitu
FRC dengan satu cincin per piksel jari-jari yang dirata-ratakan per sepertiga rentang
frekuensi (pita rendah, menengah, dan tinggi), beserta kurva FRC lengkapnya."

**Alasan.** Data penelitian ini tidak mendukung klaim lama.
- Rata-rata 48 cincin pertama FRC-64 baseline hanya 0,24 pada ImageNet-Test dan 0,25 pada
  RealSR-V3.
- Kurva FRC baseline sudah turun ke 0,74 pada 0,2 Nyquist dan ke 0,16 pada 0,5 Nyquist
  (`out/frc_curve_ImageNet-Test.csv`).
- Hanya cincin di bawah sekitar 0,1 Nyquist yang mendekati 1.

### Butir 2 (LPIPS): tambahkan backbone

"LPIPS dihitung dengan dua backbone, yaitu VGG dan AlexNet. LPIPS-AlexNet setara dengan
angka yang dilaporkan paper InvSR."

**Alasan.** Bab III Subbab 3.1.

### Butir 3 (PSNR dan SSIM): tambahkan ruang warna

"… dihitung pada kanal luminans (Y) ruang YCbCr, mengikuti paper InvSR."

### Butir 4: tambahkan MANIQA

"CLIPIQA, MUSIQ, dan MANIQA (Yang et al., 2022). MANIQA hanya dilaporkan pada RealSet80."

### Paragraf penutup: tambahkan pustaka metrik

"Seluruh metrik selain FRC dihitung dengan pustaka PyIQA (Chen & Mo, 2022)."

## 2.7 Skenario Percobaan (Wajib)

### Paragraf pertama: tambahkan ablasi LPIPS

"Selain itu, dilakukan ablasi fungsi kerugian, yaitu melatih ulang kedua varian FGA tanpa
komponen LPIPS, sehingga terdapat empat varian FGA yang dibandingkan dengan baseline."

**Alasan.** Bab III Subbab 3.4.5.

### Paragraf kedua: uji statistik menjadi wajib

**Lama.** Uji statistik disebut opsional ("apabila diperlukan").

**Usulan.** "Setiap varian dibandingkan dengan baseline pada daftar citra yang identik
menggunakan uji Wilcoxon signed-rank dua sisi (Wilcoxon, 1945). Koreksi uji ganda
Benjamini-Hochberg (Benjamini & Hochberg, 1995) diterapkan atas seluruh uji dalam satu set
data, dan koreksi Bonferroni dilaporkan sebagai pembanding. Besar efek dinyatakan dengan
Cohen's dz (Lakens, 2013) dan win rate, yaitu persentase citra yang membaik."

**Alasan.** Semua vonis di Bab III memakai uji ini (`scripts/stat_tests.py`).

### Paragraf ketiga: rincian pengukuran overhead

"Overhead diukur dalam GFLOPs decoder, waktu inferensi per citra (median 20 pengulangan
setelah 3 pemanasan), dan memori GPU puncak."

### Sweep gain

Sebutkan nilai yang diuji, yaitu −0,5, 0, 0,5, 1,0, dan 1,5, pada varian parsial dan set
RealSR-V3.

## Daftar Pustaka: rujukan yang perlu ditambahkan

Rujukan di bawah ini dipakai oleh Bab III atau oleh revisi di atas, tetapi belum ada di
Daftar Pustaka proposal. **[Konfirmasi]** Periksa halaman dan DOI sebelum dipakai.

- Agustsson, E., & Timofte, R. (2017). NTIRE 2017 Challenge on Single Image
  Super-Resolution: Dataset and Study. *CVPR Workshops*, 126–135. (DIV2K)
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society:
  Series B*, 57(1), 289–300.
- Cai, J., Zeng, H., Yong, H., Cao, Z., & Zhang, L. (2019). Toward Real-World Single Image
  Super-Resolution: A New Benchmark and a New Model. *ICCV*, 3086–3095. (RealSR)
- Chen, C., & Mo, J. (2022). *IQA-PyTorch: PyTorch Toolbox for Image Quality Assessment*.
  https://github.com/chaofengc/IQA-PyTorch (PyIQA)
- Karras, T., Laine, S., & Aila, T. (2019). A Style-Based Generator Architecture for
  Generative Adversarial Networks. *CVPR*, 4401–4410. (FFHQ)
- Lakens, D. (2013). Calculating and Reporting Effect Sizes to Facilitate Cumulative
  Science: A Practical Primer for t-tests and ANOVAs. *Frontiers in Psychology*, 4, 863.
- Li, Y., Zhang, K., Liang, J., Cao, J., Liu, C., Gong, R., Zhang, Y., Tang, H., Liu, Y.,
  Demandolx, D., Ranjan, R., Timofte, R., & Van Gool, L. (2023). LSDIR: A Large Scale
  Dataset for Image Restoration. *CVPR Workshops*, 1775–1787.
- Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N.,
  Singhal, U., Ramamoorthi, R., Barron, J. T., & Ng, R. (2020). Fourier Features Let
  Networks Learn High Frequency Functions in Low Dimensional Domains. *NeurIPS*, 33.
  (dasar Fourier feature pada SubPixelMLP)
- Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*,
  1(6), 80–83.
- Yang, S., Wu, T., Shi, S., Lao, S., Gong, Y., Cao, M., Wang, J., & Yang, Y. (2022).
  MANIQA: Multi-dimension Attention Network for No-Reference Image Quality Assessment.
  *CVPR Workshops*, 1191–1200.

## Bab I yang ikut terdampak (Disarankan)

- **1.6 Batasan Masalah.** Tambahkan "Evaluasi dibatasi pada mode sampling satu langkah",
  karena analisis tiga dan lima langkah belum dilakukan (Bab III Subbab 3.10.4).
- **1.7.2 Manfaat Praktis butir 3.** Teksnya sudah sesuai dengan hasil Subbab 3.6 dan 3.8,
  jadi tidak perlu diubah.
