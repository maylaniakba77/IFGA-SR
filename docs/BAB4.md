<!--
Draf Bab IV. Seluruh angka diambil dari docs/BAB3.md dan RESULTS.md.
Kesimpulan disusun untuk menjawab Rumusan Masalah (1.3), Hipotesis (1.4), dan
Tujuan (1.5) pada proposal. Saran disusun dari keterbatasan pada Subbab 3.10.4.
-->

# BAB IV KESIMPULAN DAN SARAN

## 4.1 Kesimpulan

Penelitian ini mengintegrasikan modul Fourier-Guided Attention (FGA) sebagai cabang
residual pada upsampler decoder VAE InvSR, lalu mengevaluasinya dengan faktor pembesaran
×4, terutama pada mode sampling satu langkah dan sebagai pembanding pada tiga dan lima
langkah. Berdasarkan hasil pada Bab III, kesimpulan
penelitian ini adalah sebagai berikut.

1. Masalah yang dirumuskan pada Subbab 1.3 terbukti ada. Pada uji round-trip DIV2K,
   decoder VAE SD-Turbo hanya mencapai FRC 0,38 pada pita frekuensi tinggi, jauh di bawah
   FRC 0,92 pada pita rendah, walaupun laten yang di-decode berasal langsung dari citra HR.
   Detail halus memang hilang di dalam decoder, terlepas dari proses difusi.

2. Hipotesis penelitian diterima untuk varian parsial. Dibandingkan dengan baseline InvSR,
   varian parsial memperbaiki FRC-64 TOP25 sebesar 4,2% pada ImageNet-Test dan 6,1% pada
   RealSR-V3, FRC pita tinggi sebesar 9,7% pada kedua set, LPIPS-VGG sebesar 4,3% dan
   3,1%, serta LPIPS-ALEX sebesar 5,4% dan 1,9%. Seluruh perbaikan itu signifikan setelah
   koreksi uji ganda. PSNR ikut naik 1,26 dB dan 0,49 dB. Vonis tersebut tidak berubah
   ketika pelatihan diulang dengan seed kedua, tetapi perbaikan FRC-64 TOP25 turun menjadi
   0,9% dan 4,9%, sehingga besar efek pada pita tertinggi bergantung pada run pelatihan.
   Untuk varian penuh, hipotesis hanya diterima sebagian, karena FRC-64 TOP25 tidak
   membaik secara berarti pada kedua set dan kedua seed (|dz| paling besar 0,05). Vonis ini berlaku untuk sampling satu langkah, yaitu rezim tempat FGA
   dilatih. Pada tiga dan lima langkah, PSNR dan LPIPS kedua varian tetap membaik
   signifikan (PSNR varian penuh sampai +1,94 dB pada ImageNet-Test), tetapi FRC pita
   tinggi dan FRC-64 TOP25 berbalik lebih buruk daripada baseline. Bagian hipotesis yang
   menyangkut frekuensi tinggi karena itu tidak berlaku untuk rezim multi-langkah.

3. Perbaikan tersebut terikat pada laten keluaran InvSR. Pada laten bersih hasil encode
   citra HR, semua varian FGA menurunkan PSNR sebesar 1,5 sampai 2,4 dB. FGA yang dilatih
   dengan cara ini belajar mengoreksi galat yang khas pada laten InvSR, dan tidak
   menjadikan decoder VAE lebih baik secara umum.

4. Integrasi pada upsampler terakhir saja sudah memadai. Varian parsial lebih unggul
   daripada varian penuh pada pita frekuensi tertinggi dan pada data kamera nyata
   RealSR-V3, dengan seperempat jumlah parameter (595.876 lawan 2.377.964). Biayanya
   adalah tambahan 5,7% GFLOPs decoder, 23 sampai 27% waktu inferensi per citra, dan
   kenaikan memori puncak dari 6,8 GB menjadi 19,2 GB pada LR 250 × 350. Varian parsial
   karena itu direkomendasikan sebagai konfigurasi utama.

5. Peningkatan fidelitas FGA disertai penurunan skor persepsi tanpa referensi. CLIPIQA
   turun 3 sampai 9% pada semua set, sesuai dengan trade-off persepsi-distorsi. Hasil
   kualitatif menunjukkan bahwa penurunan ini terjadi karena FGA meredam tekstur
   halusinasi dari prior generatif SD-Turbo. Posisi model pada trade-off tersebut dapat
   diatur saat inferensi melalui parameter `gain` tanpa pelatihan ulang, dengan optimum
   LPIPS pada `gain` 1,0. Ablasi menunjukkan bahwa komponen LPIPS dalam fungsi kerugian
   diperlukan, karena tanpa komponen itu FGA menghasilkan keluaran yang lebih halus dan
   LPIPS-nya memburuk.

## 4.2 Saran

Berdasarkan keterbatasan yang diuraikan pada Subbab 3.10.4, beberapa arah penelitian
lanjutan disarankan sebagai berikut.

1. FGA perlu dilatih pada laten sampling tiga atau lima langkah, atau pada campuran
   laten dari beberapa jumlah langkah. Pada penelitian ini checkpoint satu langkah dipakai
   tanpa pelatihan ulang di rezim multi-langkah, dan perbaikan frekuensi tingginya
   hilang. Pelatihan semacam itu dapat menguji dugaan bahwa FGA menarik keluaran ke
   tingkat detail rezim pelatihannya.

2. Pelatihan perlu diulang dengan lebih banyak seed, misalnya lima, agar sebaran efek
   antarrun dapat ditaksir. Penelitian ini baru memakai dua seed, yang cukup untuk
   menunjukkan bahwa arah perbaikan stabil, tetapi besar efek FRC-64 TOP25 berubah cukup
   jauh di antara keduanya.

3. Studi pengguna perlu dilakukan untuk menentukan apakah keluaran FGA, yang lebih setia
   pada ground truth tetapi dinilai lebih rendah oleh CLIPIQA, lebih disukai pengamat
   manusia, terutama pada citra dunia nyata tanpa ground truth seperti RealSet80.

4. Agar FGA juga berguna di luar pipeline InvSR, modul dapat dilatih pada campuran laten
   InvSR dan laten hasil encode citra bersih. Uji round-trip kemudian dapat dipakai
   sebagai kriteria bahwa FGA tidak merusak rekonstruksi laten ideal.

5. Varian penuh perlu diteliti lebih lanjut dalam dua hal. Pertama, penyebab takik
   periode 8 piksel pada kurva FRC-nya perlu diperiksa, misalnya dengan analisis spektrum
   selisih keluaran terhadap baseline. Kedua, varian ini perlu dilatih lebih lama, karena
   LPIPS validasinya masih menurun pada iterasi terakhir run seed pertama. Pada run seed
   kedua LPIPS validasinya sudah mendatar, sehingga manfaat pelatihan yang lebih lama
   belum pasti.

6. Kebutuhan memori FGA perlu ditekan sebelum modul dipakai pada citra berukuran besar,
   misalnya dengan menjalankan FGA dalam presisi yang lebih rendah secara stabil atau
   dengan memproses fitur decoder per ubin.

7. Penyebab selisih metrik berreferensi baseline pada RealSR-V3 terhadap paper InvSR
   perlu ditelusuri, misalnya dengan menguji ukuran chopping yang berbeda atau
   mengonfirmasi protokol evaluasi kepada penulis paper.

8. Pendekatan cabang residual FGA dapat diuji pada model SR difusi laten satu langkah
   lain yang memakai decoder VAE serupa, misalnya OSEDiff, untuk menilai apakah temuan
   penelitian ini berlaku di luar InvSR.
