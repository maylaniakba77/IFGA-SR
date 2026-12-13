# Run kalibrasi FGA (dibuat oleh scripts/make_figures.py)

Metrik = validasi pada checkpoint terbaik menurut kolom *pilih* (`select_by`).
Set validasi mengikuti `data`: `cache` (DIV2K), `cache_mix` (campuran LSDIR+FFHQ),
`cache_mix40k` (campuran 40k). Angka antarbaris dengan `data` berbeda TIDAK
sebanding langsung. `lap_ratio` = energi Laplacian SR / GT (1 = setajam GT);
`spec` = kemiripan spektrum. Kolom kosong = metrik itu belum dicatat oleh versi
skrip training saat run tersebut.

| run | data | beda dari v2.1m40 | pilih | step terbaik | PSNR | LPIPS | spec | lap_ratio |
|---|---|---|---|---|---|---|---|---|
| full_mag | cache/steps1 | w_pixel=1.0, w_freq=1.0, freq_cutoff=0.25, w_lpips=0.5, lpips_net=alex | lpips | 1000 | 22.72 | 0.3049 | 0.503 |  |
| full_v2 | cache/steps1 | — | lpips | 4000 | 22.29 | 0.3749 | 0.491 |  |
| full_v2.1 | cache_mix/steps1 | — | lpips | 10000 | 25.58 | 0.2556 | 0.600 | 0.53 |
| full_v2.1m40 | cache_mix40k/steps1 | — | lpips | 10000 | 25.13 | 0.2634 | 0.597 | 0.53 |
| full_v2.1m40nolp | cache_mix40k/steps1 | w_lpips=0.0, lpips_net=alex, select_by=loss | loss_total | 9000 | 25.55 |  | 0.579 | 0.44 |
| full_v2.1s3 | cache_mix/steps3 | — | lpips | 10000 | 25.88 | 0.2595 | 0.601 | 0.51 |
| full_v4 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=2.0, w_range=1.0, w_gan=1.0, gan_start=50, select_by=sharp | lap_dev | 8500 | 23.87 | 0.3150 | 0.477 | 1.98 |
| full_v5 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=2.0, sharp_over=0.25, w_chroma=1.0, w_range=1.0, w_gan=1.0, gan_start=50, d_lr=0.0004, select_by=sharp | lap_dev | 2500 | 22.89 | 0.3673 | 0.452 | 2.24 |
| full_v6 | cache_mix/steps1 | sharp_over=0.25, w_chroma=1.0, w_range=1.0, d_lr=0.0004 | lpips | 10000 | 25.56 | 0.2566 | 0.599 | 0.55 |
| full_v7 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=1.4, sharp_over=0.25, sharp_patch=32, w_chroma=1.0, w_range=1.0, w_gan=1.0, gan_start=50, d_lr=0.0004, select_by=sharp | lap_dev | 8500 | 23.94 | 0.3175 | 0.538 | 1.41 |
| partial_base | cache/steps1 | w_pixel=1.0, w_freq=0.1, freq_mode=full, freq_cutoff=0.25, w_lpips=0.0, lpips_net=alex, select_by=psnr | psnr | 6000 | 23.33 |  | 0.415 |  |
| partial_mag | cache/steps1 | w_pixel=1.0, w_freq=1.0, freq_cutoff=0.25, w_lpips=0.5, lpips_net=alex | lpips | 7000 | 22.57 | 0.3199 | 0.494 |  |
| partial_v2 | cache/steps1 | — | lpips | 1000 | 21.36 | 0.3859 | 0.455 |  |
| partial_v2.1 | cache_mix/steps1 | — | lpips | 9500 | 25.41 | 0.2674 | 0.597 | 0.56 |
| partial_v2.1m40 | cache_mix40k/steps1 | — | lpips | 8500 | 25.04 | 0.2750 | 0.593 | 0.55 |
| partial_v2.1m40nolp | cache_mix40k/steps1 | w_lpips=0.0, lpips_net=alex, select_by=loss | loss_total | 6500 | 25.27 |  | 0.590 | 0.50 |
| partial_v2.1s3 | cache_mix/steps3 | — | lpips | 10000 | 25.57 | 0.2730 | 0.597 | 0.56 |
| partial_v4 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=2.0, w_range=1.0, w_gan=1.0, gan_start=50, select_by=sharp | lap_dev | 4500 | 23.45 | 0.3259 | 0.443 | 2.83 |
| partial_v5 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=2.0, sharp_over=0.25, w_chroma=1.0, w_range=1.0, w_gan=1.0, gan_start=50, d_lr=0.0004, select_by=sharp | lap_dev | 5500 | 22.92 | 0.3691 | 0.458 | 2.30 |
| partial_v6 | cache_mix/steps1 | sharp_over=0.25, w_chroma=1.0, w_range=1.0, d_lr=0.0004 | lpips | 10000 | 25.37 | 0.2687 | 0.596 | 0.57 |
| partial_v7 | cache_mix/steps1 | w_pixel=0.02, w_freq=0.0, freq_cutoff=0.25, w_lpips=0.1, w_sharp=10.0, sharp_ratio=1.4, sharp_over=0.25, sharp_patch=32, w_chroma=1.0, w_range=1.0, w_gan=1.0, gan_start=50, d_lr=0.0004, select_by=sharp | lap_dev | 6500 | 24.04 | 0.3275 | 0.534 | 1.41 |
