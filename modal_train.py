"""
modal_train.py — menjalankan seluruh pipeline FGA di Modal.

MENGAPA MODAL, BUKAN COLAB
    train_fga.py TIDAK punya resume: loop-nya `for step in range(args.iters)` dan
    save_fga hanya menyimpan bobot `.fga.` — tanpa state optimizer, scaler, atau
    scheduler. Di Colab, disconnect di jam ke-9 menghanguskan seluruh run.
    Modal memberi timeout eksplisit (di sini 24 jam) tanpa idle-kick.

    Kedua: kode ini lebih suka bf16 (FGA berisi softmax attention + LayerNorm
    yang tidak stabil di fp16), tetapi Colab free memberi T4 yang tidak punya
    bf16 native. Di sini GPU dipilih eksplisit — L4 (Ada) punya bf16.

STRUKTUR
    Setiap fase = satu Modal function yang memanggil skrip CLI yang sudah ada
    lewat subprocess. Sengaja begitu: perintahnya identik dengan TRAINING.md,
    jadi tidak ada jalur kode kedua yang bisa menyimpang dari dokumentasi.

CARA PAKAI
    Lihat MODAL.md. Ringkasnya:
        modal run modal_train.py::prepare
        modal run modal_train.py::make_pairs
        modal run modal_train.py::cache
        modal run modal_train.py::train --mode partial
"""

import os

import modal

REPO = "/repo"       # repositori ini, dimount dari mesin lokal
VOL = "/vol"         # Volume persisten

# GPU dibaca dari environment SAAT IMPORT, karena argumen `gpu=` pada
# @app.function dievaluasi saat dekorasi — bukan saat pemanggilan. Jadi:
#     IFGA_GPU=A100-40GB modal run modal_train.py::train --mode partial
#
# Naik tier belum tentu menolong. Pada --batch 1 dengan crop 256, satu langkah
# hanya men-decode latent 32x32x4 menjadi 256x256x3, dan FGA dengan window_size=1
# menghasilkan h*w window attention yang masing-masing cuma 4 query x 25 key.
# Beban itu dibatasi overhead kernel dan bandwidth, bukan FLOPs, sehingga GPU
# besar akan menganggur. Pengungkit sebenarnya adalah --batch (lihat MODAL.md §9).
GPU_TRAIN = os.environ.get("IFGA_GPU", "L4")   # Ada: bf16 native, 24 GB
GPU_CACHE = os.environ.get("IFGA_GPU_CACHE", "L4")
GPU_CHEAP = "T4"     # sintesis degradasi: murah, tidak butuh bf16

TIMESTEPS = {1: [200], 2: [200, 100], 3: [200, 100, 50],
             4: [200, 150, 100, 50], 5: [250, 200, 150, 100, 50]}

# --------------------------------------------------------------------------- #
# Image
# --------------------------------------------------------------------------- #
# CATATAN DEPENDENSI — jangan ikuti daftar "skip" di notebook Colab.
#
# Notebook menyebut `albumentations` sebagai "demo/eval only" dan tidak
# memasangnya. Itu hanya berhasil karena Colab SUDAH memuatnya lebih dulu.
# Kenyataannya `basicsr/data/realesrgan_dataset.py` mengimpornya di level modul,
# dan sampler_invsr.py -> datapipe.datasets -> realesrgan_dataset, sehingga
# albumentations wajib ada bahkan untuk caching dan inferensi.
#
# `pip install -e .` juga dilewati di sini: setup.py repo ini adalah milik
# diffusers, dan satu-satunya gunanya di notebook adalah membuat basicsr
# ditemukan — yang sudah dikerjakan PYTHONPATH di bawah. Melewatinya berarti
# perubahan kode lokal langsung terpakai tanpa rebuild image.
#
# STRUKTUR IMAGE — mengapa `_base` dipisah dari `image`
#
# Modal menolak build step apa pun SETELAH `add_local_*`:
#     "An image tried to run a build step after using image.add_local_* ..."
# Jadi `metrics_image = image.pip_install(...)` tidak sah bila `image` sudah
# memuat berkas lokal. Solusinya: simpan `_base` tanpa berkas lokal, turunkan
# setiap varian dari situ, lalu tempelkan `_with_repo()` paling akhir.
_base = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")  # cv2 butuh libGL
    .pip_install("torch==2.4.0", "torchvision==0.19.0")
    .pip_install(
        # jalur data / degradasi (basicsr, datapipe, utils)
        "albumentations==1.4.18", "opencv-python==4.10.0.84",
        "scipy", "scikit-image", "lmdb", "requests", "tqdm", "pyyaml", "einops",
        # konfigurasi & logging
        "omegaconf", "loguru", "python-box",
        # dependensi diffusers yang di-vendor di src/
        "transformers==4.37.2", "peft==0.7.1", "huggingface_hub",
        "safetensors", "accelerate", "Pillow", "packaging", "regex",
        # --w_lpips > 0 dan --select_by lpips
        "lpips",
    )
    # Streaming dataset HuggingFace (LSDIR, FFHQ). Lapisan terpisah supaya
    # penambahannya tidak membatalkan cache lapisan torch di bawahnya.
    .pip_install("datasets")
    .env({
        # src/ HARUS mendahului agar diffusers yang di-vendor tidak ter-shadow
        "PYTHONPATH": f"{REPO}:{REPO}/src",
        # tanpa ini sd-turbo di-download ulang setiap cold start
        "HF_HOME": f"{VOL}/models",
        "HF_HUB_CACHE": f"{VOL}/models/hub",
    })
)


def _with_repo(img: modal.Image) -> modal.Image:
    """Tempelkan repositori lokal. HARUS jadi lapisan terakhir.

    copy=False: berkas dimount saat container start, bukan dibakar ke image,
    sehingga mengedit losses.py tidak memicu rebuild.
    """
    return img.add_local_dir(
        ".", REPO,
        # Abaikan setiap artefak data. Terukur di branch ini: tanpa pola-pola
        # berikut, satu `modal run` mengunggah 41.854 berkas / 1,76 GB — 40.000
        # di antaranya citra LR yang container tidak pernah baca. Unggahan
        # sebesar itu juga penyebab umum "SSL connection is closed" pada
        # koneksi yang kurang stabil.
        #
        # Tidak ada citra di repo yang diperlukan saat runtime: aset demo ada di
        # assets/ dan testdata/, keduanya sudah diabaikan.
        ignore=["**/.git", "**/__pycache__", "**/*.pyc",
                "**/*.png", "**/*.jpg", "**/*.jpeg", "**/*.webp", "**/*.bmp",
                "**/*.npy", "**/*.pth", "**/*.log", "**/*.zip", "**/*.docx",
                "assets/**", "testdata/**", "testsets/**", "notebooks/**",
                "data/**", "experiments/**", "out/**", "gt/**", "lr/**"],
    )


image = _with_repo(_base)

# pyiqa berat dan hanya dipakai scripts/cal_metrics_ref.py, jadi ia diturunkan
# dari _base (bukan dari `image`) supaya pip_install-nya tetap sebelum add_local_dir
metrics_image = _with_repo(_base.pip_install("pyiqa==0.1.12"))

app = modal.App("ifga-sr")
vol = modal.Volume.from_name("ifga-sr", create_if_missing=True)


# --------------------------------------------------------------------------- #
# Helper (dijalankan DI DALAM container)
# --------------------------------------------------------------------------- #
def _sh(*cmd: str) -> None:
    """Jalankan skrip repo dari /repo, gagalkan function bila exit code != 0."""
    import subprocess
    print("+", " ".join(cmd), flush=True)
    subprocess.run(list(cmd), cwd=REPO, check=True)


def _sh_commit(*cmd: str, every: int = 300) -> None:
    """Seperti `_sh`, tetapi `vol.commit()` tiap `every` detik selama berjalan.

    `vol.commit()` di akhir function tidak tercapai bila container mati atau
    kena timeout, dan berkas yang belum di-commit tidak dijamin tersimpan. Commit
    berkala membatasi kerugian ke `every` detik terakhir. Commit terakhir ada di
    `finally`, jadi kegagalan yang tertangkap pun menyimpan yang sudah selesai.
    """
    import subprocess
    import time
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(list(cmd), cwd=REPO)
    try:
        last = time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            if time.monotonic() - last >= every:
                vol.commit()
                last = time.monotonic()
                print("[commit] progres disimpan ke Volume", flush=True)
    finally:
        if proc.poll() is None:      # function diinterupsi: hentikan subprocess
            proc.terminate()
            proc.wait()
        vol.commit()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, list(cmd))


# Naskah tesis (Bab 2.4.3) menetapkan data pelatihan subset LSDIR + 20.000
# wajah FFHQ mengikuti protokol resmi InvSR. DIV2K dipertahankan sebagai jalur
# cepat untuk pengembangan, bukan bagian protokol.
SOURCES = {
    "div2k_valid": ("div2k", None, "DIV2K validation, 100 citra"),
    "div2k_train": ("div2k", None, "DIV2K train, 800 citra"),
    "lsdir":       ("lsdir", "danjacobellis/LSDIR", "LSDIR (protokol InvSR)"),
    "ffhq":        ("ffhq", "Ryan-sjtu/ffhq512-caption", "FFHQ 512x512 (protokol InvSR)"),
}


def _dir(base: str, tag: str) -> str:
    """Path per-dataset. tag kosong = path lama, supaya data DIV2K tetap utuh."""
    return f"{VOL}/{base}" + (f"_{tag}" if tag else "")


def _scene_of(name: str) -> str:
    return name.split("_d")[0]


def _eval_names(split_from: int, scenes: str = "", split_by: str = "scene",
                val_scenes: int = 8, val_size: int = 32,
                per_scene: int = 0, data_tag: str = "") -> list:
    """Tentukan daftar gambar evaluasi. SATU sumber kebenaran untuk semua fungsi.

    `scenes`  daftar scene eksplisit dipisah koma, mis. "0801,0802,0803,0804".
              Bila diisi, ia MENGABAIKAN opsi split lain — inilah cara paling
              andal membuat set evaluasi tetap, karena hasilnya tidak bergantung
              pada --draws maupun jumlah berkas di cache.
    `per_scene` bila > 0, ambil hanya N draw pertama per scene. Untuk metrik
              ketajaman, banyak scene x sedikit draw jauh lebih informatif
              daripada sedikit scene x banyak draw pada jumlah gambar sama.
    """
    from pathlib import Path as _P
    names = sorted(q.stem for q in
                   _P(f"{_dir('cache', data_tag)}/steps{split_from}/latent").glob("*.npy"))
    assert names, f"tidak ada cache di steps{split_from}"

    if scenes:
        want = {x.strip() for x in scenes.split(",")}
        sel = [n for n in names if _scene_of(n) in want]
        hilang = want - {_scene_of(n) for n in sel}
        assert not hilang, f"scene tidak ada di cache: {sorted(hilang)}"
    elif split_by == "scene":
        uniq = sorted({_scene_of(n) for n in names})
        sel = [n for n in names if _scene_of(n) in set(uniq[:val_scenes])]
    else:
        sel = names[:min(val_size, max(1, len(names) // 10))]

    if per_scene:
        per, out = {}, []
        for n in sel:
            sc = _scene_of(n)
            if per.get(sc, 0) < per_scene:
                per[sc] = per.get(sc, 0) + 1
                out.append(n)
        sel = out
    return sel


def _gtag(gain: float) -> str:
    """Nama direktori yang aman untuk nilai gain: -0.5 -> gm0p5, 1.0 -> g1p0."""
    return "g" + str(gain).replace("-", "m").replace(".", "p")


def _lap_var(d, names=None) -> float:
    """Varians Laplacian rata-rata: ukuran ketajaman (kontras lokal absolut).

    Dipakai sebagai metrik pembanding utama karena FRAKSI energi HF ternyata
    menyesatkan di sini — baseline punya fraksi HF lebih tinggi dari GT namun
    kontras tepi 29% lebih rendah, karena HF-nya berupa noise difus.
    """
    import glob
    import os
    import numpy as np
    from PIL import Image

    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
    files = (sorted(f"{d}/{n}.png" for n in names) if names
             else sorted(glob.glob(f"{d}/*.png")))
    out = []
    for q in files:
        if not os.path.exists(q):
            continue
        a = np.asarray(Image.open(q).convert("L")).astype(np.float64) / 255
        c = sum(k[i + 1, j + 1] * np.roll(np.roll(a, i, 0), j, 1)
                for i in (-1, 0, 1) for j in (-1, 0, 1))
        out.append(c[2:-2, 2:-2].var())
    return float(np.mean(out)) if out else float("nan")


def _guard_empty(path: str, pattern: str, overwrite: bool, hint: str) -> None:
    """Tolak menulis ke direktori yang sudah berisi hasil.

    Perlu karena tidak ada satu pun skrip di repo ini yang memperingatkan:
    `inference_invsr.py` memakai mkdir(delete=False) lalu menulis PNG dengan
    nama berkas input yang sama, dan `save_fga` menimpa .pth apa adanya. Dua
    kali jalan dengan nama sama = hasil lama hilang tanpa jejak.
    """
    from pathlib import Path as _P
    d = _P(path)
    ada = sorted(d.glob(pattern)) if d.exists() else []
    if ada and not overwrite:
        raise RuntimeError(
            f"{path} sudah berisi {len(ada)} berkas {pattern} "
            f"(mis. {ada[0].name}).\n"
            f"Menjalankan ini akan menimpanya. Pilih salah satu:\n"
            f"  - {hint}\n"
            f"  - tambahkan --overwrite bila memang ingin menimpa"
        )


def _write_config(num_steps: int) -> str:
    """Setara Phase 3 pada notebook Colab.

    configs/sample-sd-turbo.yaml tidak bisa dipakai apa adanya:
      1. model_start.ckpt_path = ~   -> sampler_invsr.py assert gagal
      2. cache_dir menunjuk path cluster penulis asli
      3. timesteps default caching [250,...] BEDA dari jadwal inferensi [200]
         -- melatih di satu jadwal lalu mengevaluasi di jadwal lain adalah
         train/test mismatch di dalam bagian pipeline yang dibekukan.
    """
    import os
    import shutil
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    os.makedirs(f"{VOL}/weights", exist_ok=True)
    os.makedirs(f"{VOL}/configs", exist_ok=True)

    ckpt = f"{VOL}/weights/noise_predictor_sd_turbo_v5.pth"
    if not os.path.exists(ckpt):
        shutil.copy(hf_hub_download("OAOA/InvSR", "noise_predictor_sd_turbo_v5.pth"), ckpt)
        print(f"noise predictor -> {ckpt}", flush=True)

    cfg = OmegaConf.load(f"{REPO}/configs/sample-sd-turbo.yaml")
    cfg.model_start.ckpt_path = ckpt
    cfg.sd_pipe.params.cache_dir = f"{VOL}/models"
    cfg.timesteps = TIMESTEPS[num_steps]

    out = f"{VOL}/configs/modal-sd-turbo.yaml"
    OmegaConf.save(cfg, out)
    print(f"config -> {out} | timesteps={cfg.timesteps}", flush=True)
    vol.commit()
    return out


# --------------------------------------------------------------------------- #
# Fase 1 — citra HR sumber
# --------------------------------------------------------------------------- #
@app.function(image=image, volumes={VOL: vol}, timeout=6 * 3600)
def prepare(source: str = "div2k_valid", n: int = 0, tag: str = ""):
    """Siapkan citra HR sumber.

    `source` salah satu kunci SOURCES. `n` membatasi jumlah citra (0 = semua).
    `tag` memisahkan direktori supaya beberapa dataset bisa hidup berdampingan;
    kosong = path lama `/vol/source_hr`.

    LSDIR dan FFHQ diunduh STREAMING dari HuggingFace, jadi hanya shard yang
    benar-benar dibutuhkan yang ditarik — mengambil 5.000 wajah dari FFHQ tidak
    memaksa mengunduh seluruh 27 GB.
    """
    import os

    assert source in SOURCES, f"source tidak dikenal: {source}. Pilihan: {list(SOURCES)}"
    kind, repo, desc = SOURCES[source]
    src = _dir("source_hr", tag)
    os.makedirs(src, exist_ok=True)

    # Hitung HANYA berkas milik sumber ini (dinamai `<kind>_<idx>.png`), supaya
    # MENGGABUNG dua dataset ke satu tag tidak membuat pemanggilan kedua
    # terlewati karena mengira kuotanya sudah terpenuhi oleh sumber pertama.
    ada = [f for f in os.listdir(src) if f.startswith(f"{kind}_") and f.endswith(".png")]
    lain = len([f for f in os.listdir(src) if f.endswith(".png")]) - len(ada)
    if ada and (not n or len(ada) >= n):
        print(f"{len(ada)} citra {kind} sudah ada di {src} — dilewati")
        return
    if lain:
        print(f"[prepare] {lain} citra sumber lain sudah ada; {kind} DITAMBAHKAN", flush=True)
    print(f"[prepare] {desc} -> {src}", flush=True)

    if kind == "div2k":
        _prepare_div2k(src, "valid" if source.endswith("valid") else "train")
    else:
        _prepare_hf(src, repo, n or 20000, kind)

    vol.commit()
    print(f"[prepare] selesai: {len([f for f in os.listdir(src) if f.endswith('.png')])} citra")


def _prepare_div2k(src: str, split: str) -> None:
    """Unduh DIV2K. Memakai requests, BUKAN wget: debian_slim tidak memuatnya,
    dan menambahkannya ke apt_install membatalkan cache lapisan pip sehingga
    torch (~2,5 GB) ikut ter-build ulang.

    PNG ditulis LANGSUNG ke Volume. Jangan ekstrak ke /tmp lalu os.rename:
    keduanya filesystem berbeda, rename gagal dengan Errno 18.
    """
    import os
    import zipfile

    import requests

    url = f"https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_{split}_HR.zip"
    zp = "/tmp/div2k.zip"
    print(f"mengunduh {url}", flush=True)
    with requests.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = next_log = 0
        with open(zp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if done >= next_log:
                    print(f"  {done / 1e9:.2f} GB", flush=True)
                    next_log = done + (1 << 27)
    assert not total or done == total, f"unduhan terpotong: {done}/{total} byte"

    n = 0
    with zipfile.ZipFile(zp) as z:
        for member in z.namelist():
            if not member.lower().endswith(".png"):
                continue
            with z.open(member) as fsrc, open(f"{src}/{os.path.basename(member)}", "wb") as fdst:
                fdst.write(fsrc.read())
            n += 1
    assert n, "zip terekstrak tetapi tidak ada PNG"
    os.remove(zp)


def _prepare_hf(src: str, repo: str, n: int, kind: str) -> None:
    """Streaming dari HuggingFace, simpan sebagai PNG.

    Citra di bawah 512 px dilewati: make_pairs memakai --gt_size 512 dengan
    random crop, dan citra lebih kecil akan diabaikan di sana juga.
    """
    from datasets import load_dataset

    ds = load_dataset(repo, split="train", streaming=True)
    kept = 0
    for i, ex in enumerate(ds):
        if kept >= n:
            break
        im = ex.get("image")
        if im is None or min(im.size) < 512:
            continue
        im.convert("RGB").save(f"{src}/{kind}_{kept:06d}.png")
        kept += 1
        if kept % 500 == 0:
            print(f"  {kept}/{n} citra (dari {i + 1} sampel)", flush=True)
            vol.commit()


# --------------------------------------------------------------------------- #
# Fase 2 — pasangan LR/GT
# --------------------------------------------------------------------------- #
@app.function(image=image, gpu=GPU_CHEAP, volumes={VOL: vol}, timeout=6 * 3600)
def make_pairs(gt_size: int = 512, draws: int = 4, limit: int = 0,
               data_tag: str = ""):
    """Sintesis LR memakai degradasi Real-ESRGAN milik repo ini.

    gt_size 512 (bukan 256 seperti notebook) supaya --crop 256 saat training
    benar-benar berfungsi: crop dilewati bila ukurannya >= citra.
    """
    vol.reload()
    cmd = ["python", "fga_integration/make_pairs.py",
           "--hr_dir", _dir("source_hr", data_tag),
           "--out_dir", _dir("pairs", data_tag),
           "--gt_size", str(gt_size), "--draws", str(draws)]
    if limit:
        cmd += ["--limit", str(limit)]
    _sh(*cmd)
    vol.commit()


# --------------------------------------------------------------------------- #
# Fase 3-4 — cache latent
# --------------------------------------------------------------------------- #
@app.function(image=image, gpu=GPU_CACHE, volumes={VOL: vol}, timeout=12 * 3600)
def cache(num_steps: int = 1, limit: int = 0, data_tag: str = ""):
    """Jalankan backbone InvSR yang dibekukan sekali, simpan latent + GT."""
    vol.reload()
    cfg = _write_config(num_steps)
    cmd = ["python", "fga_integration/cache_latents.py",
           "--cfg_path", cfg,
           "--lr_dir", f"{_dir('pairs', data_tag)}/lr",
           "--gt_dir", f"{_dir('pairs', data_tag)}/gt",
           "--out_dir", f"{_dir('cache', data_tag)}/steps{num_steps}",
           "--num_steps", str(num_steps)]
    if limit:
        cmd += ["--limit", str(limit)]
    # Commit BERKALA, bukan hanya di akhir.
    #
    # Caching 3 langkah untuk 40.000 pasang memakan 10-12 jam. Dengan satu
    # commit di akhir, interupsi di jam kesembilan membuang seluruh pekerjaan:
    # tulisan yang belum ter-commit tidak dijamin bertahan saat container mati.
    # Commit tiap 5 menit membatasi kerugian maksimum menjadi 5 menit.
    import subprocess
    import time

    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=REPO)
    last = time.time()
    while proc.poll() is None:
        time.sleep(10)
        if time.time() - last > 300:
            vol.commit()
            last = time.time()
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"cache_latents.py gagal (exit {proc.returncode})")


@app.function(image=image, gpu=GPU_CACHE, volumes={VOL: vol}, timeout=1800)
def gate_roundtrip(num_steps: int = 1, data_tag: str = ""):
    """GATE 1b — konvensi scaling latent.

    cache_latents.py menyimpan latent MENTAH; train_fga.py membaginya dengan
    vae.config.scaling_factor sebelum decode. Kalau konvensi ini tidak cocok,
    FGA akan dilatih untuk mengompensasi bug, bukan untuk menambah detail.
    Hasilnya ditulis sebagai PNG ke Volume — ambil dengan `modal volume get`.
    """
    from pathlib import Path
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL

    vol.reload()
    lat_dir = Path(f"{_dir('cache', data_tag)}/steps{num_steps}/latent")
    paths = sorted(lat_dir.glob("*.npy"))
    assert paths, f"tidak ada latent di {lat_dir} -- jalankan `cache` lebih dulu"

    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-turbo", subfolder="vae", torch_dtype=torch.float32
    ).cuda().eval()
    lat = torch.from_numpy(np.load(paths[0]).astype("float32"))[None].cuda()
    with torch.no_grad():
        rec = vae.decode(lat / vae.config.scaling_factor).sample

    img = ((rec.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0).cpu().numpy()
    out = f"{VOL}/gates/roundtrip.png"
    Path(f"{VOL}/gates").mkdir(exist_ok=True)
    Image.fromarray((img * 255).round().astype("uint8")).save(out)
    vol.commit()
    print(f"latent {tuple(lat.shape)} -> {tuple(rec.shape)} | "
          f"scaling_factor={vae.config.scaling_factor}")
    print(f"LULUS bila gambar ini terlihat wajar (bukan noise abu-abu): {out}")


# --------------------------------------------------------------------------- #
# Fase 6-7 — training
# --------------------------------------------------------------------------- #
@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=24 * 3600)
def train(
    mode: str = "partial",
    iters: int = 10000,
    accum: int = 4,
    batch: int = 1,
    crop: int = 256,
    num_steps: int = 1,
    freq_mode: str = "magnitude",
    freq_cutoff: float = 0.25,
    pixel_type: str = "l1",
    w_pixel: float = 1.0,
    w_freq: float = 1.0,
    w_lpips: float = 0.5,
    lpips_net: str = "alex",
    w_sharp: float = 0.0,
    sharp_ratio: float = 1.0,
    w_gan: float = 0.0,
    d_lr: float = 1e-4,
    d_base: int = 64,
    gan_start: int = 1000,
    select_by: str = "lpips",
    data_tag: str = "",
    inner_dim: int = 64,
    lr: float = 1e-4,
    warmup: int = 500,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    amp: str = "bf16",
    val_size: int = 32,
    split_by: str = "scene",
    val_scenes: int = 8,
    seed: int = 123456,
    log_every: int = 50,
    val_every: int = 500,
    tag: str = "mag",
    overwrite: bool = False,
):
    """Latih modul FGA. Default di sini adalah konfigurasi yang MENDORONG ketajaman.

    freq_mode='magnitude' + select_by='lpips' disengaja. Default skripnya
    ('full' + 'psnr') menghasilkan model yang lebih HALUS dari baseline: loss
    FFT kompleks sensitif fase sehingga meredam detail yang tidak sejajar
    piksel, dan seleksi PSNR memilih varian paling halus di antara semua step.
    Untuk mereproduksi kondisi pembanding itu, panggil dengan
    freq_mode='full' w_freq=0.1 w_lpips=0.0 select_by='psnr' tag='base'.
    """
    vol.reload()
    _guard_empty(f"{VOL}/experiments/fga_{mode}_{tag}", "*.pth", overwrite,
                 "pakai --tag <nama lain>")

    _sh("python", "fga_integration/train_fga.py",
        "--data_dir", f"{_dir('cache', data_tag)}/steps{num_steps}",
        "--mode", mode,
        "--iters", str(iters), "--batch", str(batch), "--accum", str(accum),
        "--crop", str(crop), "--inner_dim", str(inner_dim),
        "--lr", str(lr), "--warmup", str(warmup),
        "--weight_decay", str(weight_decay), "--grad_clip", str(grad_clip),
        "--amp", amp, "--seed", str(seed),
        "--val_size", str(val_size),
        "--split_by", split_by, "--val_scenes", str(val_scenes),
        "--pixel_type", pixel_type,
        "--w_pixel", str(w_pixel), "--w_freq", str(w_freq),
        "--freq_mode", freq_mode, "--freq_cutoff", str(freq_cutoff),
        "--w_lpips", str(w_lpips), "--lpips_net", lpips_net,
        "--w_sharp", str(w_sharp), "--sharp_ratio", str(sharp_ratio),
        "--w_gan", str(w_gan), "--d_lr", str(d_lr),
        "--d_base", str(d_base), "--gan_start", str(gan_start),
        "--select_by", select_by,
        "--val_every", str(val_every), "--save_every", str(val_every),
        "--log_every", str(log_every),
        "--out_dir", f"{VOL}/experiments/fga_{mode}_{tag}")
    vol.commit()


@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=1800)
def gate2(num_steps: int = 1, inner_dim: int = 64, n: int = 4,
          data_tag: str = ""):
    """GATE 2 — verifikasi keempat kriteria lulus secara langsung, tanpa training.

    Kriteria 3 ("loss step 0 setara baseline") tidak bisa dibaca dari log
    training: log pertama baru muncul di step ke-`log_every`, dan tidak ada
    angka baseline untuk dibandingkan. Di sini baseline dihitung eksplisit
    dengan mode="none", lalu dibandingkan terhadap keluaran partial/full yang
    BELUM dilatih.

    Karena `unembed` di-zero-init, delta = conv(bobot 0, bias 0) = tepat 0.0,
    sehingga keluaran harus IDENTIK BIT dengan baseline — bukan sekadar "mirip".
    Selisih bukan-nol berarti zero-init tidak berlaku dan cabang residual sudah
    merusak prior pretrained sejak iterasi pertama.

    Dijalankan di float32 tanpa autocast supaya perbandingannya eksak.
    """
    import sys
    from pathlib import Path

    import numpy as np
    import torch

    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from diffusers import AutoencoderKL
    from fga_integration.patch_decoder import inject_fga

    vol.reload()
    root = Path(f"{_dir('cache', data_tag)}/steps{num_steps}")
    names = sorted(p.stem for p in (root / "latent").glob("*.npy"))[:n]
    assert names, f"cache kosong di {root} — jalankan `cache` lebih dulu"
    print(f"[gate2] menguji {len(names)} sampel dari {root}\n")

    def load(name):
        lat = torch.from_numpy(
            np.load(root / "latent" / f"{name}.npy").astype("float32"))[None].cuda()
        gt = torch.from_numpy(
            np.load(root / "gt" / f"{name}.npy").astype("float32"))[None].cuda() * 2 - 1
        return lat, gt

    def build(mode):
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-turbo", subfolder="vae", torch_dtype=torch.float32
        ).cuda().eval()
        vae.requires_grad_(False)
        # VAE baru untuk tiap mode: inject_fga memodifikasi decoder di tempat
        trainable = inject_fga(vae, mode=mode, inner_dim=inner_dim)
        return vae, sum(p.numel() for p in trainable), sum(p.numel() for p in vae.parameters())

    @torch.no_grad()
    def decode(vae, lat):
        return vae.decode(lat / vae.config.scaling_factor).sample.float()

    # ---------------------------------------------------------------- baseline
    base, _, n_total = build("none")
    ref, l1_base = {}, {}
    for nm in names:
        lat, gt = load(nm)
        ref[nm] = decode(base, lat)
        l1_base[nm] = float((ref[nm].clamp(-1, 1) - gt).abs().mean())
    del base
    torch.cuda.empty_cache()
    mean_base = sum(l1_base.values()) / len(l1_base)
    print(f"[baseline] mode=none | L1 rekonstruksi = {mean_base:.6f} "
          f"| parameter VAE = {n_total:,}\n")

    # ------------------------------------------------------------- dua varian
    hasil = {}
    for mode in ("partial", "full"):
        vae, n_tr, _ = build(mode)
        worst_diff, worst_l1, finite = 0.0, 0.0, True
        for nm in names:
            lat, gt = load(nm)
            rec = decode(vae, lat)
            finite &= bool(torch.isfinite(rec).all())
            worst_diff = max(worst_diff, float((rec - ref[nm]).abs().max()))
            worst_l1 = max(worst_l1,
                           abs(float((rec.clamp(-1, 1) - gt).abs().mean()) - l1_base[nm]))
        hasil[mode] = {"params": n_tr, "pct": 100 * n_tr / n_total,
                       "max_diff": worst_diff, "d_l1": worst_l1, "finite": finite}
        del vae
        torch.cuda.empty_cache()
        print(f"[{mode}] parameter dilatih = {n_tr:,} ({hasil[mode]['pct']:.3f}% dari VAE) "
              f"| max|rec - baseline| = {worst_diff:.3e} "
              f"| selisih L1 = {worst_l1:.3e} | finit = {finite}")

    # -------------------------------------------------------------- keputusan
    p_, f_ = hasil["partial"], hasil["full"]
    cek = [
        ("1. parameter dilatih bukan nol",
         p_["params"] > 0 and f_["params"] > 0,
         f"partial={p_['params']:,} full={f_['params']:,}"),
        ("2. parameter full > partial",
         f_["params"] > p_["params"],
         f"{f_['params']:,} > {p_['params']:,}" if f_["params"] > p_["params"]
         else "SAMA — pemilihan mode rusak, ablasi H3 tidak bermakna"),
        ("3. zero-init: keluaran identik baseline",
         p_["max_diff"] == 0.0 and f_["max_diff"] == 0.0,
         f"max|selisih| partial={p_['max_diff']:.3e} full={f_['max_diff']:.3e} "
         f"(harus tepat 0.0)"),
        ("4. loss finit",
         p_["finite"] and f_["finite"],
         "tidak ada nan/inf" if p_["finite"] and f_["finite"] else "ADA nan/inf"),
    ]
    print("\n" + "=" * 72)
    for label, ok, detail in cek:
        print(f"{'LULUS' if ok else 'GAGAL':6} | {label:42} | {detail}")
    print("=" * 72)
    print("\nCatat kedua jumlah parameter — keduanya masuk tabel hasil tesis.")
    assert all(ok for _, ok, _ in cek), "GATE 2 gagal — jangan lanjut ke training panjang"


# --------------------------------------------------------------------------- #
# Fase 8-9 — inferensi & metrik
# --------------------------------------------------------------------------- #
@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=6 * 3600)
def infer(fga_mode: str = "none", tag: str = "mag", num_steps: int = 1,
          color_fix: str = "", split_from: int = 1, out_name: str = "",
          gain: float = 1.0, scenes: str = "", split_by: str = "scene",
          val_scenes: int = 8, per_scene: int = 0, data_tag: str = "",
          overwrite: bool = False):
    """Jalankan inferensi pada split validasi (yang tidak pernah dilihat FGA).

    `num_steps`  jadwal sampling yang DIPAKAI saat inferensi.
    `split_from` cache yang MENDEFINISIKAN daftar gambar validasi.

    Keduanya dipisah karena split val ditentukan oleh cache tempat model
    dilatih (biasanya steps1). Kalau `num_steps` juga dipakai untuk mencari
    daftar gambar, mengevaluasi di 5 step akan mencari `cache/steps5` yang
    mungkin tidak pernah dibuat — dan lebih buruk lagi, mengevaluasi rezim
    berbeda pada daftar gambar berbeda sehingga angkanya tidak sebanding.

    Nama direktori keluaran menyertakan jumlah step (`baseline_s5`), supaya
    hasil rezim berbeda tidak saling menimpa.

    PERINGATAN TRAIN/TEST MISMATCH
        Checkpoint FGA dilatih pada latent dari SATU jadwal sampling. Menjalankan
        `--num-steps 5` pada checkpoint yang dilatih di steps1 berarti modul itu
        melihat distribusi latent yang belum pernah dilatihkan. Itu eksperimen
        yang sah (menguji ketahanan lintas rezim, H2), tetapi HARUS dilaporkan
        sebagai itu — bukan sebagai "FGA di 5 step". Untuk yang terakhir, cache
        dan latih ulang di --num-steps 5.
    """
    import shutil
    from pathlib import Path

    vol.reload()
    cfg = _write_config(num_steps)

    # Rekonstruksi split val LatentHRDataset: val_size nama pertama (tersortir)
    val_names = _eval_names(split_from, scenes, split_by, val_scenes, 32, per_scene, data_tag)
    n_sc = len({_scene_of(n) for n in val_names})
    print(f"[infer] set evaluasi: {len(val_names)} gambar dari {n_sc} scene"
          + (f" (scene eksplisit: {scenes})" if scenes else f" (split_by={split_by})"),
          flush=True)
    if n_sc < 8:
        print(f"[infer] PERINGATAN: hanya {n_sc} scene. Metrik ketajaman "
              "didominasi konten scene — bandingkan HANYA terhadap kondisi lain "
              "pada scene yang identik.", flush=True)
    if num_steps != split_from:
        print(f"[infer] PERINGATAN: sampling {num_steps} step, tetapi split val "
              f"berasal dari cache steps{split_from}. Checkpoint FGA dilatih di "
              f"steps{split_from} — laporkan ini sebagai uji lintas rezim.", flush=True)
    eval_lr = Path("/tmp/eval/lr")
    eval_lr.mkdir(parents=True, exist_ok=True)
    for n in val_names:
        shutil.copy(f"{_dir('pairs', data_tag)}/lr/{n}.png", eval_lr / f"{n}.png")

    # color_fix masuk ke nama: tanpa ini, run polos dan run wavelet pada mode dan
    # rezim step yang sama akan bertabrakan di direktori yang sama.
    suffix = (f"_s{num_steps}" + (f"_{color_fix}" if color_fix else "")
              + (f"_{_gtag(gain)}" if gain != 1.0 else ""))
    name = out_name or (f"baseline{suffix}" if fga_mode == "none"
                        else f"{fga_mode}_{tag}{suffix}")
    # --sd_path dan --started_ckpt_path WAJIB. inference_invsr.py MENIMPA
    # cache_dir dan ckpt_path dari YAML dengan default './weights' (relatif ke
    # /repo, yang read-only di container), sehingga tanpa keduanya ia mencoba
    # mengunduh ulang sd-turbo ~2,5 GB setiap run -- atau langsung gagal menulis.
    _guard_empty(f"{VOL}/out/{name}", "*.png", overwrite,
                 "pakai --out-name <nama lain>, atau --tag yang berbeda")

    cmd = ["python", "inference_invsr.py",
           "-i", str(eval_lr), "-o", f"{VOL}/out/{name}",
           "--cfg_path", cfg, "-n", str(num_steps),
           "--sd_path", f"{VOL}/models",
           "--started_ckpt_path", f"{VOL}/weights/noise_predictor_sd_turbo_v5.pth",
           "--fga_mode", fga_mode]
    if fga_mode != "none":
        cmd += ["--fga_ckpt",
                f"{VOL}/experiments/fga_{fga_mode}_{tag}/fga_{fga_mode}_best.pth"]
    if color_fix:
        cmd += ["--color_fix", color_fix]
    if fga_mode != "none":
        cmd += ["--fga_gain", str(gain)]
    _sh(*cmd)

    # GATE 3 — GT juga disalin supaya `metrics` punya referensi
    gt_dir = Path(f"{VOL}/eval/gt")
    gt_dir.mkdir(parents=True, exist_ok=True)
    for n in val_names:
        shutil.copy(f"{_dir('pairs', data_tag)}/gt/{n}.png", gt_dir / f"{n}.png")
    vol.commit()


@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=6 * 3600)
def infer_testset(testset: str, fga_mode: str = "none", tag: str = "v2.1",
                  num_steps: int = 1, color_fix: str = "", gain: float = 1.0,
                  out_name: str = "", overwrite: bool = False):
    """Inferensi pada set uji eksternal: /vol/testsets/<testset>/lq.

    Berbeda dari `infer`, set ini tidak berasal dari data training, jadi tidak
    ada split yang perlu direkonstruksi dan tidak ada GT yang disalin — GT
    (bila ada) dibaca `metrics --testset` langsung dari /vol/testsets/<testset>/gt.

    Protokol paper InvSR: --color-fix wavelet untuk ImageNet-Test dan RealSR,
    tanpa color fix untuk RealSet80. Terapkan setelan yang SAMA pada baseline
    dan FGA, kalau tidak selisihnya ikut mengukur color fix.

    Keluaran: /vol/out/<testset>_<baseline|mode_tag>_s<N>[_<color_fix>][_g<gain>]
    """
    from pathlib import Path

    vol.reload()
    lq = Path(f"{VOL}/testsets/{testset}/lq")
    n_lq = len([p for p in lq.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]) \
        if lq.is_dir() else 0
    if not n_lq:
        raise FileNotFoundError(
            f"tidak ada citra di {lq}. Unggah dulu, mis.:\n"
            f"  modal volume put ifga-sr <folder-lokal>/lq /testsets/{testset}/lq\n"
            f"lalu cek: modal volume ls ifga-sr /testsets/{testset}")
    print(f"[infer_testset] {testset}: {n_lq} citra LR | mode={fga_mode} | "
          f"{num_steps} langkah | color_fix={color_fix or '-'}", flush=True)

    cfg = _write_config(num_steps)
    suffix = (f"_s{num_steps}" + (f"_{color_fix}" if color_fix else "")
              + (f"_{_gtag(gain)}" if gain != 1.0 else ""))
    name = out_name or (f"{testset}_baseline{suffix}" if fga_mode == "none"
                        else f"{testset}_{fga_mode}_{tag}{suffix}")
    _guard_empty(f"{VOL}/out/{name}", "*.png", overwrite,
                 "pakai --out-name <nama lain>, atau --tag yang berbeda")

    # --sd_path dan --started_ckpt_path wajib; lihat komentar di `infer`.
    cmd = ["python", "inference_invsr.py",
           "-i", str(lq), "-o", f"{VOL}/out/{name}",
           "--cfg_path", cfg, "-n", str(num_steps),
           "--sd_path", f"{VOL}/models",
           "--started_ckpt_path", f"{VOL}/weights/noise_predictor_sd_turbo_v5.pth",
           "--fga_mode", fga_mode]
    if fga_mode != "none":
        cmd += ["--fga_ckpt",
                f"{VOL}/experiments/fga_{fga_mode}_{tag}/fga_{fga_mode}_best.pth",
                "--fga_gain", str(gain)]
    if color_fix:
        cmd += ["--color_fix", color_fix]
    # Commit berkala: ImageNet-Test berisi 3.000 citra
    _sh_commit(*cmd)
    print(f"[infer_testset] -> /vol/out/{name}", flush=True)


@app.function(image=metrics_image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=4 * 3600)
def metrics(name: str = "baseline", overwrite: bool = False, testset: str = "",
            maniqa: bool = False):
    """Metrik untuk /vol/out/<name>.

    Tanpa --testset: metrik referensi terhadap GT split validasi (/vol/eval/gt).
    Dengan --testset: GT dari /vol/testsets/<testset>/gt. Bila folder itu tidak
    ada (mis. RealSet80, citra nyata tanpa pasangan), yang dihitung hanya metrik
    NON-referensi.

    Selalu menulis /vol/out/metrics_<name>.log (rata-rata) dan .csv (per gambar,
    masukan scripts/stat_tests.py). --maniqa menambah MANIQA.
    """
    from pathlib import Path

    vol.reload()
    _guard_empty(f"{VOL}/out", f"metrics_{name}.log", overwrite,
                 "pakai --name yang berbeda")
    gt = f"{VOL}/testsets/{testset}/gt" if testset else f"{VOL}/eval/gt"
    log = f"{VOL}/out/metrics_{name}.log"
    csv = f"{VOL}/out/metrics_{name}.csv"
    extra = ["--maniqa", "true"] if maniqa else []

    if Path(gt).is_dir() and any(Path(gt).iterdir()):
        # --bs 1 + CSV: nilai per gambar. Rata-rata yang tercetak tidak berubah.
        _sh("python", "scripts/cal_metrics_ref.py",
            "--gt_dir", gt, "--sr_dir", f"{VOL}/out/{name}",
            "--log_name", log, "--bs", "1", "--per_image_csv", csv, *extra)
    elif testset:
        print(f"[metrics] {gt} tidak ada -> hanya metrik non-referensi", flush=True)
        _sh("python", "scripts/cal_metrics_nonref.py",
            "--indir", f"{VOL}/out/{name}",
            "--log_name", log, "--bs", "1", "--per_image_csv", csv, *extra)
    else:
        raise FileNotFoundError(f"{gt} kosong — jalankan `infer` baseline lebih dulu")
    vol.commit()


@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=6 * 3600)
def sweep_gain(mode: str = "partial", tag: str = "v2", num_steps: int = 1,
               split_from: int = 1, color_fix: str = "",
               gains: str = "-1,-0.5,0,0.5,1", scenes: str = "",
               split_by: str = "scene", val_scenes: int = 8,
               per_scene: int = 0, data_tag: str = "", overwrite: bool = False):
    """Sapu gain cabang residual FGA pada SATU checkpoint, tanpa training ulang.

    Modul terlatih terbukti mempelajari operator high-pass yang mengurangkan
    detail (korelasi -0.59 terhadap highpass(baseline)). Karena itu gain bekerja
    sebagai kendali ketajaman langsung:
        gain 0   -> baseline persis (delta dilewati)
        gain 1   -> perilaku terlatih
        gain <0  -> unsharp mask, secara prinsip LEBIH tajam dari baseline

    Fungsi ini menjalankan inferensi untuk setiap gain lalu mencetak varians
    Laplacian tiap kondisi berikut GT sebagai acuan, sehingga kamu langsung
    mendapat kurva ketajaman-versus-gain dalam satu perintah.

    PERINGATAN TAFSIR
        Gain negatif memperkuat SELURUH komponen high-pass baseline — termasuk
        artefak (pola herringbone pada citra gunung). Varians Laplacian akan
        naik; belum tentu CLIPIQA/MUSIQ ikut naik. Jalankan `metrics` pada gain
        terbaik sebelum menyimpulkan apa pun soal kualitas.
    """
    import shutil
    from pathlib import Path

    vol.reload()
    cfg = _write_config(num_steps)
    ckpt = f"{VOL}/experiments/fga_{mode}_{tag}/fga_{mode}_best.pth"
    assert Path(ckpt).exists(), f"checkpoint tidak ada: {ckpt}"

    # Set evaluasi yang sama untuk semua gain
    val_names = _eval_names(split_from, scenes, split_by, val_scenes, 32, per_scene, data_tag)
    print(f"[sweep] {len(val_names)} gambar dari "
          f"{len({_scene_of(n) for n in val_names})} scene", flush=True)
    eval_lr = Path("/tmp/eval/lr")
    eval_lr.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(f"{VOL}/eval/gt")
    gt_dir.mkdir(parents=True, exist_ok=True)
    for n in val_names:
        shutil.copy(f"{_dir('pairs', data_tag)}/lr/{n}.png", eval_lr / f"{n}.png")
        shutil.copy(f"{_dir('pairs', data_tag)}/gt/{n}.png", gt_dir / f"{n}.png")

    cf = f"_{color_fix}" if color_fix else ""
    vals = [float(g.strip()) for g in gains.split(",")]
    hasil = []

    for g in vals:
        name = f"{mode}_{tag}_s{num_steps}{cf}_{_gtag(g)}"
        out = f"{VOL}/out/{name}"
        if not (Path(out).exists() and list(Path(out).glob("*.png"))) or overwrite:
            cmd = ["python", "inference_invsr.py",
                   "-i", str(eval_lr), "-o", out,
                   "--cfg_path", cfg, "-n", str(num_steps),
                   "--sd_path", f"{VOL}/models",
                   "--started_ckpt_path",
                   f"{VOL}/weights/noise_predictor_sd_turbo_v5.pth",
                   "--fga_mode", mode, "--fga_ckpt", ckpt, "--fga_gain", str(g)]
            if color_fix:
                cmd += ["--color_fix", color_fix]
            _sh(*cmd)
        else:
            print(f"[sweep] {name} sudah ada, dilewati", flush=True)
        hasil.append((g, name, _lap_var(out)))

    # WAJIB memfilter dengan val_names: /vol/eval/gt MENUMPUK dari setiap
    # pemanggilan infer sebelumnya, jadi mengukur seluruh direktori mencampur
    # split yang berbeda dan membuat kolom "vs GT" salah.
    gt = _lap_var(str(gt_dir), val_names)
    base = next((v for g, _, v in hasil if g == 0.0), None)
    vol.commit()

    print("\n" + "=" * 64)
    print(f"{'gain':>6}  {'var Laplacian':>14}  {'vs GT':>7}  {'vs gain=0':>10}")
    print(f"{'GT':>6}  {gt:14.6f}  {'0%':>7}  {'':>10}")
    for g, _, v in hasil:
        vs_gt = f"{100 * (v / gt - 1):+.0f}%"
        vs_b = f"{100 * (v / base - 1):+.0f}%" if base else "-"
        print(f"{g:>6}  {v:14.6f}  {vs_gt:>7}  {vs_b:>10}")
    print("=" * 64)
    print("gain=0 adalah baseline persis. Cari gain dengan varians Laplacian")
    print("terdekat ke GT, lalu jalankan `metrics` pada nama direktorinya.")
    for g, name, _ in hasil:
        print(f"  gain {g:>5} -> out/{name}")


@app.function(image=image, volumes={VOL: vol}, timeout=600)
def gate_diff(tags: str = "partial_mag,full_mag", baseline: str = "baseline"):
    """GATE 3 — keluaran varian HARUS berbeda dari baseline.

    Nilai 0.0 berarti bobot FGA tidak sampai ke model, dan seluruh metrik
    hilirnya hanya duplikat baseline -- terlihat seperti "FGA tidak berpengaruh"
    padahal itu bug wiring.
    """
    import os
    import numpy as np
    from PIL import Image

    vol.reload()
    base_dir = f"{VOL}/out/{baseline}"
    base = sorted(os.listdir(base_dir))
    assert base, "baseline belum dijalankan"

    def load(d, n):
        return np.asarray(Image.open(os.path.join(d, n))).astype(np.float64)

    for tag in tags.split(","):
        d = f"{VOL}/out/{tag}"
        if not os.path.isdir(d):
            print(f"{tag:16} | BELUM DIJALANKAN")
            continue
        diffs = [np.abs(load(d, n) - load(base_dir, n)).mean()
                 for n in base if os.path.exists(os.path.join(d, n))]
        m = float(np.mean(diffs))
        print(f"{tag:16} | mean abs diff vs baseline = {m:.4f} (skala 0-255) | "
              f"{'GAGAL -- checkpoint tidak termuat' if m == 0.0 else 'OK'}")


# --------------------------------------------------------------------------- #
# Bab III — overhead komputasi (3.8) dan round-trip VAE (3.2)
# --------------------------------------------------------------------------- #
# L40S tetap, bukan GPU_TRAIN: `full` tidak muat di L4 untuk LR besar, dan
# ketiga varian WAJIB diukur di GPU yang sama agar waktunya sebanding.
@app.function(image=image, gpu="L40S", volumes={VOL: vol}, timeout=3600)
def overhead(tag: str = "v2.1m40", realsr_image: str = "", imagenet_image: str = "",
             color_fix: str = "wavelet", warmup: int = 3, repeat: int = 20,
             overwrite: bool = False):
    """Parameter, GFLOPs, waktu per citra, dan VRAM puncak untuk none/partial/full.

    Citra uji: satu LR ImageNet-Test (128x128, satu patch) dan satu LR RealSR-V3
    (besar, lewat chopping). Default = berkas pertama setelah diurutkan; ganti
    dengan --imagenet-image / --realsr-image (nama berkas saja).

    Keluaran: /vol/out/overhead_<tag>/overhead.md dan overhead.json
    """
    from pathlib import Path

    vol.reload()
    out = f"{VOL}/out/overhead_{tag}"
    _guard_empty(out, "overhead.json", overwrite, "pakai --tag lain")

    def pick(testset, name):
        d = Path(f"{VOL}/testsets/{testset}/lq")
        files = sorted(p for p in d.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        assert files, f"tidak ada citra di {d}"
        if name:
            hit = [p for p in files if p.name == name]
            assert hit, f"{name} tidak ada di {d}"
            return str(hit[0])
        return str(files[0])

    ck = lambda m: f"{VOL}/experiments/fga_{m}_{tag}/fga_{m}_best.pth"
    for m in ("partial", "full"):
        assert Path(ck(m)).exists(), f"checkpoint tidak ada: {ck(m)}"

    cfg = _write_config(1)
    _sh("python", "scripts/overhead.py",
        "--cfg_path", cfg, "--sd_path", f"{VOL}/models",
        "--started_ckpt_path", f"{VOL}/weights/noise_predictor_sd_turbo_v5.pth",
        "--ckpt_partial", ck("partial"), "--ckpt_full", ck("full"),
        "--images", pick("ImageNet-Test", imagenet_image), pick("RealSR-V3", realsr_image),
        "--color_fix", color_fix, "--warmup", str(warmup), "--repeat", str(repeat),
        "--out_dir", out)
    vol.commit()
    print(f"[overhead] -> {out}/overhead.md", flush=True)


@app.function(image=image, gpu=GPU_TRAIN, volumes={VOL: vol}, timeout=3 * 3600)
def roundtrip(tags: str = "v2.1m40", n: int = 100, tile: int = 512, tile_bs: int = 4,
              save_png: int = 4, overwrite: bool = False):
    """Round-trip VAE pada 100 HR DIV2K validation: baseline lalu FGA terpasang.

    `tags` satu atau lebih tag checkpoint dipisah koma, mis. "v2.1m40,v2.1m40nolp";
    tiap tag menambah kondisi partial dan full. HR DIV2K diunduh otomatis ke
    /vol/div2k_valid_hr bila belum ada.

    Keluaran: /vol/out/roundtrip_DIV2K/ (roundtrip_<kondisi>.csv, roundtrip_curve.csv,
    roundtrip.md, png_<kondisi>/)
    """
    import os
    from pathlib import Path

    vol.reload()
    out = f"{VOL}/out/roundtrip_DIV2K"
    _guard_empty(out, "roundtrip.md", overwrite, "hapus foldernya atau pakai --overwrite")

    hr = f"{VOL}/div2k_valid_hr"
    os.makedirs(hr, exist_ok=True)
    if not any(Path(hr).glob("*.png")):
        print("[roundtrip] mengunduh DIV2K validation HR", flush=True)
        _prepare_div2k(hr, "valid")
        vol.commit()

    conds = ["none"]
    for t in [x.strip() for x in tags.split(",") if x.strip()]:
        for m in ("partial", "full"):
            ck = f"{VOL}/experiments/fga_{m}_{t}/fga_{m}_best.pth"
            assert Path(ck).exists(), f"checkpoint tidak ada: {ck}"
            conds.append(f"{m}={ck}")

    _sh_commit("python", "scripts/roundtrip_vae.py",
               "--hr_dir", hr, "--out_dir", out, "--conds", ",".join(conds),
               "--n", str(n), "--tile", str(tile), "--tile_bs", str(tile_bs),
               "--save_png", str(save_png))
    print(f"[roundtrip] -> {out}/roundtrip.md", flush=True)


@app.function(image=metrics_image, cpu=8, volumes={VOL: vol}, timeout=2 * 3600)
def frc_curves(testset: str = "ImageNet-Test", tags: str = "v2.1m40,v2.1m40nolp",
               suffix: str = "_s1_wavelet", overwrite: bool = False):
    """Kurva FRC rata-rata per kondisi pada satu set uji ber-GT (PLAN_BAB3 2.3, Bab III 3.5).

    Kondisi: baseline + partial/full untuk tiap tag. Folder SR yang dibaca:
    /vol/out/<testset>_baseline<suffix> dan /vol/out/<testset>_<mode>_<tag><suffix>.
    CPU saja, tanpa GPU.

    Keluaran: /vol/out/frc_curve_<testset>.csv
    """
    from pathlib import Path

    vol.reload()
    _guard_empty(f"{VOL}/out", f"frc_curve_{testset}.csv", overwrite, "pakai --overwrite")
    gt = f"{VOL}/testsets/{testset}/gt"
    assert Path(gt).is_dir(), f"GT tidak ada: {gt}"

    srs = [f"baseline={VOL}/out/{testset}_baseline{suffix}"]
    for t in [x.strip() for x in tags.split(",") if x.strip()]:
        lab = "" if t == "v2.1m40" else "_" + t.replace("v2.1m40", "")
        for m in ("partial", "full"):
            srs.append(f"{m}{lab}={VOL}/out/{testset}_{m}_{t}{suffix}")
    for s in srs:
        d = s.split("=", 1)[1]
        assert Path(d).is_dir(), f"folder SR tidak ada: {d}"

    _sh("python", "scripts/frc_curves.py", "--gt_dir", gt, "--sr", *srs,
        "--out", f"{VOL}/out/frc_curve_{testset}.csv")
    vol.commit()
