#!/usr/bin/env python
# -*- coding:utf-8 -*-
# Power by Zongsheng Yue 2022-08-13 21:37:58

'''
Calculate PSNR, SSIM, LPIPS, and NIQE.
'''

import sys
from pathlib import Path

import os
import math
import lpips
sys.path.append(str(Path(__file__).resolve().parent))
import _numpy2_compat  # noqa: F401  -- harus sebelum `import pyiqa`
import pyiqa
import torch
import argparse
from einops import rearrange
from loguru import logger as base_logger

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import util_image
from utils.util_opts import str2bool
from datapipe.datasets import BaseData

parser = argparse.ArgumentParser()
parser.add_argument("--bs", type=int, default=16, help="Batch size")
parser.add_argument("--gt_dir", type=str, default="", help="Path to save the HQ images")
parser.add_argument("--sr_dir", type=str, default="", help="Path to save the SR images")
parser.add_argument("--log_name", type=str, default='metrics.log', help="Logging path")
parser.add_argument("--test_y_channel", type=str2bool, default='true', help="Y channel for PSNR and SSIM")
parser.add_argument("--fid", type=str2bool, default='false', help="Calculating FID")
parser.add_argument("--niqe", type=str2bool, default='false', help="Calculating NIQE")
parser.add_argument("--dists", type=str2bool, default='false', help="Calculating DISTS")
parser.add_argument("--maniqa", type=str2bool, default='false', help="Calculating MANIQA")
parser.add_argument("--pi", type=str2bool, default='false', help="Calculating PI")
parser.add_argument("--tocpu", type=str2bool, default='false', help="Moving model to CPU")
parser.add_argument("--per_image_csv", type=str, default='',
                    help="Tulis metrik PER GAMBAR ke CSV ini (untuk uji statistik). "
                         "Mewajibkan --bs 1: pada bs>1 nilai yang dihitung adalah rata-rata "
                         "batch, bukan nilai per gambar.")
args = parser.parse_args()

# setting logger
log_path = str(Path(args.sr_dir).parent / f'{args.log_name}')
logger = base_logger
logger.remove()
logger.add(log_path, format="{time:YYYY-MM-DD(HH:mm:ss)}: {message}", mode='w', level='INFO')
logger.add(sys.stderr, format="{message}", level='INFO')
logger.info(f"Ground truth: {args.gt_dir}")
logger.info(f"SR result: {args.sr_dir}")

if args.test_y_channel:
    psnr_metric = pyiqa.create_metric('psnr', test_y_channel=True, color_space='ycbcr')
    ssim_metric = pyiqa.create_metric('ssim', test_y_channel=True, color_space='ycbcr')
else:
    psnr_metric = pyiqa.create_metric('psnr', test_y_channel=False, color_space='rgb')
    ssim_metric = pyiqa.create_metric('ssim', test_y_channel=False, color_space='rgb')
if args.fid:
    fid_metric = pyiqa.create_metric('fid')
if args.niqe:
    niqe_metric = pyiqa.create_metric('niqe')
if args.dists:
    dists_metric = pyiqa.create_metric('dists')
if args.maniqa:
    maniqa_metric = pyiqa.create_metric('maniqa')
if args.pi:
    pi_metric = pyiqa.create_metric('pi')
# Perangkat dipilih otomatis supaya skrip ini jalan di luar mesin ber-CUDA.
# `--tocpu` yang sudah ada hanya memindahkan CLIPIQA dan MUSIQ; LPIPS dan tensor
# datanya tetap menuntut CUDA, sehingga di mesin tanpa GPU NVIDIA skrip gagal
# sebelum sempat menghitung apa pun.
#
# MPS (Apple Silicon) tidak default: dukungan operator pada lpips dan pyiqa
# belum lengkap dan gagalnya senyap. Paksakan dengan IFGA_DEVICE=mps.
DEV = os.environ.get("IFGA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
print(f"[metrics] perangkat: {DEV}")


def frc_bands(sr, gt, eps=1e-12):
    """Fourier Ring Correlation antara batch SR dan GT.

    Mengembalikan (AUC, pita_rendah, pita_menengah, pita_tinggi).

    MENGAPA METRIK INI ADA
        PSNR dan SSIM didominasi komponen frekuensi rendah — spektrum citra
        natural meluruh ~1/f, sehingga kesalahan pada detail halus nyaris tidak
        memengaruhi keduanya. FRC menghitung korelasi per cincin frekuensi
        dengan bobot SAMA tiap cincin, jadi ia langsung menjawab pertanyaan
        penelitian ini: sampai frekuensi berapa rekonstruksi tetap setia.

        FRC(q) = Re[ sum F_sr * conj(F_gt) ] / sqrt( sum|F_sr|^2 * sum|F_gt|^2 )

        Rentang [-1, 1]. DC dilewati karena selalu berkorelasi sempurna.
        Pita 'tinggi' yang paling relevan untuk rekonstruksi detail.
    """
    lum = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    A = torch.fft.fft2(lum(sr).double())
    B = torch.fft.fft2(lum(gt).double())
    h, w = A.shape[-2:]
    fy = torch.fft.fftfreq(h, device=A.device) * h
    fx = torch.fft.fftfreq(w, device=A.device) * w
    ring = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).long().flatten()
    qmax = min(h, w) // 2
    nb = int(ring.max().item()) + 1

    def acc(v):                                    # jumlahkan per cincin
        out = torch.zeros(v.shape[0], nb, dtype=v.dtype, device=v.device)
        return out.index_add_(1, ring, v.flatten(1))

    num, d1, d2 = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    curve = num[:, 1:qmax + 1] / (torch.sqrt(d1[:, 1:qmax + 1] * d2[:, 1:qmax + 1]) + eps)

    f = torch.arange(1, qmax + 1, device=curve.device).double() / qmax
    band = lambda lo, hi: curve[:, (f >= lo) & (f < hi)].mean().item()
    return (curve.mean().item(), band(0, 1 / 3), band(1 / 3, 2 / 3), band(2 / 3, 1.001))


def frc64(sr, gt, n_rings=64, top_frac=0.25, eps=1e-12):
    """FRC dengan protokol proposal (Bab II 2.6, mengikuti Choi et al. 2025).

    Mengembalikan (FRC64_AUC, FRC64_TOP25).

    BEDANYA DENGAN frc_bands()
        frc_bands() memakai satu cincin per 1 piksel jari-jari (±256 cincin untuk
        citra 512) lalu merata-rata per sepertiga rentang frekuensi.
        Di sini spektrum di dalam lingkaran Nyquist (tanpa DC) dibagi menjadi
        `n_rings` = 64 cincin konsentris yang masing-masing berisi jumlah titik
        frekuensi kurang lebih SAMA. Batas cincinnya adalah kuantil jari-jari,
        sehingga cincin luar lebih tipis daripada cincin dalam.

        FRC64_AUC   : rata-rata korelasi 64 cincin (bobot sama per cincin)
        FRC64_TOP25 : rata-rata 25% cincin terluar (16 cincin), yaitu pita yang
                      menurut proposal membedakan antarmetode (tekstur, detail).
    """
    lum = lambda x: 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    A = torch.fft.fft2(lum(sr).double()).flatten(1)
    B = torch.fft.fft2(lum(gt).double()).flatten(1)
    h, w = sr.shape[-2:]
    fy = torch.fft.fftfreq(h, device=A.device).double() * h
    fx = torch.fft.fftfreq(w, device=A.device).double() * w
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).flatten()
    qmax = min(h, w) // 2
    keep = (r > 0) & (r <= qmax)                   # tanpa DC, tanpa sudut spektrum
    rk = r[keep]
    # batas cincin = kuantil jari-jari; sort dipakai karena torch.quantile
    # menolak masukan > 16 juta elemen (citra HR RealSR bisa mendekati itu)
    rs = torch.sort(rk).values
    idx = (torch.arange(1, n_rings, device=rk.device) * rs.numel()) // n_rings
    edges = rs[idx]
    ring = torch.bucketize(rk, edges, right=True)  # 0 .. n_rings-1
    A, B = A[:, keep], B[:, keep]

    def acc(v):
        out = torch.zeros(v.shape[0], n_rings, dtype=v.dtype, device=v.device)
        return out.index_add_(1, ring, v)

    num, d1, d2 = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    curve = num / (torch.sqrt(d1 * d2) + eps)
    n_top = max(1, int(round(n_rings * top_frac)))
    return curve.mean().item(), curve[:, -n_top:].mean().item()


loss_fn_vgg = lpips.LPIPS(net='vgg').to(DEV)
loss_fn_alex = lpips.LPIPS(net='alex').to(DEV)
if args.tocpu:
    clipiqa_metric = pyiqa.create_metric('clipiqa').to('cpu')
    musiq_metric = pyiqa.create_metric('musiq').to('cpu')
else:
    clipiqa_metric = pyiqa.create_metric('clipiqa')
    musiq_metric = pyiqa.create_metric('musiq')

dataset = BaseData(
        dir_path=args.sr_dir,
        transform_type='default',
        transform_kwargs={'mean': 0.0, 'std': 1.0},
        extra_dir_path=args.gt_dir,
        extra_transform_type='default',
        extra_transform_kwargs={'mean': 0.0, 'std': 1.0},
        need_path=True,
        im_exts=['png', 'jpg'],
        recursive=False,
        )
dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.bs,
        shuffle=False,
        drop_last=False,
        num_workers=0
        )
logger.info(f'Number of images: {len(dataset)}')

metrics = {
        'PSNR': 0,
        'SSIM': 0,
        'LPIPS_VGG': 0,
        'LPIPS_ALEX': 0,
        'CLIPIQA': 0,
        'MUSIQ': 0,
        'FRC_AUC': 0,
        'FRC_LOW': 0,
        'FRC_MID': 0,
        'FRC_HIGH': 0,
        'FRC64_AUC': 0,
        'FRC64_TOP25': 0,
        }
if args.niqe:
    metrics['NIQE'] = 0
if args.dists:
    metrics['DISTS'] = 0
if args.maniqa:
    metrics['MANIQA'] = 0
if args.pi:
    metrics['PI'] = 0
per_image = []
if args.per_image_csv and args.bs != 1:
    raise SystemExit("--per_image_csv mewajibkan --bs 1 (pada bs>1 yang tersedia hanya "
                     "rata-rata batch, bukan nilai per gambar)")
for ii, data in enumerate(dataloader):
    im_sr = data['image'].to(DEV)  # N x h x w x 3, [0,1]
    im_gt = data['gt'].to(DEV)     # N x h x w x 3, [0,1]
    current_bs = im_sr.shape[0]

    if not (im_sr.shape == im_gt.shape):
        height = min(im_sr.shape[-2], im_gt.shape[-2])
        width = min(im_sr.shape[-1], im_gt.shape[-1])
        im_sr = im_sr[:, :, :height, :width]
        im_gt = im_gt[:, :, :height, :width]

    current_psnr = psnr_metric(im_sr, im_gt).mean().item()
    current_ssim = ssim_metric(im_sr, im_gt).mean().item()
    current_lpips_vgg = loss_fn_vgg(
            (im_gt - 0.5) / 0.5,
            (im_sr - 0.5) / 0.5,
            ).mean().item()
    current_lpips_alex = loss_fn_alex(
            (im_gt - 0.5) / 0.5,
            (im_sr - 0.5) / 0.5,
            ).mean().item()
    current_frc, current_frc_lo, current_frc_mid, current_frc_hi = frc_bands(im_sr, im_gt)
    current_frc64, current_frc64_top = frc64(im_sr, im_gt)
    if args.tocpu:
        current_clipiqa = clipiqa_metric(im_sr.cpu()).mean().item()
        current_musiq = musiq_metric(im_sr.cpu()).mean().item()
    else:
        current_clipiqa = clipiqa_metric(im_sr).mean().item()
        current_musiq = musiq_metric(im_sr).mean().item()
    if args.niqe:
        current_niqe = niqe_metric(im_sr).mean().item()
    if args.dists:
        current_dists = dists_metric(im_sr, im_gt).mean().item()
    if args.maniqa:
        current_maniqa = maniqa_metric(im_sr).mean().item()
    if args.pi:
        current_pi = pi_metric(im_sr).mean().item()

    if args.per_image_csv:
        row = {'name': Path(data['path'][0]).stem,
               'PSNR': current_psnr, 'SSIM': current_ssim,
               'LPIPS_VGG': current_lpips_vgg, 'LPIPS_ALEX': current_lpips_alex,
               'CLIPIQA': current_clipiqa, 'MUSIQ': current_musiq,
               'FRC_AUC': current_frc, 'FRC_LOW': current_frc_lo,
               'FRC_MID': current_frc_mid, 'FRC_HIGH': current_frc_hi,
               'FRC64_AUC': current_frc64, 'FRC64_TOP25': current_frc64_top}
        if args.niqe:
            row['NIQE'] = current_niqe
        if args.dists:
            row['DISTS'] = current_dists
        if args.maniqa:
            row['MANIQA'] = current_maniqa
        if args.pi:
            row['PI'] = current_pi
        per_image.append(row)

    if (ii+1) % 30 == 0:
        log_str = ('Processing: {:03d}/{:03d}, PSNR={:5.2f}, LPIPS={:6.4f}/{:6.4f}, CLIPIQA={:6.4f}, MUSIQ={:6.4f}'.format(
                        ii+1,
                        math.ceil(len(dataset) /args.bs),
                        current_psnr,
                        current_lpips_vgg,
                        current_lpips_alex,
                        current_clipiqa,
                        current_musiq,
                        ))
        logger.info(log_str)

    metrics['PSNR'] += current_psnr * current_bs
    metrics['SSIM'] += current_ssim * current_bs
    metrics['LPIPS_VGG'] += current_lpips_vgg * current_bs
    metrics['LPIPS_ALEX'] += current_lpips_alex * current_bs
    metrics['CLIPIQA'] += current_clipiqa * current_bs
    metrics['MUSIQ'] += current_musiq * current_bs
    metrics['FRC_AUC'] += current_frc * current_bs
    metrics['FRC_LOW'] += current_frc_lo * current_bs
    metrics['FRC_MID'] += current_frc_mid * current_bs
    metrics['FRC_HIGH'] += current_frc_hi * current_bs
    metrics['FRC64_AUC'] += current_frc64 * current_bs
    metrics['FRC64_TOP25'] += current_frc64_top * current_bs
    if args.niqe:
        metrics['NIQE'] += current_niqe * current_bs
    if args.dists:
        metrics['DISTS'] += current_dists * current_bs
    if args.maniqa:
        metrics['MANIQA'] += current_maniqa * current_bs
    if args.pi:
        metrics['PI'] += current_pi * current_bs

for key in metrics.keys():
    metrics[key] /= len(dataset)

if args.per_image_csv:
    import csv
    with open(args.per_image_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(sorted(per_image, key=lambda r: r['name']))
    logger.info(f"Metrik per gambar ({len(per_image)} baris) -> {args.per_image_csv}")

if args.fid:
    metrics['FID'] = fid_metric(args.sr_dir, args.gt_dir)

logger.info(f"MEAN PSNR: {metrics['PSNR']:5.2f}")
logger.info(f"MEAN SSIM: {metrics['SSIM']:6.4f}")
logger.info(f"MEAN LPIPS(VGG): {metrics['LPIPS_VGG']:6.4f}")
logger.info(f"MEAN LPIPS(ALEX): {metrics['LPIPS_ALEX']:6.4f}")
logger.info(f"MEAN CLIPIQA: {metrics['CLIPIQA']:6.4f}")
logger.info(f"MEAN MUSIQ: {metrics['MUSIQ']:6.4f}")
logger.info(f"MEAN FRC-AUC: {metrics['FRC_AUC']:6.4f}")
logger.info(f"MEAN FRC rendah: {metrics['FRC_LOW']:6.4f}")
logger.info(f"MEAN FRC menengah: {metrics['FRC_MID']:6.4f}")
logger.info(f"MEAN FRC tinggi: {metrics['FRC_HIGH']:6.4f}")
logger.info(f"MEAN FRC64-AUC: {metrics['FRC64_AUC']:6.4f}")
logger.info(f"MEAN FRC64 25% teratas: {metrics['FRC64_TOP25']:6.4f}")
if args.fid:
    logger.info(f"MEAN FID: {metrics['FID']:6.2f}")
if args.niqe:
    logger.info(f"MEAN NIQE: {metrics['NIQE']:7.4f}")
if args.dists:
    logger.info(f"MEAN DISTS: {metrics['DISTS']:6.4f}")
if args.maniqa:
    logger.info(f"MEAN MANIQA: {metrics['MANIQA']:6.4f}")
if args.pi:
    logger.info(f"MEAN PI: {metrics['PI']:7.4f}")

