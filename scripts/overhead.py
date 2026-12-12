#!/usr/bin/env python
"""overhead.py — biaya komputasi FGA (PLAN_BAB3 tugas 1.1, Bab III 3.8).

Mengukur, untuk fga_mode none / partial / full, dengan pipeline InvSR yang SAMA
persis dengan inferensi (konfigurasi dibangun lewat inference_invsr.get_configs):

  Parameter FGA     jumlah numel bobot `.fga.` di VAE
  GFLOPs decoder    torch.utils.flop_counter pada vae.decode satu latent 64x64
                    (= satu patch LR 128 -> HR 512, ukuran patch chopping InvSR)
  GFLOPs pipeline   flop counter pada sample_func untuk satu LR 128x128
  Waktu decoder     vae.decode satu latent 64x64, CUDA event
  Waktu per citra   sample_func end-to-end (termasuk chopping, color fix,
                    salin ke CPU), CUDA event, `--warmup` + `--repeat`
  VRAM puncak       torch.cuda.max_memory_allocated selama pengukuran waktu

Ketiga varian diukur berurutan di GPU dan proses yang sama. Sampler varian
sebelumnya dihapus dan cache CUDA dikosongkan sebelum varian berikutnya dibangun.

Keluaran: <out_dir>/overhead.json dan overhead.md
"""

import argparse
import gc
import json
import statistics
import sys
import time
from argparse import Namespace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_invsr import get_configs          # noqa: E402
from sampler_invsr import InvSamplerSR           # noqa: E402
from utils import util_image                     # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg_path", required=True)
    p.add_argument("--sd_path", required=True)
    p.add_argument("--started_ckpt_path", required=True)
    p.add_argument("--ckpt_partial", required=True)
    p.add_argument("--ckpt_full", required=True)
    p.add_argument("--images", nargs="+", required=True,
                   help="citra LR untuk waktu per citra, mis. satu ImageNet-Test dan satu RealSR-V3")
    p.add_argument("--color_fix", default="wavelet", choices=["", "wavelet", "ycbcr"])
    p.add_argument("--num_steps", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--modes", default="none,partial,full")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def build(args, mode):
    ns = Namespace(
        cfg_path=args.cfg_path, timesteps=None, num_steps=args.num_steps,
        sd_path=args.sd_path, started_ckpt_path=args.started_ckpt_path,
        fga_mode=mode,
        fga_ckpt={"none": "", "partial": args.ckpt_partial, "full": args.ckpt_full}[mode],
        fga_gain=None, bs=1, tiled_vae=True, color_fix=args.color_fix,
        chopping_size=128, chopping_bs=8,
    )
    return InvSamplerSR(get_configs(ns))


def fga_params(vae):
    return sum(p.numel() for n, p in vae.named_parameters() if ".fga." in n)


def gflops(fn):
    """GFLOPs satu pemanggilan; None bila flop counter gagal pada operator tertentu."""
    from torch.utils.flop_counter import FlopCounterMode
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            fn()
        return fc.get_total_flops() / 1e9
    except Exception as e:                       # jangan gagalkan seluruh run
        print(f"[overhead] flop counter gagal: {e!r}", flush=True)
        return None


def timed(fn, warmup, repeat):
    """Median dan rerata milidetik, plus VRAM puncak (MiB) selama ulangan."""
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ms = []
        for _ in range(repeat):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ms.append(a.elapsed_time(b))
    peak = torch.cuda.max_memory_allocated() / 2**20
    return statistics.median(ms), statistics.mean(ms), peak


def main():
    # Locale container Modal = ASCII; tabel memakai "×" dan "Δ"
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = []
    for path in args.images:
        im = util_image.imread(path, chn="rgb", dtype="float32")
        imgs.append((Path(path), util_image.img2tensor(im).cuda()))

    gpu = torch.cuda.get_device_name(0)
    res = {"gpu": gpu, "num_steps": args.num_steps, "color_fix": args.color_fix,
           "warmup": args.warmup, "repeat": args.repeat, "modes": {}}
    print(f"[overhead] GPU {gpu}", flush=True)

    for mode in [m.strip() for m in args.modes.split(",")]:
        t0 = time.time()
        sampler = build(args, mode)
        vae = sampler.sd_pipe.vae
        print(f"[overhead] {mode}: model dibangun dalam {time.time() - t0:.0f} s", flush=True)

        r = {"fga_params": fga_params(vae)}

        # Decoder saja, satu latent 64x64 (patch HR 512). Latent acak cukup:
        # biaya tidak bergantung isi, dan FGA ikut berjalan karena gain = 1.
        z = torch.randn(1, 4, 64, 64, device="cuda", dtype=vae.decoder.conv_in.weight.dtype)
        dec = lambda: vae.decode(z / vae.config.scaling_factor).sample
        r["decoder_gflops"] = gflops(dec)
        med, mean, peak = timed(dec, args.warmup, args.repeat)
        r["decoder_ms_median"], r["decoder_ms_mean"], r["decoder_peak_mib"] = med, mean, peak

        # Pipeline penuh untuk LR 128x128 (satu patch, tanpa chopping)
        lr128 = next((t for _, t in imgs if tuple(t.shape[-2:]) == (128, 128)), None)
        r["pipeline_gflops_lr128"] = (gflops(lambda: sampler.sample_func(lr128))
                                      if lr128 is not None else None)

        r["images"] = {}
        for path, t in imgs:
            med, mean, peak = timed(lambda: sampler.sample_func(t), args.warmup, args.repeat)
            r["images"][path.name] = {"lr_hw": list(t.shape[-2:]), "ms_median": med,
                                      "ms_mean": mean, "peak_mib": peak}
            print(f"[overhead] {mode} {path.name} {tuple(t.shape[-2:])}: "
                  f"{med:.1f} ms median, VRAM puncak {peak:.0f} MiB", flush=True)

        res["modes"][mode] = r
        del sampler, vae, z
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "overhead.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Ringkasan markdown: selisih terhadap baseline
    base = res["modes"].get("none")
    pct = lambda v, b: f"{100 * (v / b - 1):+.1f}%" if (v is not None and b) else "-"
    fmt = lambda v, f: "-" if v is None else format(v, f)
    lines = [f"# Overhead FGA ({gpu}, {args.num_steps} langkah, color fix "
             f"{args.color_fix or '-'}, {args.warmup} pemanasan + {args.repeat} ulangan)", "",
             "| Mode | Param FGA | GFLOPs decoder (latent 64) | Δ | GFLOPs pipeline (LR 128) | Δ "
             "| Decoder ms | Δ |", "|---|---|---|---|---|---|---|---|"]
    for m, r in res["modes"].items():
        lines.append(
            f"| {m} | {r['fga_params']:,} | {fmt(r['decoder_gflops'], '.1f')} "
            f"| {pct(r['decoder_gflops'], base and base['decoder_gflops'])} "
            f"| {fmt(r['pipeline_gflops_lr128'], '.1f')} "
            f"| {pct(r['pipeline_gflops_lr128'], base and base['pipeline_gflops_lr128'])} "
            f"| {r['decoder_ms_median']:.1f} "
            f"| {pct(r['decoder_ms_median'], base and base['decoder_ms_median'])} |")
    lines += ["", "| Mode | Citra | LR | ms/citra (median) | Δ | VRAM puncak MiB | Δ |",
              "|---|---|---|---|---|---|---|"]
    for m, r in res["modes"].items():
        for name, s in r["images"].items():
            b = base["images"][name] if base else None
            lines.append(
                f"| {m} | {name} | {s['lr_hw'][0]}×{s['lr_hw'][1]} | {s['ms_median']:.1f} "
                f"| {pct(s['ms_median'], b and b['ms_median'])} | {s['peak_mib']:.0f} "
                f"| {pct(s['peak_mib'], b and b['peak_mib'])} |")
    md = "\n".join(lines) + "\n"
    (out_dir / "overhead.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
