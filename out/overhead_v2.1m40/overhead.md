# Overhead FGA (NVIDIA L40S, 1 langkah, color fix wavelet, 3 pemanasan + 20 ulangan)

| Mode | Param FGA | GFLOPs decoder (latent 64) | Δ | GFLOPs pipeline (LR 128) | Δ | Decoder ms | Δ |
|---|---|---|---|---|---|---|---|
| none | 0 | 2514.5 | +0.0% | 5808.9 | +0.0% | 30.0 | +0.0% |
| partial | 595,876 | 2656.9 | +5.7% | 5951.3 | +2.5% | 50.0 | +66.9% |
| full | 2,377,964 | 2731.5 | +8.6% | 6025.9 | +3.7% | 58.6 | +95.3% |

| Mode | Citra | LR | ms/citra (median) | Δ | VRAM puncak MiB | Δ |
|---|---|---|---|---|---|---|
| none | ILSVRC2012_val_00000001.png | 128×128 | 100.7 | +0.0% | 3229 | +0.0% |
| none | Canon_001.png | 250×350 | 1147.4 | +0.0% | 6800 | +0.0% |
| partial | ILSVRC2012_val_00000001.png | 128×128 | 123.9 | +23.1% | 4687 | +45.1% |
| partial | Canon_001.png | 250×350 | 1453.4 | +26.7% | 19218 | +182.6% |
| full | ILSVRC2012_val_00000001.png | 128×128 | 136.2 | +35.2% | 4696 | +45.4% |
| full | Canon_001.png | 250×350 | 1580.6 | +37.8% | 19228 | +182.7% |
