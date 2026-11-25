import torch
from diffusers import AutoencoderKL
from fga_integration.patch_decoder import inject_fga

for mode in ["partial", "full"]:
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-turbo", subfolder="vae", torch_dtype=torch.float32
    )
    inject_fga(vae, mode=mode)
    print(f"\n=== mode: {mode} ===")
    for i, b in enumerate(vae.decoder.up_blocks):
        ups = type(b.upsamplers[0]).__name__ if b.upsamplers else None
        print(f"up_block {i}: upsampler = {ups}")

print("\nkanal tiap blok:", vae.config.block_out_channels)
print("jumlah ResNet per blok:", len(vae.decoder.up_blocks[0].resnets))