"""Generate a single architecture image with SDXL Base."""

import torch
from PIL import Image

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_PROMPT = (
    "An empty underground subway station, monumental brutalist architecture, "
    "symmetrical central perspective, repeating concrete columns, long platforms, "
    "atmospheric fluorescent lighting, intricate architectural details, cinematic "
    "photography, wide-angle lens, no people."
)


def load_sdxl(device: torch.device):
    from diffusers import StableDiffusionXLPipeline

    weights = {"torch_dtype": torch.float32}
    if device.type == "cuda":
        weights = {"torch_dtype": torch.float16, "variant": "fp16"}

    return StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID, use_safetensors=True, add_watermarker=False, **weights
    ).to(device)


def generate_image(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    guidance: float,
    device: torch.device,
) -> Image.Image:
    pipeline = load_sdxl(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.inference_mode():
        return pipeline(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
        ).images[0].convert("RGB")
