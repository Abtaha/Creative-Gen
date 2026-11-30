"""Estimate indoor metric depth from an RGB image."""

import torch
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


@torch.inference_mode()
def estimate_depth(image: Image.Image, device: torch.device) -> torch.Tensor:
    """Return unnormalized, image-aligned H×W float32 depth in meters."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID, use_safetensors=True
    ).to(device).eval()
    inputs = processor(images=image, return_tensors="pt").to(device)
    output = model(**inputs)

    # Resize on CPU using the processor's interpolation, independent of the
    # accelerator's interpolation support.
    output.predicted_depth = output.predicted_depth.float().cpu()
    result = processor.post_process_depth_estimation(
        output, target_sizes=[(image.height, image.width)]
    )
    return result[0]["predicted_depth"]
