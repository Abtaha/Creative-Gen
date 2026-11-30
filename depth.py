"""Estimate indoor metric depth from an RGB image."""

import torch
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


class DepthEstimator:
    def __init__(self, device: torch.device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            MODEL_ID, use_safetensors=True
        ).to(device).eval()

    @torch.inference_mode()
    def estimate(self, image: Image.Image) -> torch.Tensor:
        """Return image-aligned H×W float32 axial depth in meters on CPU."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        output = self.model(**inputs)
        output.predicted_depth = output.predicted_depth.float().cpu()
        result = self.processor.post_process_depth_estimation(
            output, target_sizes=[(image.height, image.width)]
        )
        return result[0]["predicted_depth"]


def estimate_depth(image: Image.Image, device: torch.device) -> torch.Tensor:
    return DepthEstimator(device).estimate(image)
