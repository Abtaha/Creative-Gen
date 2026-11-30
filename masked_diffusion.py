"""Masked denoising with the original SDXL Base conditioning and scheduler."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from generate import load_sdxl
from semantics import PromptMix, mix_tensor


@dataclass(frozen=True)
class Completion:
    generated: torch.Tensor
    composite: torch.Tensor


def _latent_mask(mask: torch.Tensor, scale: int) -> torch.Tensor:
    # Preserve fully known patches and softly blend mixed patches. A max-pool
    # would mark almost every latent unknown in a sparse reprojection.
    fraction = F.avg_pool2d(mask[None, None].float(), scale, stride=scale)
    return (fraction * 2).clamp(max=1)


def composite_rgb(source: torch.Tensor, generated: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    blended = torch.lerp(source.float(), generated.float(), alpha[..., None])
    return torch.where(alpha[..., None] > 0, blended.round().to(torch.uint8), source)


def denoise(
    scheduler, predict, noise: torch.Tensor, source: torch.Tensor | None,
    mask: torch.Tensor, steps: int, generator: torch.Generator,
) -> torch.Tensor:
    """Use a single reference noise realization at each scheduler noise level."""
    scheduler.set_timesteps(steps, device=noise.device)
    timesteps = scheduler.timesteps
    # SDXL Base ships with EulerDiscreteScheduler. Setting the begin index
    # keeps add_noise aligned with the scheduler's advancing internal index.
    scheduler.set_begin_index(0)
    latents = noise * scheduler.init_noise_sigma
    if source is not None:
        reference = scheduler.add_noise(source, noise, timesteps[:1])
        latents = torch.lerp(reference, latents, mask)
    for index, timestep in enumerate(timesteps):
        model_input = scheduler.scale_model_input(latents, timestep)
        prediction = predict(model_input, timestep)
        latents = scheduler.step(
            prediction, timestep, latents, generator=generator, return_dict=False,
        )[0]
        if source is not None:
            reference = (
                scheduler.add_noise(source, noise, timesteps[index + 1:index + 2])
                if index + 1 < len(timesteps) else source
            )
            latents = torch.lerp(reference, latents, mask)
    return latents


class MaskedSDXL:
    """Load one pipeline and reuse it across independent masked completions."""

    def __init__(self, device: torch.device):
        self.device = device
        self.pipeline = None
        self.conditioning = {}

    def load(self):
        if self.pipeline is None:
            self.pipeline = load_sdxl(self.device)
            # The checkpoint's fp16 VAE requires upcasting for encode and decode.
            self.pipeline.vae.to(dtype=torch.float32)
        return self.pipeline

    def _endpoint(self, prompt: str, height: int, width: int, cfg: bool):
        pipe = self.pipeline
        key = (prompt, height, width, cfg)
        if key not in self.conditioning:
            cond, uncond, pooled, negative_pooled = pipe.encode_prompt(
                prompt=prompt, device=self.device, do_classifier_free_guidance=cfg,
            )
            projection = pooled.shape[-1]
            time_ids = pipe._get_add_time_ids(
                (height, width), (0, 0), (height, width), cond.dtype,
                text_encoder_projection_dim=projection,
            ).to(self.device)
            if cfg:
                cond = torch.cat((uncond, cond))
                pooled = torch.cat((negative_pooled, pooled))
                time_ids = time_ids.repeat(2, 1)
            self.conditioning[key] = (cond, {"text_embeds": pooled, "time_ids": time_ids})

        return self.conditioning[key]

    def _predictor(self, prompt: str | PromptMix, height: int, width: int, guidance: float):
        pipe = self.pipeline
        cfg = guidance > 1
        mix = prompt if isinstance(prompt, PromptMix) else PromptMix(prompt, prompt, 0)
        cond, added = self._endpoint(mix.left, height, width, cfg)
        if mix.weight and mix.left != mix.right:
            right_cond, right_added = self._endpoint(mix.right, height, width, cfg)
            # Keep the unconditional branch and nonsemantic size/crop IDs fixed.
            positive = int(cfg)
            cond = torch.cat((cond[:positive], mix_tensor(
                cond[positive:], right_cond[positive:], mix.weight, mix.spherical,
            )))
            pooled = added["text_embeds"]
            other = right_added["text_embeds"]
            added = {**added, "text_embeds": torch.cat((pooled[:positive], mix_tensor(
                pooled[positive:], other[positive:], mix.weight, mix.spherical,
            )))}

        def predict(model_input, timestep):
            if cfg:
                model_input = torch.cat((model_input, model_input))
            prediction = pipe.unet(
                model_input, timestep, encoder_hidden_states=cond,
                added_cond_kwargs=added, return_dict=False,
            )[0]
            if cfg:
                uncond, conditioned = prediction.chunk(2)
                prediction = uncond + guidance * (conditioned - uncond)
            return prediction

        return predict

    @torch.inference_mode()
    def complete(
        self, rgb: torch.Tensor, mask: torch.Tensor, prompt: str | PromptMix, *,
        seed: int, steps: int, guidance: float = 7.0, alpha: torch.Tensor | None = None,
    ) -> Completion:
        """Complete H×W×3 uint8 RGB under a matching H×W Boolean generation mask."""
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("Expected H×W×3 uint8 RGB.")
        if mask.shape != rgb.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected a matching H×W Boolean generation mask.")
        if alpha is not None and alpha.shape != mask.shape:
            raise ValueError("Alpha must have the generation mask dimensions.")
        if steps < 1:
            raise ValueError("At least one inference step is required.")
        if not mask.any():
            return Completion(rgb.clone(), rgb.clone())

        pipe = self.load()
        h, w = mask.shape
        scale = pipe.vae_scale_factor
        if h < scale or w < scale or h % scale or w % scale:
            raise ValueError(f"Image dimensions must be positive multiples of {scale}.")
        dtype = pipe.unet.dtype
        latent_mask = _latent_mask(mask.to(self.device), scale).to(dtype)
        shape = (1, pipe.unet.config.in_channels, h // scale, w // scale)
        source = None
        if not mask.all():
            image = rgb.to(self.device, torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
            source = pipe.vae.encode(image).latent_dist.mode()
            source = (source * pipe.vae.config.scaling_factor).to(dtype)

        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(shape, generator=generator, dtype=dtype).to(self.device)
        latents = denoise(
            pipe.scheduler, self._predictor(prompt, h, w, guidance),
            noise, source, latent_mask, steps, generator,
        )
        decoded = pipe.vae.decode(latents.float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
        generated = ((decoded[0].permute(1, 2, 0) / 2 + 0.5).clamp(0, 1) * 255).round()
        generated = generated.to(device=rgb.device, dtype=torch.uint8)
        alpha = mask.float() if alpha is None else alpha.to(mask.device).masked_fill(~mask, 0)
        return Completion(generated, composite_rgb(rgb, generated, alpha.to(rgb.device)))
