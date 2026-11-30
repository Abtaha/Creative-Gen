import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from diffusers import EulerDiscreteScheduler

from camera import Intrinsics
from diffusion_mask import prepare_mask
from masked_diffusion import MaskedSDXL, _latent_mask, denoise
from novel_view import NovelView


class TinyVAE:
    config = SimpleNamespace(scaling_factor=0.5)

    def encode(self, image):
        latent = F.avg_pool2d(image, 2)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    def decode(self, latent, **kwargs):
        return (F.interpolate(latent, scale_factor=2, mode="nearest"),)


class TinyUNet:
    config = SimpleNamespace(in_channels=3)
    dtype = torch.float32

    def __call__(self, sample, timestep, *, encoder_hidden_states, added_cond_kwargs, **kwargs):
        assert sample.shape[0] == encoder_hidden_states.shape[0] == 2
        torch.testing.assert_close(added_cond_kwargs["text_embeds"], torch.tensor([[0.0], [1.0]]))
        torch.testing.assert_close(added_cond_kwargs["time_ids"], torch.tensor([[4, 6, 0, 0, 4, 6]] * 2))
        return (0.05 * sample,)


class TinyPipeline:
    vae_scale_factor = 2
    vae = TinyVAE()
    unet = TinyUNet()

    def __init__(self):
        self.scheduler = EulerDiscreteScheduler(num_train_timesteps=10)
        self.encodes = 0

    def encode_prompt(self, **kwargs):
        self.encodes += 1
        return torch.ones(1, 1, 1), torch.zeros(1, 1, 1), torch.ones(1, 1), torch.zeros(1, 1)

    def _get_add_time_ids(self, source, crop, target, dtype, **kwargs):
        return torch.tensor([source + crop + target])


class TraceEuler(EulerDiscreteScheduler):
    def __init__(self):
        super().__init__(num_train_timesteps=10)
        self.observed = []
        self.noised = []

    def add_noise(self, source, noise, timesteps):
        self.noised.append((timesteps.clone(), noise))
        return super().add_noise(source, noise, timesteps)

    def scale_model_input(self, sample, timestep):
        self.observed.append(sample.clone())
        return super().scale_model_input(sample, timestep)


class MaskedDiffusionTests(unittest.TestCase):
    def setUp(self):
        self.model = MaskedSDXL(torch.device("cpu"))
        self.model.pipeline = TinyPipeline()
        self.rgb = torch.arange(72, dtype=torch.uint8).reshape(4, 6, 3) + 77

    def test_preserves_known_pixels_even_when_alpha_spills_outside_mask(self):
        mask = torch.zeros((4, 6), dtype=torch.bool)
        mask[1:3, 2:4] = True
        result = self.model.complete(self.rgb, mask, "station", seed=42, steps=4, alpha=torch.ones(4, 6))
        torch.testing.assert_close(result.composite[~mask], self.rgb[~mask])
        torch.testing.assert_close(result.composite[mask], result.generated[mask])

    def test_empty_mask_returns_input_without_loading_pipeline(self):
        unloaded = MaskedSDXL(torch.device("cpu"))
        result = unloaded.complete(self.rgb, torch.zeros(4, 6, dtype=torch.bool), "station", seed=42, steps=4)
        torch.testing.assert_close(result.composite, self.rgb)
        torch.testing.assert_close(result.generated, self.rgb)
        self.assertIsNone(unloaded.pipeline)

    def test_full_mask_is_source_independent(self):
        full = torch.ones((4, 6), dtype=torch.bool)
        first = self.model.complete(self.rgb, full, "station", seed=42, steps=4)
        second = self.model.complete(torch.zeros_like(self.rgb), full, "station", seed=42, steps=4)
        torch.testing.assert_close(first.generated, second.generated)
        torch.testing.assert_close(first.generated, first.composite)

    def test_repeated_seed_reuses_conditioning_and_reproduces_image(self):
        mask = torch.zeros((4, 6), dtype=torch.bool)
        mask[1:3, :] = True
        first = self.model.complete(self.rgb, mask, "station", seed=7, steps=5)
        other = self.model.complete(self.rgb, mask, "station", seed=8, steps=5)
        repeat = self.model.complete(self.rgb, mask, "station", seed=7, steps=5)
        torch.testing.assert_close(first.composite, repeat.composite)
        self.assertFalse(torch.equal(first.composite, other.composite))
        self.assertEqual(self.model.pipeline.encodes, 1)

    def test_latent_shape_weights_and_invalid_inputs(self):
        mask = torch.zeros((4, 6), dtype=torch.bool)
        mask[:2, 2:4] = True
        mask[0, 4] = True
        expected = torch.tensor([[[[0.0, 1.0, 0.5], [0.0, 0.0, 0.0]]]])
        torch.testing.assert_close(_latent_mask(mask, 2), expected)
        with self.assertRaisesRegex(ValueError, "matching"):
            self.model.complete(self.rgb, mask[:-1], "station", seed=0, steps=4)
        with self.assertRaisesRegex(ValueError, "multiples"):
            self.model.complete(self.rgb[:, :-1], mask[:, :-1], "station", seed=0, steps=4)

    def test_reference_at_each_euler_sigma_and_clean_final_step(self):
        scheduler = TraceEuler()
        source = torch.full((1, 1, 1, 2), 0.37)
        noise = torch.tensor([[[[-0.5, 0.31]]]])
        weight = torch.tensor([[[[0.0, 1.0]]]])
        output = denoise(scheduler, lambda x, t: x * 0, noise, source, weight, 4, torch.Generator())
        self.assertEqual(len(scheduler.noised), 4)
        for i, ((observed_step, used_noise), sample) in enumerate(zip(scheduler.noised, scheduler.observed)):
            torch.testing.assert_close(observed_step, scheduler.timesteps[i:i + 1])
            self.assertIs(used_noise, noise)
            expected = source + noise * scheduler.sigmas[i]
            torch.testing.assert_close(sample[..., :1], expected[..., :1])
        torch.testing.assert_close(output[..., :1], source[..., :1])

    def test_mask_preserves_support_classes_and_expands_only_into_low_confidence(self):
        raw = torch.ones((7, 7), dtype=torch.bool)
        raw[1, 1] = False
        raw[4:, :2] = False
        visible = raw.clone()
        visible[4, 1] = True
        depth = torch.full((7, 7), 5.0).masked_fill(~visible, torch.nan)
        rgb = torch.full((7, 7, 3), 99, dtype=torch.uint8).masked_fill(~visible[..., None], 0)
        view = NovelView(rgb, depth, raw, visible, ~visible)
        exact = prepare_mask(view, dilation=0, feather=2)
        expanded = prepare_mask(view, dilation=1, feather=2)
        self.assertTrue(exact.classical_fill[1, 1])
        self.assertEqual(exact.context_rgb[1, 1].tolist(), [99, 99, 99])
        self.assertTrue(expanded.unknown[1, 1])
        self.assertTrue(expanded.interpolated[4, 1])
        self.assertFalse(exact.generation[4, 1])
        self.assertTrue(expanded.generation[4, 1])
        self.assertFalse((expanded.generation & raw).any())
        self.assertEqual(expanded.alpha[5, 1].item(), 1)
        self.assertGreater(expanded.alpha[4, 1].item(), 0)
        self.assertLess(expanded.alpha[4, 1].item(), 1)
        torch.testing.assert_close(view.depth, depth, equal_nan=True)

    def test_half_resolution_preserves_field_of_view(self):
        source = Intrinsics.from_horizontal_fov(1024, 1024)
        target = source.resized(512, 512)
        self.assertEqual((target.cx, target.cy), (255.5, 255.5))
        self.assertEqual((target.fx, target.fy), (source.fx / 2, source.fy / 2))
