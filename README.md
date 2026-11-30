# Stations That Never Existed

KAIST AIC313 CreativeGen · Phase 1

Generate a fictional subway station with SDXL Base or load an existing image. Depth Anything V2 estimates indoor metric depth, PyTorch reconstructs a colored point cloud, and Open3D lets you orbit the scene and export it to Blender.

## Setup

Use Python 3.11 or 3.12 and a desktop session for the Open3D window.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On an NVIDIA host, install the PyTorch wheel matching its CUDA driver before installing the remaining requirements. Device selection defaults to CUDA, then Apple MPS, then CPU. Use `--device cuda`, `--device mps`, or `--device cpu` to choose explicitly. SDXL uses float16 weights on CUDA and float32 on MPS and CPU. On MPS, prefix the command with `PYTORCH_ENABLE_MPS_FALLBACK=1` if PyTorch reports an unsupported operation, or run with `--device cpu`. CPU generation can be slow. The model weights download to the Hugging Face cache on first use. [PyTorch installation](https://pytorch.org/get-started/locally/) · [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Depth Anything V2 indoor checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)

## Run

```sh
# Generate with the built-in subway prompt and open the Open3D viewer.
python main.py

# Generate at a custom resolution on a headless CUDA host.
python main.py --device cuda --width 1024 --height 768 --seed 42 \
  --steps 30 --guidance 7 --no-view --output-dir outputs/station-gpu

# Estimate depth from an existing image and open the viewer.
python main.py --image path/to/station.png --stride 2

# Reconstruct from saved RGB and depth without loading either model.
python main.py --image outputs/station-gpu/rgb.png \
  --depth-map outputs/station-gpu/depth.npy --fov 75 --stride 2
```

The default generation size is 1024 × 1024. Supply both `--width` and `--height` to change it. SDXL sizes must be divisible by eight. Loaded images retain their EXIF-corrected resolution unless both dimensions are passed. Cached depth requires the matching RGB at its original resolution. See `python main.py --help` for all options.

In Open3D, drag with the left mouse button to orbit, scroll to zoom, and hold **Shift** while dragging to pan. Press **H** for shortcuts. On a headless host, use `--no-view` and copy the run directory to your desktop for viewing. [Open3D visualization controls](https://www.open3d.org/docs/latest/tutorial/visualization/visualization.html)

Each run creates a new directory under `outputs/` unless `--output-dir` specifies another new directory. It contains:

| File | Contents |
| --- | --- |
| `rgb.png` | Exact RGB used for depth estimation and reconstruction |
| `depth.npy` | Image-aligned H × W float32 depth in meters before geometry filtering, with no normalization |
| `scene.ply` | World-space colored vertices with sRGB colors |
| `run.json` | Camera intrinsics and pose, point count, reconstruction settings, and generation settings when applicable |

## Geometry

- `camera.py` defines a right-handed camera frame with +X right, +Y down and +Z forward. Pixel centers have integer coordinates, with `u` increasing to the right and `v` down. The default horizontal FOV is 70°, with square pixels and principal point `((width − 1) / 2, (height − 1) / 2)`.
- The rigid pose maps camera coordinates to world coordinates as `P_world = R P_camera + t`. The inverse subtracts `t` and applies `Rᵀ`. The first camera pose is identity, so its axes define the world frame.
- `depth.py` aligns the metric prediction to the exact RGB grid. The reconstruction interprets the values as camera-axis depth `Z` in meters. Ray distance would equal `Z × sqrt(1 + ((u − cx)/fx)² + ((v − cy)/fy)²)`. This follows the [Depth Anything V2 point-cloud example](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/depth_to_pointcloud.py).
- `geometry.py` rejects non-finite and nonpositive depth. For each horizontal or vertical pair of valid pixels it removes both samples if their absolute difference exceeds `--edge-threshold` times the smaller depth. The default is 0.10. Set it to 0 to keep discontinuities. `--stride N` samples every Nth row and column after filtering.
- `scene.py` stores positions and colors in separate tensors. `project()` accepts arbitrary camera poses and returns projected pixels, axial depths, and a frustum mask. Those outputs can feed a future z-buffer and visibility pass.

The inferred scale and the 70° camera FOV are estimates. One image samples only the visible surfaces, so orbiting away from the source viewpoint reveals gaps and occluded regions.

## Blender

Choose **File → Import → Stanford (.ply)** and import `scene.ply` with vertex colors set to **sRGB**. If you leave the import axes unchanged, rotate the imported object −90° around X to map camera +Z forward and −Y up to Blender +Y forward and +Z up. The PLY contains colored vertices. Use Geometry Nodes to convert vertices to points or instance spheres for a render. [Blender PLY import](https://docs.blender.org/manual/en/5.0/files/import_export/ply.html)

## Tests

```sh
python -m unittest discover -s tests -v
```

The synthetic tests run without model weights or a graphics window. They cover projection and backprojection, a rotated and translated camera, frustum masking, RGB/depth alignment, and filtering before point sampling.

## Phase 2 · Novel views and visibility

Render from an existing Phase 1 run directory containing `scene.ply`, `depth.npy`, and `run.json`. The command uses the saved point geometry, intrinsics, and reference pose. The original depth map is used for a reprojection check. The renderer uses PyTorch independently of Open3D, Blender, and the pretrained models. FFmpeg with libx264 is required for the MP4.

```sh
python phase2.py --source outputs/station-cuda --output-dir outputs/phase2

# Add custom views using forward metres, lateral metres, and yaw degrees.
python phase2.py --source outputs/station-cuda --output-dir outputs/custom-views \
  --pose 0.8 -0.2 -3 --pose 1.5 0.2 3 --splat-radius 1 --no-video
```

The default stills cover the source pose, forward moves of 0.5, 1, 2 and 4 m, lateral moves of ±0.25 m, and yaw of ±5°. The video contains 96 evenly spaced poses from 0 to +4 m at 24 fps. Its width defaults to the source width rounded up to even. Use `--video-end FORWARD_M LATERAL_M YAW_DEG` to change the path, and `--video-width`, `--video-frames`, or `--fps` to change sampling. The CLI selects CUDA when available and otherwise uses CPU. Use `--device cpu` or `--device cuda` to choose explicitly.

The renderer accepts any rigid camera-to-world pose in a `Camera`. CLI translations use the reference camera's +Z for forward and +X for lateral. Positive yaw rotates the viewing direction toward +X about local +Y (down). The target camera-to-world matrix is the reference pose multiplied by the local rigid transform. The trajectory interpolates translation linearly and yaw along the shortest angular arc.

Rasterization projects each in-frame point to its nearest pixel center. A z-buffer selects the smallest positive camera-axis Z and uses input point order for exact ties. With splatting enabled, morphological closing proposes small holes. Filling requires direct samples on opposite sides within a circular pixel footprint and a depth range no greater than `--depth-tolerance` times the nearest sample. The nearest sample contributes color and depth. Direct samples stay fixed. Set `--splat-radius 0` for direct z-buffering, or adjust the default radius of one pixel and relative depth tolerance of 0.05.

Each pose has its own directory.

| File | Contents |
| --- | --- |
| `rgb.png` | sRGB render, with unknown pixels black |
| `depth.npy` | Camera-axis depth in meters, with NaN at unknown pixels |
| `raw_coverage.png` | Boolean direct-hit mask, stored as 0/255 |
| `visibility.png` | Boolean mask of direct hits and accepted fills, stored as 0/255 |
| `unknown.png` | Boolean complement of visibility, stored as 0/255 |
| `overlay.png` | Cyan for accepted fills and magenta for unknown pixels |

`coverage.csv` records coverage fractions for the still poses. `render.json` records their transforms and the reference depth comparison. `video.json` records motion and coverage for every video frame. The depth-aware fills are local estimates. Larger viewpoint changes expose missing geometry around occlusion boundaries, and even a one-pixel gap can represent a true disocclusion. Nearest-pixel rasterization can produce grid patterns that shift between frames.

On the 1024 × 1024 station, source-pose reprojection reproduced the saved RGB and depth exactly. Processed visibility at +0.5, +1, +2 and +4 m was 99.35%, 97.91%, 92.41% and 77.37%. At +4 m, the ceiling lights and floor showed pronounced sampling gaps, and column boundaries exposed disocclusions. Yaw revealed bands of missing content at the sides of the frame.

The test command above also exercises novel-view reprojection, camera motion and interpolation, z-order, clipping, empty scenes, and splatting around depth discontinuities. The CPU/CUDA parity test runs when CUDA is available.

## Phase 3 · Geometry-conditioned masked diffusion

Reuse a Phase 1 output directory containing `scene.ply`, `rgb.png`, and `run.json`. The sweep rerasterizes each pose and resolution through the Phase 2 renderer. It uses the saved architectural prompt when available and tests a separate cathedral-like prompt on the same translated-yaw pose.

```sh
python phase3.py --source outputs/station-cuda --output-dir outputs/phase3 --device cuda

# Run one 1024 × 1024 case with custom mask and inference settings.
python phase3.py --source outputs/station-cuda --output-dir outputs/phase3-custom \
  --case translated_yaw_1024 --dilation 8 --feather 4 --seed 7 --steps 30
```

The default sweep renders the +2 m and +4 m forward views, both ±5° yaw views, a +1.25 m lateral view, and a combined pose (+0.75 m forward, +0.55 m lateral, +8° yaw). It rerasterizes each at 1024 and 512 using pixel-center-aware scaled intrinsics. Other cases compare dilation radii 0, 4, 8, and 16, seeds 7, 42, and 123, and 15, 30, and 45 denoising steps. The default seed is repeated for a same-backend reproducibility check.

The mask retains three disjoint geometric categories. Direct raster hits are the highest-confidence samples in the existing reconstruction. Splat fills remain lower-confidence, and unknown pixels are candidates for RGB completion. A depth-consistent neighborhood average can fill near-isolated RGB pinholes. Dilation extends only coherent missing regions and excludes direct raster hits. Feathering weights the low-confidence expansion collar while unresolved pixels receive full generation opacity. `generation_mask.png` and `feather_alpha.png` define the RGB edit independently of the original geometry masks.

The masked denoiser reuses one SDXL Base pipeline and caches text conditioning by prompt and resolution. The VAE encodes the context deterministically. The denoiser uses SDXL's pooled text embeddings, size conditioning, classifier-free guidance, and the checkpoint's Euler scheduler. A fixed Gaussian noise tensor produces the reference latent at every scheduler level. Fully known latent patches receive the re-noised source after each step and the clean source after the final step. Mixed patches retain a fractional amount of source conditioning. Pixel-space compositing gives exact preservation outside the generation mask.

Each experiment saves the original image, reprojected RGB, diffusion context, decoded RGB, final composite, preserved-region difference, and original and processed masks. `depth.npy` includes the renderer's low-confidence splat depths. `raw_geometry_depth.npy` contains only direct-hit depths and is the appropriate depth input for future geometry alignment. RGB pinholes and SDXL completions carry no new depth observations. `metrics.csv` reports geometric and generation coverage, preservation errors, completion time after loading, and peak allocated CUDA memory including model weights. The contact sheets compare the resolutions, prompt and inference settings, and forward-view dilation sweep.

In `preservation_diff.png`, black means zero difference from the diffusion context outside the generation mask. The context includes the explicitly marked classical RGB fills. The report also measures preservation against the original reprojection on visible pixels outside the mask and on all direct raster hits. The companion tests exercise preservation, mask extremes and latent sizing, deterministic seeds, geometry support, and reference-noise alignment with Euler timesteps. They use the real scheduler with lightweight VAE and UNet fixtures.

On the A100, the 25-case sweep reproduced the repeated seed byte-for-byte. Every case preserved protected pixels exactly. The native combined view generated a plausible edge column, and the cathedral prompt introduced a ribbed arch at that edge. Several 512-pixel completions introduced bright strips with inconsistent lighting, while 512-pixel rerasterization of forward poses removed most sampling holes before diffusion.

## Phase 4 · Depth alignment and fusion

```sh
python phase4.py --source outputs/station-cuda --phase3 outputs/phase3 \
  --output-dir outputs/phase4 --device cuda
```

This command evaluates three independent completions against the initial reconstruction. Fit support consists of direct raster hits outside the generation mask. Spatial blocks are held out before fitting. The comparison includes raw metric depth, scale-only, affine depth, and affine inverse depth. Huber-style reweighting reduces the influence of outliers. Selection requires plausible positive output depths, conditioned fitting support, acceptable held-out residuals, and an improvement over simpler valid models.

Fusion lifts only dense portions of the original unknown mask that were edited by diffusion. It removes depth-edge candidates, validates all retained prior observations, and keeps at most one new candidate per free voxel. Prior points retain their positions and colors. Each output saves aligned and raw prediction depth, residuals, acceptance masks, diagnostic reprojections, a colored PLY, and an NPZ with per-point keyframe, provenance, confidence, estimated spacing and optional normals. Confidence is a heuristic based on held-out fit quality. The overlap reference is the existing estimated reconstruction.
