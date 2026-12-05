# Stations That Never Existed

KAIST AIC313 CreativeGen · Fall 2026

**Team 20:** Muhammad Abtaha Farooq, Nurdaulet Absattarov, Alexandru Vlad Ioan.

[Submission notes, poster summary, and one-minute pitch](submission/README.md) · [Reproduction guide](REPRODUCE.md)

Generate a fictional subway station with SDXL Base, lift it into a persistent point world, and expand it from selected novel camera poses. Distance-based SDXL conditioning introduces new architectural forms as the camera moves. The final Blender film renders the stored world as shaded colored spheres.

The minimal run begins with the seed-image command in **Submission reproduction**, expands along `configs/minimal.json`, and renders one calibrated sphere frame. The full run uses `configs/full.json` and `render_film.py`. The [report draft](submission/report.md) and [measured results](submission/results.md) describe the verified runs.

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

## Phases 5 and 6 · Recursive exploration and semantic drift

```sh
# Reproducible three-keyframe run with a fixed prompt.
python world.py --source outputs/station-cuda --output-dir outputs/world-minimal \
  --config configs/minimal.json --device cuda

# Full spatial conditioning run using the subway, Gothic cathedral and warehouse sequence.
python world.py --source outputs/station-cuda --output-dir outputs/world-full \
  --config configs/full.json --conditioning smoothstep --device cuda

# Continue a run after interruption using its original arguments and --resume.
python world.py --source outputs/station-cuda --output-dir outputs/world-full \
  --config configs/full.json --conditioning smoothstep --device cuda --resume
```

The waypoint triples give forward meters, lateral meters, and yaw degrees in the reference camera. Use explicit waypoints in a JSON configuration or `--path straight`, `--path gradual_yaw`, `--path turn`, or `--path lateral`. The planner checks segment clearance against established point samples. It tests overlap and meaningful disocclusion coverage, halves problematic advances, skips viewpoints that need no generation, and retries unsuccessful alignments within a configurable bound. The seed for waypoint `i` and retry `j` is `base_seed + 1000*i + j`. A failed keyframe never switches the authoritative scene checkpoint. SDXL and Depth Anything are each loaded once per execution. SDXL uses fp16 on CUDA with the VAE and geometric operations in float32 or float64 as appropriate.

The world JSON accepts `max_generated`, `min_unknown`, `max_unknown`, `min_raw`, `retries`, `voxel`, `point_budget`, `steps`, and optional `dilation`, `feather`, `clearance`, and `min_gain`. The unknown threshold is applied to coherent missing areas. Raw unresolved coverage can be larger because it includes dispersed point-sampling holes.

`--conditioning` accepts constant, abrupt, linear, smoothstep, and spherical. `--sequence A` is subway → Gothic cathedral → warehouse. Sequence B is subway → flooded concrete atrium → futuristic terminal. Sequence C is railway platform → industrial cavern → organic alien architecture. Customize endpoints with `"prompts": [[0, "first prompt"], [1.8, "second prompt"], [4.0, "third prompt"]]` or set `semantic_distances` for a built-in sequence. Distances are cumulative translation in meters. Stationary yaw does not advance the schedule. The code caches endpoint embeddings, interpolates the positive token and pooled tensors, and keeps the unconditional and size conditioning fixed.

```sh
for mode in abrupt linear smoothstep; do
  python world.py --source outputs/station-cuda --output-dir "outputs/semantic-$mode" \
    --config configs/minimal.json --conditioning "$mode" --device cuda
done
python world.py --source outputs/station-cuda --output-dir outputs/world-no-expansion \
  --config configs/minimal.json --device cuda --no-expansion
python ablation.py --case outputs/phase3/translated_yaw_1024 \
  --output outputs/ablation-independent --device cuda
python world_video.py --input outputs/world-minimal --output outputs/world-minimal/paired.mp4
python world_video.py --input outputs/world-minimal --output outputs/world-minimal/growth.mp4 --mode growth
```

The paired video uses the same accepted path for the original and expanded worlds. The growth video uses the saved checkpoint available at each stage. The independent-image control is an explicit ablation that never contributes points to the main scene. For a single Phase 4 before/after video, pass the corresponding case as `--input` and its Phase 1 and Phase 3 directories as `--source` and `--phase3`.

## Phase 7 · Headless Blender artwork

Use a Blender executable or a separate Python installation with Blender's `bpy` package and NumPy. The verified renderer used Blender 5.2.5, CPython 3.13 and CPU Cycles on Apple Silicon. Install FFmpeg on the render machine.

```sh
# First calibrated frame without a movie.
blender -b --python blender_spheres.py -- --world outputs/world-minimal \
  --output outputs/sphere-smoke --width 320 --points 25000 \
  --seconds 1 --fps 1 --samples 4 --no-video

# Full 32-second master from a single persistent world.
python render_film.py --blender blender --world outputs/world-full --output outputs/final-film

# Switch the command above from --blender to --python for an interpreter with bpy.
```

The renderer converts world and optical axes separately and verifies Blender projection against known pinhole samples. Presets archive, porcelain, memory, and infrastructure vary palette, lighting, and materials. `--points` and `--voxel` control deterministic sampling. Sphere radii use point spacing, confidence, and provenance, independent of the viewing camera. `--uniform` uses a constant radius for the ablation. `--growth` reveals generation IDs by scaling newly visible points in over the camera path. `--shot orbit` and `--roll` select an exterior view or a controlled roll. Rerun the same renderer command to resume saved PNG frames. FFmpeg assembles the footage without generating any image frames.

### Color study cut

The four-shot color study uses the same persistent world. The opening uses sodium-colored light and wide framing, the second shot turns into the new colonnade, the third moves close enough to see specular highlights on individual spheres, and the final orbit reveals the open edges of the reconstruction. Color distinguishes cooler source samples from warmer generated additions.

```sh
python render_film.py --blender blender --world outputs/world-full \
  --output outputs/color-study --cut color-study --width 512 --fps 12 --samples 6 --points 48000
```

The cut is 22 seconds at 512 × 288. The glazed close-up uses at least ten render samples so the specular highlights stay legible. Rerunning the command resumes saved frames.

### Endless platform loop

This alternate artwork tiles a procedural station bay with a relief panel sampled from the saved station point cloud. Rails, arches, and light fixtures repeat every ten meters. The spiral version twists the tunnel by 43° per bay and gives the camera the same translation and rotation over one cycle. The lighting and camera sway also return to their starting phase. The clip omits the duplicated virtual endpoint, and the corridor extends past the camera's clipping distance.

```sh
blender -b --python station_loop.py -- --world outputs/world-full \
  --output outputs/endless-station --twist 43 --samples 8
```

The command creates an eight-second loop, a two-cycle video for checking the join, and start and virtual endpoint stills. Cycles sampling and denoising can produce small differences between the two stills. Use `--proof` to render only the three inspection stills and `--twist 0` for the straight corridor. Rendered frames are kept for resuming an interrupted run.

An FFmpeg build with WebP support can also export an automatically repeating image preview.

```sh
ffmpeg -i outputs/endless-station/loop.mp4 -vf 'fps=12,scale=480:-2' \
  -c:v libwebp_anim -q:v 72 -loop 0 outputs/endless-station/endless.webp
```

### LEGO-style station study

The endless-platform renderer defaults to LEGO-style staggered brickwork,
studded platforms and sleepers, molded metro signs, and
glossy plastic. The vaulted ceiling uses four swatches and a tiled color layout
sampled from the saved world. The station keeps the same camera motion and
periodic layout. This is a Blender geometry and materials pass, not a new SDXL
training run.

```sh
# Quick straight-corridor proof: start.png, mid.png, endpoint.png.
blender -b --python-exit-code 1 --python station_loop.py -- \
  --world outputs/world-full --output outputs/lego-proof \
  --width 640 --height 360 --samples 24 --twist 0 --proof

# Helical loop, with two cycles for checking the join.
blender -b --python-exit-code 1 --python station_loop.py -- \
  --world outputs/world-full --output outputs/lego-loop \
  --twist 43 --samples 16
```

Pass `--style spheres` for the original bead station, including when resuming
older sphere renders. Use a fresh output directory when changing styles. If your
Cycles build lacks OpenImageDenoise, add `--no-denoise` and increase the sample
count for clean stills.

[Straight station still](previews/lego-station-preview.jpg) · [Animated helical preview](previews/lego-helix-preview.webp)

Both previews use a synthetic ceiling fixture so the geometry can be evaluated
without the original checkpoint. Use the commands above with your saved world
to pick up its actual ceiling colors and pattern.

## Submission reproduction

On the verified CUDA machine, PyTorch 2.6.0+cu124 ran on a 20 GB A100 vGPU. Install the appropriate PyTorch CUDA wheel for the host and use `pip install -r requirements.txt -c constraints-cuda.txt` for experiment package versions. The first checkpoint fetch needs about 7 GiB. Keep additional free space for persistent snapshots and PNG sequences. In the measured full run, peak CUDA allocation stayed below 11 GiB, and late fit errors rose as the camera turned away from the original observations. Blender render time depends on ray samples, sphere count, and resolution. CPU rendering is independent of the generative CUDA worker.

For the seed image, use `python main.py --device cuda --seed 42 --steps 30 --guidance 7 --no-view --output-dir outputs/station-cuda`, then use the Phase 5 minimal configuration and the Phase 7 first-frame command. For the complete evaluation, use the Phase 2–6 commands and the three-shot Blender master. `python report_assets.py` builds evidence figures from the saved outputs. Use the same terminal camera and Blender settings for the uniform and provenance-aware ablation, with `--start-fraction 1` and `--points 55000`.

```text
outputs/
  station-cuda/                 RGB, axial depth, camera calibration, initial PLY
  phase2/                       novel-view rasterization and coverage diagnostics
  phase3/                       masked completions, original masks, metrics, contact sheets
  phase4/                       alignment and single-step fusion measurements
  world-minimal/, world-full/   checkpoints, world trajectory, final NPZ and PLY
  semantic-*/                   matched conditioning ablation runs
  final-film/                   separate shots, saved PNG frames, and stations.mp4
  submission/                   rebuilt figures
```

See the [report draft](submission/report.md), [results](submission/results.md), [architecture](submission/architecture.svg), [poster copy](submission/poster.md), and [presentation scripts](submission/presentation.md). Results describe a single seed station, monocular estimated depth, and a constrained camera path. Novel views can reveal floating or thin surfaces, uneven sampling, and lighting seams. Protected reprojected RGB is retained by construction. Semantic conditioning changes continuously along the path, while architecture is committed at discrete, irregular keyframes.

SDXL Base is distributed under CreativeML Open RAIL++-M. The exact Depth Anything V2 metric Transformers model card is linked below. Its upstream Metric Hypersim Small checkpoint is listed as Apache-2.0. The repository downloads both weights at runtime. [SDXL model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Depth Anything Transformers checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) · [Upstream metric checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)

The fresh smoke test uses a smaller source and stops after one verified fusion. It runs from authored prompt to a headless sphere frame.

```sh
python main.py --device cuda --width 512 --height 512 --steps 15 --seed 42 \
  --no-view --output-dir outputs/smoke-source
python world.py --source outputs/smoke-source --output-dir outputs/smoke-world \
  --config configs/smoke.json --device cuda
blender -b --python blender_spheres.py -- --world outputs/smoke-world \
  --output outputs/smoke-blender --width 192 --points 12000 --seconds 1 \
  --fps 1 --samples 2 --start-fraction 1 --no-video
```

To reproduce the additional sequence trials, run the minimal world command with `--conditioning smoothstep --sequence B` and `--conditioning smoothstep --sequence C` into `outputs/sequence-B` and `outputs/sequence-C` respectively.

The extended constant-prompt control uses `configs/full.json` with the default conditioning and output directory `outputs/world-full-constant`. Keep the same source seed and planned trajectory for the smoothstep run. Adaptive steps and accepted keyframes can diverge.

To rebuild the artwork comparisons used in the report:

```sh
for count in 25000 55000 90000; do
  blender -b --python blender_spheres.py -- --world outputs/world-minimal \
    --output "outputs/benchmark-$count" --width 384 --points "$count" \
    --seconds 1 --fps 1 --samples 4 --sphere-scale 0.85 --subdivisions 2 \
    --preset archive --start-fraction 1 --no-video
done
blender -b --python blender_spheres.py -- --world outputs/world-minimal \
  --output outputs/spheres-uniform --width 384 --points 55000 \
  --seconds 1 --fps 1 --samples 4 --sphere-scale 0.85 --subdivisions 2 \
  --preset archive --start-fraction 1 --uniform --no-video
for style in archive porcelain memory; do
  blender -b --python blender_spheres.py -- --world outputs/world-full \
    --output "outputs/still-$style" --width 768 --points 95000 \
    --seconds 1 --fps 1 --samples 12 --sphere-scale 0.90 --subdivisions 2 \
    --preset "$style" --start-fraction 0.47 --no-video
done
python report_assets.py
```
