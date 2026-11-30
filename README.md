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
