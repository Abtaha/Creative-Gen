# Reproduce Stations That Never Existed

For the course archive, extract 20.zip and run the commands from the CreativeGen/ folder. A fresh Git checkout does not include the frozen outputs; regenerate them or use the course archive. The original 22-second color study is at `outputs/color-study/stations.mp4`. Figure inputs and the two frozen world checkpoints are in `outputs/`. They're outputs of this pipeline. The only generative inference inputs are authored prompts, camera paths, configuration values, and seeds.

## Environment

The published inference measurements came from a single 20 GB A100 vGPU with PyTorch 2.6.0+cu124. Use Python 3.11 or 3.12, a matching NVIDIA driver, and an FFmpeg build with libx264. Allow space for model weights, point clouds, and intermediate renders. Run headless with `--no-view`. The Blender film used CPU Cycles with Blender 5.2.5 on Apple Silicon. The Blender executable or a separate Python environment with the matching `bpy` package is suitable.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -c constraints-cuda.txt
python -m unittest discover -s tests -v
```

The first inference downloads the two checkpoints. See the [SDXL Base model card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [Depth Anything V2 Metric Indoor Small model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) for terms and upstream details. Model weights are fetched at runtime. The two model IDs are defined in `generate.py` and `depth.py`.

## Rebuild the poster and write-up figures from the frozen outputs

```sh
python rebuild_submission_figures.py
```

This rerasterizes both clouds at the fixed-prompt terminal camera, rebuilds the method and growth figures, and copies the two selected Blender views to JPG. It prints 40.59% unknown for the initial cloud and 12.98% for the expanded cloud at the same terminal camera pose (27.61 percentage points less missing coverage). To render the cached full world again, use `--world outputs/world-full` with the film command below and a fresh output directory.

## Regenerate from prompts

These commands use a separate output tree so the supplied evidence remains available for comparison.

```sh
python main.py --device cuda --seed 42 --steps 30 --guidance 7 --no-view \
  --output-dir reproduced/station-cuda

python phase3.py --source reproduced/station-cuda --output-dir reproduced/phase3 --device cuda
python phase4.py --source reproduced/station-cuda --phase3 reproduced/phase3 \
  --output-dir reproduced/phase4 --device cuda

python world.py --source reproduced/station-cuda --output-dir reproduced/world-minimal \
  --config configs/minimal.json --device cuda
python world.py --source reproduced/station-cuda --output-dir reproduced/world-full \
  --config configs/full.json --conditioning smoothstep --device cuda

python render_film.py --blender blender --world reproduced/world-full \
  --output reproduced/color-study --cut color-study --width 512 --fps 12 --samples 6 --points 48000

python rebuild_submission_figures.py --outputs reproduced --destination reproduced/figures
```

Use `--python /path/to/python-with-bpy` in place of `--blender blender` when using the Python Blender module. The authored prompt is recorded in the seed image run JSON. The exact full-run prompt knots are in `outputs/world-full/schedule.json`. The original README describes the broader experiment suite and baseline commands. Results may vary with hardware, library versions, and render sampling.

## Evidence and provenance

- `SAMPLE_LEDGER.json` records the saved masked-diffusion cases, candidate seeds and outcomes for recursive runs, and the choice of samples shown.
- `outputs/station-cuda/` holds the released seed RGB, estimated depth, and camera and generation settings. `scene.ply` can be rebuilt with the main CLI from the matching RGB and depth.
- `outputs/world-minimal/` holds the initial and fused cloud used in the matched comparison. `outputs/world-full/` holds the final colored point world and saved views for the four displayed keyframes. Full regeneration creates the complete checkpoint history.
- `outputs/submission-release/` contains the exact figures used in the PDFs. Source and output provenance is described in the report. The experiments used no external inference images, meshes, or training datasets.

## Reproduce the LEGO-style exhibit

The poster and write-up show the first frame of a single procedural loop,
rendered from the full run seeded with 42. The renderer samples saved ceiling
points for the tiled ceiling relief and swatches, and models the other
station elements from simple primitives. There are no downloaded meshes, no
new diffusion calls, and no synthetic test geometry in this exhibit.

The following Blender 5.2.5 Cycles settings were used. Add `--proof` if
you only need the three inspection stills; its `start.png` is frame 1.
Run without `--proof` for the whole loop. For the prompt-to-render route,
replace the world path with `reproduced/world-full` from above.

```sh
blender -b --python-exit-code 1 --python station_loop.py -- \
  --world outputs/world-full --output reproduced/lego-loop \
  --width 1280 --height 720 --samples 6 --fps 12 --seconds 3 --bays 9 --twist 15 --style lego
```

With the Blender Python module use `python-with-bpy station_loop.py --` in
place of the Blender executable and flags. The file
`outputs/submission-release/lego-frame-01.png` is the selected frame;
`lego.jpg` is its JPEG export for the PDFs.

The 1080p LEGO render is `outputs/lego-exhibit/Team_20_LEGO_Station_1080p.mp4`,
a native 1920 × 1080 Cycles render made from the saved full-run point cloud.
It shows two cycles in six seconds at 12 fps. To render it, run the same
command without `--proof` using `--width 1920 --height 1080 --samples 12
--no-denoise` instead of the still settings. The output is `two-cycles.mp4`.

Muhammad Abtaha Farooq chose the LEGO style, scene objects, and rough layout. Codex suggested some placements and assisted with the Blender implementation, text-prompt brainstorming, and documentation.
