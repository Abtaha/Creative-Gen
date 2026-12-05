# Stations That Never Existed

**Spatially Persistent Architectural Generation through Geometry-Conditioned Diffusion and Semantic Drift**

KAIST AIC313/CS378 CreativeGen · Fall 2026

Team 20: Muhammad Abtaha Farooq, Nurdaulet Absattarov, Alexandru Vlad Ioan.

## Artwork

An empty underground station seems to extend beyond the light. Moving through it exposes areas the world does not yet contain. Those areas are imagined once, reconstructed as colored particles, and carried forward. In the film, perspective and light initially make the station read as familiar infrastructure. Oblique views expose particles, gaps, and the limits of this invented architectural memory.

## Method

SDXL Base generates the initial RGB from a text prompt and seed. Depth Anything V2 estimates metric indoor depth. For pixels `(u,v)`, we interpret the estimate as axial `Z` and backproject `((u−cx)Z/fx, (v−cy)Z/fy, Z)`, applying the camera-to-world rigid transform `Pw = R Pc + t`. Points store sRGB color, generation ID, provenance, heuristic confidence, and estimated local spacing. The calibrated camera uses an assumed 70° horizontal field of view.

The target camera transforms points with `Pc = Rᵀ(Pw−t)`. A z-buffer selects the nearest positive axial depth per pixel. Local, depth-consistent splats fill some sampling holes. The renderer records direct observations, lower-confidence splat fills, and unknown pixels separately. A mask dilates coherent disocclusions only into low-confidence regions.

An SDXL Base Euler loop conditions on the reprojected RGB, prompt tokens, pooled text embedding, and size IDs. At step `i`, known latent patches are reinstated as `x_ref + σᵢ ε_ref`, with one fixed reference noise realization and the clean reference inserted after the final step. Mixed latent cells receive partial conditioning. Pixel-space compositing copies the protected RGB exactly.

Depth Anything predicts depth again after completion. On direct, unedited overlap, we compare raw depth, `a d`, `a d + b`, and `1 / (a / d + b)`. Huber-style iteratively reweighted regression reduces the influence of outliers. Spatially held-out blocks govern selection under positivity, scale, and residual checks. These errors are measured against the preceding **estimated** reconstruction. Axial depth discontinuities, prior-view occlusions, candidate density, and voxel occupancy govern which genuinely unknown points can enter the scene.

The camera follows authored rigid waypoints. It generates only when a coherent unknown region warrants expansion and prior overlap is adequate, with bounded step reduction and transactional checkpoints. At cumulative travel distance `s`, within prompt segment `[s₀,s₁]`, `t=(s−s₀)/(s₁−s₀)`. Positive SDXL token and pooled embeddings use `c=(1−t)c₀+t c₁`, with optional `3t²−2t³` remapping or safeguarded spherical interpolation. The unconditional branch and image-size conditioning stay fixed. Previously fused colors and positions remain immutable.

Blender instances camera-independent spheres sized from point spacing. New and uncertain points differ in radii and material response. sRGB is decoded into linear light. Black space and gaps remain part of the composition. Camera framing is validated against pinhole reprojection before rendering. No diffusion is applied to movie frames.

![Pipeline](architecture.svg)

## Evidence and limits

See [measured results](results.md) for source artifact names, ablations, and experiment counts. Pixel preservation from compositing is a deterministic image operation. It does not validate the depth in a generated region or prove consistency from unseen cameras. Camera priors prevent many occlusion conflicts, but points can float or distort between known views. Point sampling leaves holes even where a surface exists. Prompt conditions are applied only to new areas, so semantic effects can be localized and discretized by accepted keyframes. Architectural identity is assessed qualitatively.

## Related work and resources

- Höllein et al., *Text2Room*, ICCV 2023, integrates text-conditioned image completion and monocular depth into persistent meshes. The present project uses protected point samples and a sphere-based artistic representation. [Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Hollein_Text2Room_Extracting_Textured_3D_Meshes_from_2D_Text-to-Image_Models_ICCV_2023_paper.pdf)
- Liu et al., *Infinite Nature*, ICCV 2021, alternates geometric rendering and image refinement along long trajectories. Our short indoor experiments preserve an explicit append-only point world and only run diffusion at selected keyframes. [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Infinite_Nature_Perpetual_View_Generation_of_Natural_Scenes_From_a_ICCV_2021_paper.html)
- Lugmayr et al., *RePaint*, CVPR 2022, conditions a pretrained denoiser on known regions during sampling. The implementation here uses SDXL latents and the Base checkpoint's Euler schedule. [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.html)
- Podell et al., *SDXL*, 2023. [Paper](https://arxiv.org/abs/2307.01952) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- Yang et al., *Depth Anything V2*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/26cfdcd8fe6fd75cc53e92963a656c58-Abstract-Conference.html) · [Transformers metric checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)
- Zwicker et al., *Surface Splatting*, SIGGRAPH 2001, provides context for rendering disconnected point samples. [Paper](https://www.merl.com/publications/TR2001-20)
- Implementation tools. [PyTorch](https://pytorch.org/) · [Diffusers](https://github.com/huggingface/diffusers) · [Transformers](https://github.com/huggingface/transformers) · [Open3D](https://www.open3d.org/) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [Accelerate](https://huggingface.co/docs/accelerate/) · [Safetensors](https://huggingface.co/docs/safetensors/) · [Blender](https://docs.blender.org/manual/en/5.2/render/) · [FFmpeg](https://ffmpeg.org/)

## Reproduce and submit

Use the commands in the [repository README](../README.md). Release evidence begins with a seed-42 SDXL image generated by this repository. No external image or mesh assets were used as inference inputs, and no fine-tuning was performed. Codex assisted with code and experimental documentation, including drafting architectural prompt variants. The authored prompts and configurations are in source, and each run records the prompt, seed or deterministic seed schedule, and camera pose.

Muhammad Abtaha Farooq chose the LEGO style, scene objects, and rough layout. Codex suggested some placements and assisted with the Blender implementation, text-prompt brainstorming, and documentation.

KLMS requires one archive named `20.zip` containing the official-template poster PDF, the write-up PDF, and reproducible source code and data. Each PDF is limited to 10 MB. The write-up body is capped at four A4 pages excluding references and must include the team identification. The two PDFs are named `Team_20_poster.pdf` and `Team_20_writeup.pdf` inside the archive. The submission PDFs were produced from the course poster template and saved outputs. The official live pitch is one minute, so the presentation file also includes a one-minute version. [Course assignment](https://generative-models.kaist.ac.kr/creativegen/) · [AI coding policy](https://generative-models.kaist.ac.kr/#ai-coding-assistant-tool-policy)
