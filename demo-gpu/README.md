# Live text-to-station demo
This is the original project's **seed-image generation stage**, using pretrained SDXL Base 1.0. It accepts text and a seed only; no reference image is accepted. The generated 1,024-square image uses 30 steps and CFG 7. It does **not** generate or fuse a new 3D world or a LEGO flythrough. Those still use the recorded outputs in `demo/`.

On a CUDA host, install the PyTorch/CUDA build and pinned dependencies from [REPRODUCE.md](../REPRODUCE.md). From the repo root:

```sh
python demo-gpu/serve.py --port 8765
```

The model warms up once; the server then announces readiness. Open `http://127.0.0.1:8765/prompt.html` locally. If the GPU is on a server you already have SSH access to, keep the service on loopback and forward the **same local and remote port**:

```sh
ssh -N -L 8765:127.0.0.1:8765 YOUR_GPU_HOST
```

After the tunnel opens, use the same browser URL. One job runs at a time. The server holds the four most recent outputs in memory and clears them when it exits. Keep it private: do not expose this service directly to the internet. The public Vercel exhibit remains standalone and does not proxy or store prompts.

## Five live stages on the course GPU

Run this from a fresh checkout of `preview/station-prompt` inside the CUDA environment:

```sh
python -m unittest discover -s demo-gpu
python demo-gpu/full.py --port 8766
```

From an authorized computer on the course VPN, open an SSH tunnel to the same port:

```sh
ssh -N -L 8766:127.0.0.1:8766 YOUR_GPU_HOST
```

Use `http://127.0.0.1:8766/generate`. The same page detects this private backend and displays five real artifacts from the submitted prompt: seed, novel-view reprojection, mask, SDXL completion and aligned point-cloud fusion. The loopback Vercel-free mode uses SDXL Base and Depth Anything V2. It generates one accepted novel view at 768px after a 1024px seed; the 1080p LEGO reel on the exhibit is still a recorded Blender render. If the geometry gates reject all candidates, the UI keeps the seed and reports the failure instead of substituting recorded stages.

Jobs run one at a time, have bounded inference times, and use temporary directories. Only the two most recent jobs' display images live in process memory. Keep the listener on loopback and use the SSH tunnel; do not expose or share the course GPU with unapproved users. This does not modify the live Vercel deployment.
