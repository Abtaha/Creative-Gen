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
