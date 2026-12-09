# Stations That Never Existed — Team 20 interactive demo
A dependency-free static app serving saved project output images. No upload or inference runs on the public site. The private [GPU mode](../demo-gpu/) enables text-only SDXL generation.
Local: `python3 -m http.server 8765` from this directory. On Vercel use the Other framework preset, no build command, and deploy the directory.
The before/after renders and metric match Figure 3 of the Team 20 write-up; the stage visualizations are the translated-yaw example from Figure 2. The native source flythrough was 1080p; this web copy is 720p H.264.

## Hosted text-to-image preview

The GitHub `preview/station-prompt` branch adds the Vercel-only `/generate` page and a server-side API. It uses FLUX.2 Klein 4B via AI Gateway (not the original SDXL pipeline) and returns one image per prompt. The endpoint accepts calls only on the named Preview branch with model credentials. Keep Vercel Authentication on for the preview. Per-instance concurrency and rate limits are not a global spend cap; if opening public access later, first add a durable quota and a billing limit. No prompt or result is stored in the app. The existing Python/private SDXL demo and recorded evidence are unchanged.

Run `npm ci && npm test` from the repo root. Tests stub the GPU provider; verify a real generation from the protected Vercel preview separately.
