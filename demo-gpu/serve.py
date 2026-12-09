"""Serve the Team 20 demo and a private text-only SDXL queue."""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("creativegen-demo")
DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
MAX_BODY = 4096
MAX_RECENT = 4
PROMPT_MAX = 420
SEED_MAX = 2**32 - 1


def parse_submission(data):
    if not isinstance(data, dict) or set(data) != {"prompt", "seed"}:
        raise ValueError("Send a text prompt and an integer seed.")
    prompt, seed = data["prompt"], data["seed"]
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= PROMPT_MAX:
        raise ValueError(f"Enter a prompt of 1–{PROMPT_MAX} characters.")
    if type(seed) is not int or not 0 <= seed <= SEED_MAX:
        raise ValueError(f"Enter a seed between 0 and {SEED_MAX}.")
    return prompt.strip(), seed


class JobStore:
    def __init__(self, runner: Callable[[str, int], bytes]):
        self.runner = runner
        self.lock = threading.Lock()
        self.jobs = {}
        self.active = None

    def start(self, prompt, seed):
        with self.lock:
            if self.active is not None:
                return None
            while len(self.jobs) >= MAX_RECENT:
                del self.jobs[next(iter(self.jobs))]
            job = uuid.uuid4().hex
            self.active = job
            self.jobs[job] = {"id": job, "state": "running", "seed": seed}
        threading.Thread(target=self._run, args=(job, prompt, seed), daemon=True).start()
        return job

    def _run(self, job, prompt, seed):
        try:
            png = self.runner(prompt, seed)
            if not png.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Unexpected inference output")
            status = {"state": "ready", "png": png, "image": f"/api/jobs/{job}/image"}
        except Exception:
            LOG.exception("SDXL job failed")
            status = {"state": "failed", "message": "Generation failed. Check the GPU server log."}
        with self.lock:
            self.jobs[job].update(status)
            self.active = None

    def get(self, job):
        with self.lock:
            data = self.jobs.get(job)
            return data.copy() if data else None


def make_runner():
    import torch
    sys.path.insert(0, str(ROOT))
    from generate import load_sdxl

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this live demo.")
    device = torch.device("cuda")
    pipe = load_sdxl(device)

    def run(prompt, seed):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.inference_mode():
            image = pipe(prompt=prompt, width=1024, height=1024, num_inference_steps=30,
                         guidance_scale=7.0, generator=gen).images[0].convert("RGB")
        out = io.BytesIO()
        image.save(out, format="PNG")
        return out.getvalue()
    return run


def build_server(store, static, port=8765):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(static), **kwargs)

        def list_directory(self, path):
            self.send_error(404)
            return None

        def reply(self, code, value, mime="application/json"):
            b = json.dumps(value).encode() if mime == "application/json" else value
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = urlsplit(self.path).path
            world_mode = getattr(store, "world_mode", False)
            if world_mode:
                port = self.server.server_port
                if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                    return self.reply(403, {"message": "Use the local preview origin."})
                if path == "/api/world-status":
                    return self.reply(200, {"enabled": True, "mode": "world"})
                if path in {"/generate", "/prompt", "/prompt.html"}:
                    self.path = "/generate.html"
                    return super().do_GET()
            if path == "/api/status" and not world_mode:
                return self.reply(200, {"enabled": True, "model": DEFAULT_MODEL, "width": 1024, "height": 1024, "steps": 30, "guidance": 7})
            if path.startswith("/api/jobs/"):
                parts = path.strip("/").split("/")
                job = store.get(parts[2]) if len(parts) in (3, 4) else None
                if job and len(parts) == 3:
                    job.pop("png", None)
                    return self.reply(200, job)
                if job and len(parts) == 4 and world_mode:
                    image = store.read_asset(parts[2], parts[3])
                    if image:
                        return self.reply(200, image, "image/png")
                if job and parts[3:] == ["image"] and job["state"] == "ready" and not world_mode:
                    return self.reply(200, job["png"], "image/png")
                return self.reply(404, {"message": "Output not available."})
            if path.startswith("/api/"):
                return self.reply(404, {"message": "Unknown endpoint."})
            return super().do_GET()

        def do_POST(self):
            if urlsplit(self.path).path != "/api/jobs":
                return self.reply(404, {"message": "Unknown endpoint."})
            port = self.server.server_port
            allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            origin = self.headers.get("Origin")
            host = self.headers.get("Host")
            if (origin is not None and origin not in allowed) or host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return self.reply(403, {"message": "Use the local demo origin."})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"message": "Send application/json, not an uploaded file."})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= MAX_BODY:
                    return self.reply(413, {"message": "Request too large or empty."})
                prompt, seed = parse_submission(json.loads(self.rfile.read(length)))
            except (TypeError, ValueError, UnicodeError) as exc:
                return self.reply(400, {"message": "Invalid text prompt or seed."})
            job = store.start(prompt, seed)
            if not job:
                return self.reply(409, {"message": "The GPU is busy. Try again after the current job finishes."})
            return self.reply(202, {"id": job, "state": "running"})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    LOG.info("Loading the original SDXL Base weights on CUDA.")
    runner = make_runner()
    with build_server(JobStore(runner), ROOT / "demo", args.port) as s:
        LOG.info("Text demo ready at http://127.0.0.1:%s/prompt.html", s.server_port)
        s.serve_forever()


if __name__ == "__main__":
    main()
