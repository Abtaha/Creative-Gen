"""Run the original text-to-point-cloud pipeline on the private demo host."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from serve import ROOT, build_server

LOG = logging.getLogger("creativegen-world")
STAGES = ("seed", "reproject", "mask", "complete", "fusion")
FILES = dict(zip(STAGES[1:], ("before/rgb.png", "mask.png", "completed.png", "after/rgb.png")))
MAX_PNG = 5_000_000
KEEP_JOBS = 2


class NoAcceptedView(RuntimeError):
    pass


def launch(command, timeout):
    # User input is a single argv element, never a shell expression. Do not log
    # stdout or the arguments: subprocess failures can contain the visitor prompt.
    try:
        subprocess.run(command, cwd=ROOT, check=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Pipeline stage timed out") from None
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Pipeline stage exited with code {exc.returncode}") from None


def accepted_result(world):
    state = json.loads((world / "state.json").read_text())
    if not state["checkpoints"]:
        raise NoAcceptedView()
    folder = (world / state["checkpoints"][0]).resolve()
    if not folder.is_relative_to(world.resolve()):
        raise ValueError("Checkpoint outside the job directory.")
    data = json.loads((folder / "keyframe.json").read_text())
    stats = data["target"]
    return folder, {
        "before": stats["before_unknown"],
        "after": stats["after_unknown"],
        "added": data["fusion"]["accepted"],
    }


def make_runner(device="cuda"):
    def run(prompt, seed, publish, progress):
        with tempfile.TemporaryDirectory(prefix="creativegen-world-") as name:
            base = Path(name)
            source, world, config = base / "source", base / "world", base / "live.json"
            progress("Generating the SDXL seed and estimating metric depth…")
            launch([sys.executable, str(ROOT / "main.py"), "--device", device,
                    "--prompt", prompt, "--seed", str(seed), "--width", "1024",
                    "--height", "1024", "--steps", "30", "--guidance", "7",
                    "--no-view", "--output-dir", str(source)], timeout=180)
            publish("seed", (source / "rgb.png").read_bytes())

            # One accepted keyframe, bounded retries and the original quality gates.
            # 768px is a fast preview, not the paper's 1024px evaluation.
            options = json.loads((ROOT / "configs/minimal.json").read_text())
            options.update(resolution=768, steps=24, seed=seed, max_generated=1, retries=1,
                           waypoints=options["waypoints"][:4], prompts=[[0, prompt]])
            config.write_text(json.dumps(options))
            progress("Moving the camera, masking gaps, inpainting and checking depth alignment…")
            launch([sys.executable, str(ROOT / "world.py"), "--source", str(source),
                    "--output-dir", str(world), "--config", str(config),
                    "--conditioning", "constant", "--device", device], timeout=300)
            folder, metrics = accepted_result(world)
            for stage, relative in FILES.items():
                publish(stage, (folder / relative).read_bytes())
            return metrics
    return run


class WorldJobStore:
    world_mode = True

    def __init__(self, runner):
        self.runner = runner
        self.jobs = {}
        self.active = None
        self.lock = threading.Lock()

    def start(self, prompt, seed):
        with self.lock:
            if self.active is not None:
                return None
            while len(self.jobs) >= KEEP_JOBS:
                del self.jobs[next(iter(self.jobs))]
            job = uuid.uuid4().hex
            self.active = job
            self.jobs[job] = {"id": job, "state": "running", "seed": seed,
                              "message": "Starting the SDXL pipeline…", "images": {}}
        threading.Thread(target=self._run, args=(job, prompt, seed), daemon=True).start()
        return job

    def _run(self, job, prompt, seed):
        def publish(stage, image):
            if stage not in STAGES or not (8 < len(image) <= MAX_PNG) or not image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid preview artifact.")
            with self.lock:
                self.jobs[job]["images"][stage] = image

        def progress(message):
            with self.lock:
                self.jobs[job]["message"] = message

        try:
            metrics = self.runner(prompt, seed, publish, progress)
            with self.lock:
                if set(self.jobs[job]["images"]) != set(STAGES):
                    raise ValueError("Not all stages produced artifacts.")
            result = {"state": "ready", "metrics": metrics, "message": "All five stages are ready."}
        except NoAcceptedView:
            result = {"state": "failed", "message": "No candidate view passed the geometry checks. Your seed is saved below. Try another seed or a prompt with a clear receding platform."}
        except Exception as exc:
            LOG.warning("World job failed: %s", type(exc).__name__)
            result = {"state": "failed", "message": "The GPU pipeline failed or timed out. Any completed frames are still available."}
        with self.lock:
            self.jobs[job].update(result)
            self.active = None

    def get(self, job):
        with self.lock:
            data = self.jobs.get(job)
            if data is None:
                return None
            return {**{k: v for k, v in data.items() if k != "images"},
                    "stages": {key: f"/api/jobs/{job}/{key}" for key in data["images"]}}

    def read_asset(self, job, stage):
        with self.lock:
            return self.jobs.get(job, {}).get("images", {}).get(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA is not available; activate the course GPU environment.")
    logging.basicConfig(level=logging.INFO)
    store = WorldJobStore(make_runner())
    with build_server(store, ROOT / "demo", args.port) as server:
        LOG.info("Private preview at http://127.0.0.1:%d/generate.html", server.server_port)
        server.serve_forever()


if __name__ == "__main__":
    main()
