"""Exercise the private 5-stage HTTP workflow without CUDA/model downloads."""
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from full import STAGES, NoAcceptedView, WorldJobStore, accepted_result
from serve import ROOT, build_server

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZoAAAAASUVORK5CYII=")


class WorldTests(unittest.TestCase):
    def test_accepted_checkpoint_metrics(self):
        with tempfile.TemporaryDirectory() as root:
            world = Path(root)
            (world / "state.json").write_text('{"checkpoints":[]}')
            with self.assertRaises(NoAcceptedView):
                accepted_result(world)
            p = world / "checkpoints/001"
            p.mkdir(parents=True)
            (p / "keyframe.json").write_text('{"target":{"before_unknown":0.3,"after_unknown":0.1},"fusion":{"accepted":285}}')
            (world / "state.json").write_text('{"checkpoints":["checkpoints/001"]}')
            found, metrics = accepted_result(world)
            self.assertEqual(found, p.resolve())
            self.assertEqual(metrics, {"before": .3, "after": .1, "added": 285})

    def test_full_http_flow(self):
        pause = threading.Event()
        shown = threading.Event()
        seen = []

        def fake(prompt, seed, publish, progress):
            seen.append((prompt, seed))
            publish("seed", PNG)
            shown.set()
            if not pause.wait(4):
                raise RuntimeError("Timed out")
            progress("world updated")
            for stage in STAGES[1:]:
                publish(stage, PNG)
            return {"before": .3, "after": .1, "added": 285}

        with build_server(WorldJobStore(fake), ROOT / "demo", port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            def get(path):
                with urlopen(base + path, timeout=3) as response:
                    return json.load(response)
            def start(origin=base):
                request = Request(base + "/api/jobs", data=b'{"prompt":"a neon station","seed":13}',
                                  headers={"Content-Type":"application/json","Origin":origin})
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(response.status, 202)
                    return json.load(response)
            try:
                with urlopen(base + "/generate", timeout=3) as response:
                    self.assertIn(b"From prompt to 3D", response.read())
                self.assertTrue(get("/api/world-status")["enabled"])
                with self.assertRaises(HTTPError) as error:
                    start("https://other.example")
                self.assertEqual(error.exception.code, 403)
                error.exception.close()
                job = start()
                self.assertTrue(shown.wait(2))
                poll = "/api/jobs/" + job["id"]
                self.assertEqual(list(get(poll)["stages"]), ["seed"])
                with self.assertRaises(HTTPError) as error:
                    start()
                self.assertEqual(error.exception.code, 409)
                error.exception.close()
                pause.set()
                for _ in range(100):
                    state = get(poll)
                    if state["state"] != "running":
                        break
                    time.sleep(.01)
                self.assertEqual(state["state"], "ready")
                self.assertEqual(seen, [("a neon station", 13)])
                self.assertEqual(set(state["stages"]), set(STAGES))
                self.assertEqual(state["metrics"]["added"], 285)
                for path in state["stages"].values():
                    with urlopen(base + path, timeout=3) as response:
                        self.assertEqual(response.headers.get_content_type(), "image/png")
                        self.assertEqual(response.read(), PNG)
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + poll + "/bogus", timeout=3)
                self.assertEqual(error.exception.code, 404)
                error.exception.close()
            finally:
                pause.set()
                server.shutdown()
                thread.join(timeout=3)

    def test_rejected_run_keeps_seed(self):
        def rejected(prompt, seed, publish, progress):
            publish("seed", PNG)
            raise NoAcceptedView()
        store = WorldJobStore(rejected)
        job = store.start("a station", 99)
        for _ in range(100):
            update = store.get(job)
            if update["state"] != "running":
                break
            time.sleep(.01)
        self.assertEqual(update["state"], "failed")
        self.assertEqual(list(update["stages"]), ["seed"])
        self.assertIsNone(store.read_asset(job, "fusion"))


if __name__ == "__main__":
    unittest.main()
