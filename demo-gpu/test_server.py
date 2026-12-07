"""Exercise the HTTP and job lifecycle without requiring model weights."""
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen, Request

from serve import build_server, JobStore, parse_submission

FIXTURE = b"\x89PNG\r\n\x1a\n" + b"test fixture, not a real render"


class Tests(unittest.TestCase):
    def test_validation(self):
        for invalid in [None, {}, {"prompt": " ", "seed": 1}, {"prompt": "a", "seed": True},
                        {"prompt": "a", "seed": -1}, {"prompt": "a", "seed": 0, "image": "foo"}]:
            with self.assertRaises(ValueError):
                parse_submission(invalid)
        self.assertEqual(parse_submission({"prompt": " test ", "seed": 42}), ("test", 42))

    def test_http_lifecycle(self):
        unblock = threading.Event()
        seen = []

        def fake(prompt, seed):
            seen.append((prompt, seed))
            if not unblock.wait(4):
                raise RuntimeError("fixture timed out")
            return FIXTURE

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "prompt.html").write_text("<h1>Station</h1>")
            with build_server(JobStore(fake), path, port=0) as srv:
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                base = f"http://127.0.0.1:{srv.server_port}"
                try:
                    with urlopen(base + "/api/status") as r:
                        self.assertEqual(json.load(r)["steps"], 30)
                    with urlopen(base + "/prompt.html") as r:
                        self.assertIn(b"Station", r.read())
                    data = json.dumps({"prompt": "glass station", "seed": 42}).encode()
                    endpoint = base + "/api/jobs"
                    headers = {"Content-Type": "application/json", "Origin": base}
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(endpoint, data=data, headers={**headers, "Origin": "https://unrelated.example"}))
                    self.assertEqual(err.exception.code, 403)
                    with urlopen(Request(endpoint, data=data, headers=headers)) as r:
                        self.assertEqual(r.status, 202)
                        job = json.load(r)
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(endpoint, data=data, headers=headers))
                    self.assertEqual(err.exception.code, 409)
                    unblock.set()
                    for _ in range(100):
                        with urlopen(base + "/api/jobs/" + job["id"]) as r:
                            result = json.load(r)
                        if result["state"] != "running":
                            break
                        time.sleep(.02)
                    self.assertEqual(result["state"], "ready")
                    self.assertEqual(seen, [("glass station", 42)])
                    with urlopen(base + result["image"]) as r:
                        self.assertEqual(r.headers.get_content_type(), "image/png")
                        self.assertEqual(r.read(), FIXTURE)
                finally:
                    unblock.set()
                    srv.shutdown()
                    t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
