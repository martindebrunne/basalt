"""Once shutdown has begun, a request still in flight does not start the engine again; a supervisor's
quit file stops the server the Ctrl+C way."""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.errors import EngineDied
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class Stopping(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_a_stopped_server_does_not_restart_the_engine(self):
        self.svc.load()
        self.assertEqual(self.engine.starts, 1)
        self.svc.stop()
        self.engine.close()                              # what shutdown does next
        with self.assertRaises(EngineDied):
            self.svc.load()
        with self.assertRaises(EngineDied):
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.starts, 1)

    def test_a_request_after_stop_is_a_503(self):
        self.svc.load()
        self.svc.stop()
        self.engine.close()
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        with caught.exception:
            self.assertEqual(caught.exception.code, 503)
        self.assertEqual(self.engine.starts, 1)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_a_second_term_does_not_cut_the_stop_short(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            time.sleep(1)                               # the handler goes in just after this line
            p.send_signal(signal.SIGTERM)
            p.send_signal(signal.SIGTERM)
            out, _ = p.communicate(timeout=30)
        finally:
            p.kill()
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)

    def test_shutdown_stops_the_service_first(self):
        source = (ROOT / "serve/server.py").read_text()
        closers = source[source.index("closers = ["):]
        self.assertLess(closers.index("router.stop"), closers.index("s.engine"))


class QuitFile(unittest.TestCase):
    """--quit-file: a supervisor's stop file. The server sees it and takes Ctrl+C's path; without it
    the file's absence changes nothing."""

    def spawn(self, quit_file):
        """The mock-engine server up to its ready line, or the test fails: a bounded wait (the timer's
        kill ends the read loop when the server never comes up)."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port),
                              "--quit-file", str(quit_file)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        timer = threading.Timer(30, p.kill)
        timer.start()
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            else:
                self.fail("the server never became ready")
        finally:
            timer.cancel()
        return p

    def test_the_quit_file_stops_the_server_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            quit_file = Path(d) / "quit"
            p = self.spawn(quit_file)
            quit_file.write_text("")
            try:
                out, _ = p.communicate(timeout=30)
            finally:
                p.kill()
            self.assertEqual(p.returncode, 0, out)
            self.assertIn("[server] stopped", out)
            self.assertNotIn("Traceback", out)

    def test_without_the_quit_file_the_server_runs(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.spawn(Path(d) / "quit")           # never created
            time.sleep(2.5)                            # the loop checks every second: nothing stops it
            self.assertIsNone(p.poll())
            p.terminate()
            try:
                p.communicate(timeout=30)
            finally:
                p.kill()


if __name__ == "__main__":
    unittest.main()
