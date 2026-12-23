#!/usr/bin/env python3
"""Tests for gateway.py against a fake Ollama. Standard library only:

    python3 -m unittest deploy/linux/llm/test_gateway.py -v
"""

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gateway  # noqa: E402


class FakeOllama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *a):
        pass

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        FakeOllama.seen.append(("GET", self.path, dict(self.headers), b""))
        data = json.dumps({"models": [{"name": "qwen3.5:2b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        FakeOllama.seen.append(("HEAD", self.path, dict(self.headers), b""))
        self.send_response(200)
        self.send_header("Content-Length", "17")
        self.end_headers()

    def do_POST(self):
        b = self.body()
        FakeOllama.seen.append(("POST", self.path, dict(self.headers), b))
        if b"die-midstream" in b:
            # One token, then the model server dies (no chunk terminator), like an OOM kill.
            sse = b"sse" in b
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if sse else "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            line = b'data: {"i": 0}\n\n' if sse else b'{"i": 0, "done": false}\n'
            self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        # Stream three NDJSON tokens, 0.3 s apart, chunked (like Ollama).
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for i in range(3):
                line = json.dumps({"i": i, "done": i == 2}).encode() + b"\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
                time.sleep(0.3)
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(server):
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server.server_address[1]


class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.up_port = start(cls.up)
        cls.key = "fk_" + "a" * 40
        cls.key2 = "fk_" + "b" * 40
        cls.tmp = tempfile.TemporaryDirectory()
        kf = os.path.join(cls.tmp.name, "api-keys")
        with open(kf, "w") as f:
            f.write("# test keys\nlaptop %s\nphone %s\n" % (gateway.digest(cls.key), gateway.digest(cls.key2)))
        cfg = {
            "upstream": gateway.Upstream("http://127.0.0.1:%d" % cls.up_port),
            "keys": gateway.load_keys(kf),
            "throttle": gateway.Throttle(limit=5, window=60, block=300),
            "ctx": 16384,
            "threads": 4,
            "keep_alive": -1,
            "resident": {"qwen3.5:2b"},
            "on_demand_keep_alive": "30m",
            "max_body": 1 << 20,
            "trust_forwarded": True,
            "strip_headers": {"authorization", "x-api-key"},
        }
        cls.gw = gateway.make_server(gateway.ServeHandler, ("127.0.0.1", 0), cfg)
        cls.gw_port = start(cls.gw)
        ccfg = {
            "upstream": gateway.Upstream("http://127.0.0.1:%d" % cls.gw_port),
            "key": cls.key,
            "max_body": 1 << 20,
            "strip_headers": {"authorization", "x-api-key"},
        }
        cls.cl = gateway.make_server(gateway.ClientHandler, ("127.0.0.1", 0), ccfg)
        cls.cl_port = start(cls.cl)

    @classmethod
    def tearDownClass(cls):
        for s in (cls.cl, cls.gw, cls.up):
            s.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        FakeOllama.seen.clear()

    def req(self, method, path, body=None, headers=None, port=None):
        c = http.client.HTTPConnection("127.0.0.1", port or self.gw_port, timeout=10)
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    def auth(self, k=None):
        return {"Authorization": "Bearer " + (k or self.key), "X-Forwarded-For": "100.64.0.%d" % (id(self) % 250)}

    # -- auth ----------------------------------------------------------------------------

    def test_rejects_missing_and_wrong_keys(self):
        r, d = self.req("GET", "/api/tags", headers={"X-Forwarded-For": "100.64.1.1"})
        self.assertEqual(r.status, 401)
        r, _ = self.req("GET", "/api/tags", headers={"Authorization": "Bearer fk_wrongwrongwrongwrong", "X-Forwarded-For": "100.64.1.2"})
        self.assertEqual(r.status, 401)
        self.assertEqual(FakeOllama.seen, [], "nothing may reach the model server without a key")

    def test_accepts_bearer_x_api_key_and_path_key(self):
        r, d = self.req("GET", "/api/tags", headers=self.auth())
        self.assertEqual(r.status, 200)
        self.assertIn(b"qwen3.5:2b", d)
        r, _ = self.req("GET", "/api/tags", headers={"X-API-Key": self.key2})
        self.assertEqual(r.status, 200)
        r, _ = self.req("GET", "/k/%s/api/tags?x=1" % self.key)
        self.assertEqual(r.status, 200)
        # The key is stripped from what the model server sees.
        for _, path, headers, _ in FakeOllama.seen:
            self.assertNotIn(self.key, path)
            self.assertNotIn("Authorization", headers)
            self.assertNotIn("X-Api-Key", headers)
        self.assertEqual(FakeOllama.seen[-1][1], "/api/tags?x=1")

    def test_throttles_repeated_bad_keys(self):
        h = {"Authorization": "Bearer fk_nopenopenopenopenope", "X-Forwarded-For": "100.64.9.9"}
        codes = [self.req("GET", "/api/tags", headers=h)[0].status for _ in range(6)]
        self.assertEqual(codes[:5], [401] * 5)
        self.assertEqual(codes[5], 429)
        # Even the right key is refused from a blocked client for a while...
        good = {"Authorization": "Bearer " + self.key, "X-Forwarded-For": "100.64.9.9"}
        self.assertEqual(self.req("GET", "/api/tags", headers=good)[0].status, 429)
        # ...but other clients are unaffected.
        self.assertEqual(self.req("GET", "/api/tags", headers=self.auth())[0].status, 200)

    def test_healthz_needs_no_key(self):
        r, d = self.req("GET", "/healthz")
        self.assertEqual(r.status, 200)

    # -- policy ----------------------------------------------------------------------------

    def test_model_management_is_refused(self):
        for m, p in [("POST", "/api/pull"), ("POST", "/api/push"), ("DELETE", "/api/delete"), ("POST", "/api/create"), ("POST", "/api/copy"), ("POST", "/api/blobs/sha256:00"), ("GET", "/../etc/passwd")]:
            r, d = self.req(m, p, body=b"{}", headers=self.auth())
            self.assertEqual(r.status, 403, (m, p))
        self.assertEqual(FakeOllama.seen, [])

    def test_inference_endpoints_pass(self):
        for m, p in [("POST", "/api/chat"), ("POST", "/api/generate"), ("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("GET", "/v1/models/qwen3.5:2b"), ("POST", "/api/show"), ("GET", "/api/version"), ("HEAD", "/")]:
            r, d = self.req(m, p, body=b'{"model":"qwen3.5:2b"}' if m == "POST" else None, headers=self.auth())
            self.assertEqual(r.status, 200, (m, p, d))

    def test_native_requests_get_the_reserved_shape(self):
        body = json.dumps({"model": "qwen3.5:2b", "messages": [], "keep_alive": 0, "options": {"num_ctx": 262144, "num_thread": 64, "temperature": 0.2}})
        r, _ = self.req("POST", "/api/chat", body=body, headers=self.auth())
        self.assertEqual(r.status, 200)
        sent = json.loads(FakeOllama.seen[-1][3])
        self.assertEqual(sent["options"]["num_ctx"], 16384)
        self.assertEqual(sent["options"]["num_thread"], 4)
        self.assertEqual(sent["options"]["temperature"], 0.2)
        self.assertEqual(sent["keep_alive"], -1)
        self.assertEqual(sent["messages"], [])
        # OpenAI-compatible bodies only get keep_alive (Ollama applies the model's defaults).
        oai = {"model": "qwen3.5:2b", "messages": [{"role": "user", "content": "hi"}]}
        self.req("POST", "/v1/chat/completions", body=json.dumps(oai), headers=self.auth())
        self.assertEqual(json.loads(FakeOllama.seen[-1][3]), {**oai, "keep_alive": -1})

    def test_only_resident_models_are_pinned(self):
        def sent(path, model, extra=""):
            FakeOllama.seen.clear()
            body = ('{"model":"%s","keep_alive":-1%s}' % (model, extra)).encode()
            self.req("POST", path, body=body, headers=self.auth())
            return json.loads(FakeOllama.seen[-1][3])
        # The resident model stays loaded forever, native or /v1.
        self.assertEqual(sent("/api/chat", "qwen3.5:2b")["keep_alive"], -1)
        self.assertEqual(sent("/v1/chat/completions", "qwen3.5:2b")["keep_alive"], -1)
        # Anything else unloads after the on-demand idle time, even if the client asks for -1.
        b = sent("/api/chat", "qwen2.5-coder:7b")
        self.assertEqual(b["keep_alive"], "30m")
        self.assertEqual(b["options"]["num_ctx"], 16384)
        v = sent("/v1/chat/completions", "qwen2.5-coder:7b", ',"tools":[]')
        self.assertEqual(v["keep_alive"], "30m")
        self.assertNotIn("options", v)  # /v1 bodies only get keep_alive
        self.assertEqual(v["tools"], [])
        self.assertEqual(gateway.model_id("qwen3.5"), "qwen3.5:latest")
        self.assertEqual(gateway.model_id("hf.co/x/y:Q4"), "hf.co/x/y:Q4")

    def test_body_limit(self):
        r, _ = self.req("POST", "/api/chat", body=b"x" * (2 << 20), headers=self.auth())
        self.assertEqual(r.status, 413)

    def test_chunked_request_body(self):
        c = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=10)
        c.putrequest("POST", "/api/generate")
        for k, v in self.auth().items():
            c.putheader(k, v)
        c.putheader("Transfer-Encoding", "chunked")
        c.endheaders()
        for part in (b'{"model":"qwen3.5:2b",', b'"prompt":"hi"}'):
            c.send(b"%x\r\n%s\r\n" % (len(part), part))
        c.send(b"0\r\n\r\n")
        r = c.getresponse()
        r.read()
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(FakeOllama.seen[-1][3])["prompt"], "hi")

    # -- streaming ---------------------------------------------------------------------------

    def test_tokens_stream_through_unbuffered(self):
        c = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=10)
        t0 = time.monotonic()
        c.request("POST", "/api/chat", body=b'{"model":"qwen3.5:2b"}', headers=self.auth())
        r = c.getresponse()
        first = r.read1(4096)  # the first token arrives before the upstream finishes
        t_first = time.monotonic() - t0
        rest = r.read()
        total = time.monotonic() - t0
        c.close()
        self.assertLess(t_first, 0.25, "first token must not wait for the whole response")
        self.assertGreater(total, 0.55)
        self.assertTrue(first.strip())

    def test_lines_arrive_intact(self):
        r, d = self.req("POST", "/api/generate", body=b'{"model":"qwen3.5:2b"}', headers=self.auth())
        lines = [json.loads(x) for x in d.splitlines() if x.strip()]
        self.assertEqual([x["i"] for x in lines], [0, 1, 2])
        self.assertTrue(lines[-1]["done"])

    def test_upstream_dying_midstream_ends_with_an_error_record(self):
        # NDJSON (Ollama native): the stream ends with a parseable {"error": ...} line and a
        # proper chunked terminator, instead of an "incomplete chunked read".
        r, d = self.req("POST", "/api/chat", body=b'{"model":"m","x":"die-midstream"}', headers=self.auth())
        self.assertEqual(r.status, 200)
        lines = [json.loads(x) for x in d.splitlines() if x.strip()]
        self.assertEqual(lines[0]["i"], 0)
        self.assertIn("error", lines[-1])
        # SSE (OpenAI-compatible): same, as a data: event.
        r, d = self.req("POST", "/v1/chat/completions", body=b'{"model":"m","x":"die-midstream sse"}', headers=self.auth())
        events = [json.loads(x[5:]) for x in d.decode().split("\n") if x.startswith("data:")]
        self.assertIn("error", events[-1])

    def test_keys_never_reach_the_log(self):
        seen = []
        orig = gateway.log
        gateway.log = seen.append
        try:
            for path in ("/k/%s/api/tags" % self.key, "/k/%s/api/chat" % ("fk_" + "z" * 40), "/k/%s/api/pull" % self.key):
                self.req("GET" if path.endswith("tags") else "POST", path, body=b"{}")
            self.req("POST", "/k/%s/api/chat" % self.key, body=b'{"x":"die-midstream"}')
        finally:
            gateway.log = orig
        self.assertTrue(seen)
        for m in seen:
            self.assertNotIn(self.key, m)
            self.assertNotIn("z" * 40, m)
        self.assertEqual(gateway.redact("/k/%s/v1/x?y=1" % self.key), "/k/<key>/v1/x?y=1")

    # -- client forwarder ------------------------------------------------------------------------

    def test_client_forwarder_adds_the_key(self):
        r, d = self.req("POST", "/api/chat", body=b'{"model":"qwen3.5:2b"}', port=self.cl_port)
        self.assertEqual(r.status, 200)
        self.assertEqual(len(d.splitlines()), 3)
        r, d = self.req("GET", "/api/tags", port=self.cl_port)
        self.assertEqual(r.status, 200)

    def test_client_forwarder_refuses_web_pages(self):
        r, _ = self.req("POST", "/api/chat", body=b"{}", headers={"Origin": "https://evil.example"}, port=self.cl_port)
        self.assertEqual(r.status, 403)
        r, _ = self.req("POST", "/api/chat", body=b"{}", headers={"Host": "evil.example:11434"}, port=self.cl_port)
        self.assertEqual(r.status, 403)
        self.assertEqual(FakeOllama.seen, [])

    # -- helpers ---------------------------------------------------------------------------------

    def test_keys_file_rejects_plaintext_keys(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("laptop fk_plaintextkeyplaintextkey\n")
        try:
            with self.assertRaises(ValueError):
                gateway.load_keys(f.name)
        finally:
            os.unlink(f.name)

    def test_check_key(self):
        keys = [("a", gateway.digest("k1")), ("b", gateway.digest("k2"))]
        self.assertEqual(gateway.check_key(keys, "k2"), "b")
        self.assertIsNone(gateway.check_key(keys, "k3"))
        self.assertIsNone(gateway.check_key(keys, ""))

    def test_shape_body_leaves_non_json_alone(self):
        self.assertEqual(gateway.shape_body(b"not json", 1, 2, -1), b"not json")
        self.assertEqual(gateway.shape_body(b"[1,2]", 1, 2, -1), b"[1,2]")



class ModelDownTest(unittest.TestCase):
    """The model server is stopped: paused on purpose (frost-mode quantum) vs starting."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.key = "fk_" + "c" * 40
        kf = os.path.join(self.tmp.name, "api-keys")
        with open(kf, "w") as f:
            f.write("laptop %s\n" % gateway.digest(self.key))
        self.state = os.path.join(self.tmp.name, "state")
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
        s.close()  # nothing listens here: connection refused, like a stopped Ollama
        cfg = {
            "upstream": gateway.Upstream("http://127.0.0.1:%d" % dead),
            "keys": gateway.load_keys(kf),
            "throttle": gateway.Throttle(),
            "ctx": 0, "threads": 0, "keep_alive": -1, "max_body": 1 << 20,
            "trust_forwarded": False, "strip_headers": {"authorization", "x-api-key"},
            "state_file": self.state,
        }
        self.gw = gateway.make_server(gateway.ServeHandler, ("127.0.0.1", 0), cfg)
        self.port = start(self.gw)

    def tearDown(self):
        self.gw.shutdown()
        self.gw.server_close()
        self.tmp.cleanup()

    def ask(self, key=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", "/api/chat", body=b'{"model":"m"}', headers={"Authorization": "Bearer " + (key or self.key)})
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        return r, body

    def test_paused(self):
        with open(self.state, "w") as f:
            f.write("MODE=quantum\nSINCE=2026-12-15T10:00:00\nMODELS=qwen3.5:2b\n")
        r, body = self.ask()
        self.assertEqual(r.status, 503)
        self.assertEqual(body["state"], "paused")
        self.assertEqual(body["model"], "qwen3.5:2b")
        self.assertEqual(r.getheader("Retry-After"), "300")

    def test_starting(self):
        with open(self.state, "w") as f:
            f.write("MODE=ai\n")
        r, body = self.ask()
        self.assertEqual((r.status, body["state"], r.getheader("Retry-After")), (503, "starting", "10"))
        os.unlink(self.state)  # no state file at all: same answer
        self.assertEqual(self.ask()[1]["state"], "starting")

    def test_paused_state_needs_a_key(self):
        with open(self.state, "w") as f:
            f.write("MODE=quantum\n")
        r, body = self.ask("fk_" + "z" * 40)
        self.assertEqual(r.status, 401)
        self.assertNotIn("state", body)


class SdNotifyTest(unittest.TestCase):
    def test_ready_reaches_systemd_socket(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "notify")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            srv.bind(path)
            srv.settimeout(2)
            old = os.environ.get("NOTIFY_SOCKET")
            os.environ["NOTIFY_SOCKET"] = path
            try:
                gateway.sd_notify("READY=1")
                self.assertEqual(srv.recv(64), b"READY=1")
            finally:
                srv.close()
                if old is None:
                    del os.environ["NOTIFY_SOCKET"]
                else:
                    os.environ["NOTIFY_SOCKET"] = old

    def test_no_socket_is_a_no_op(self):
        old = os.environ.pop("NOTIFY_SOCKET", None)
        try:
            gateway.sd_notify("READY=1")
        finally:
            if old is not None:
                os.environ["NOTIFY_SOCKET"] = old

if __name__ == "__main__":
    unittest.main()
