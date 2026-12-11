#!/usr/bin/env python3
"""Frost Console: a local web UI for the frost GPU broker.

Serves index.html on 127.0.0.1 and exposes a small JSON/SSE API that drives frostd:
system info, the GPU self-test, fb-cuda examples and test suites, capsules (through the
frostd control socket) and the GPU kernel log.

The API can launch code on the GPU, so it only listens on localhost, checks the Host header
(no DNS rebinding) and requires a random per-launch token (no cross-site requests).

    python3 tools/frost-console/console.py [--port 7878] [--open]
"""
import argparse, glob, json, os, re, secrets, shutil, socket, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REL = os.path.join(REPO, "target", "release")
TOKEN = secrets.token_urlsafe(18)
SOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "frost", "frostd.sock")
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}  # plus --allow-host names (e.g. a tailnet name)
GPU_LOCK = threading.Lock()  # one GPU job (self-test / lab run) at a time


def frostd():
    local = os.path.expanduser("~/.local/bin/frostd")
    return local if os.path.exists(local) else os.path.join(REL, "frostd")


def sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


def test_bins():
    """fb-cuda integration test binaries (never the .d dep files)."""
    out = {}
    for p in glob.glob(os.path.join(REL, "build", "fb-cuda", "*", "out", "*-*")):
        name = os.path.basename(p).rsplit("-", 1)[0]
        if not p.endswith(".d") and os.access(p, os.X_OK) and name in ("abi", "classical", "gemm", "quantum", "sample"):
            if name not in out or os.path.getmtime(p) > os.path.getmtime(out[name]):
                out[name] = p
    return out


def jobs():
    j = {}
    for ex, label in [("saxpy", "SAXPY"), ("gemm_bench", "GEMM BENCH"), ("quantum_ghz", "QUANTUM GHZ"),
                      ("with_vs_without", "GPU vs CPU")]:
        p = os.path.join(REL, "examples", ex)
        if os.path.exists(p):
            j[ex] = {"label": label, "kind": "example", "cmd": [p]}
    tb = test_bins()
    if tb:
        j["cuda-tests"] = {"label": "CUDA TEST SUITES", "kind": "tests",
                           "cmd": [[tb[k]] for k in sorted(tb)], "names": sorted(tb)}
    vk = os.path.join(REPO, "tools", "vk-probe", "target", "release", "vk-probe")
    if os.path.exists(vk):
        j["vk-probe"] = {"label": "VK PROBE", "kind": "probe", "cmd": [vk, "--timeout-ms", "5000"]}
    return j


_sys_cache = {"t": 0, "v": None}


def system_info():
    if time.time() - _sys_cache["t"] < 10 and _sys_cache["v"]:
        v = dict(_sys_cache["v"])
    else:
        v = {"kernel": os.uname().release}
        _, rpm = sh(["rpm", "-q", "--qf", "%{VERSION}-%{RELEASE}", "mesa-vulkan-drivers"])
        v["mesa"] = rpm.strip()
        _, mods = sh(["sh", "-c", "lsmod | awk '{print $1}'"])
        v["kmod"] = next((m for m in ("gravity", "asahi_m4", "asahi") if m in mods.split()), "none")
        _, vk = sh(["vulkaninfo", "--summary"], timeout=15)
        devs = []
        for blk in re.split(r"^GPU\d+:\s*$", vk, flags=re.M)[1:]:
            d = {k: (re.search(rf"{k}\s*=\s*(.+)", blk) or [None, ""])[1].strip()
                 for k in ("deviceName", "deviceType", "driverName", "driverInfo", "apiVersion")}
            if d["deviceName"]:
                devs.append(d)
        v["vulkan"] = devs
        rc, info = sh([frostd(), "info"], timeout=20)
        v["frostd_ok"] = rc == 0
        v["info"] = {k.strip(): val.strip() for k, val in
                     (l.split(":", 1) for l in info.splitlines() if ":" in l and not l.startswith("frostd"))}
        _sys_cache.update(t=time.time(), v=v)
        v = dict(v)
    _, st = sh(["systemctl", "--user", "is-active", "frostd"])
    v["daemon"] = st.strip()
    _, en = sh(["systemctl", "--user", "is-enabled", "frostd"])
    v["daemon_enabled"] = en.strip()
    v["socket"] = os.path.exists(SOCK)
    return v


def ctl(req):
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5)
            s.connect(SOCK)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        return json.loads(buf or b"{}")
    except (OSError, ValueError) as e:
        return {"ok": False, "offline": True, "err": str(e)}


def capsules():
    out = []
    for p in sorted(glob.glob(os.path.join(REPO, "capsules", "*.toml"))):
        txt = open(p).read()
        g = lambda k: (re.search(rf'^\s*{k}\s*=\s*"?([^"\n]+)"?', txt, re.M) or [None, ""])[1]
        exe = os.path.normpath(os.path.join(os.path.dirname(p), g("exec")))
        out.append({"file": os.path.relpath(p, REPO), "name": g("name"), "arena_mb": g("arena_mb"),
                    "built": os.path.exists(exe), "danger": os.path.basename(p) in ("evil.toml", "mem-hog.toml", "hash-flood.toml")})
    return out


def klog():
    # --grep matches the MESSAGE field only, so the hostname (often "gravity") cannot match.
    # Drivers can log the same warning tens of thousands of times; drop those before tailing.
    _, out = sh(["sh", "-c", "journalctl -k -b --no-pager -o short-monotonic --grep "
                 "'(?i)asahi|gravity|agx|\\bdrm\\b|G16|\\bgpu\\b' | grep -v 'already unmapped' | tail -n 600"], timeout=20)
    msg = lambda l: l.split(" kernel: ", 1)[-1]  # the hostname may itself be "gravity"
    lines = [l for l in out.splitlines() if re.search(r"asahi|gravity|agx|\bdrm\b|G16|\bgpu\b", msg(l), re.I)
             and "already unmapped" not in l and "RTKit: syslog" not in l and "Hostname set" not in l]
    ts = lambda l: float((re.match(r"\[\s*([\d.]+)\]", l) or [0, 0])[1])
    lines.sort(key=ts)  # journalctl --grep -n can come back newest-first
    return [{"t": l, "err": bool(re.search(r"fault|fail|error|timeout|hang|EIO|ENODEV", msg(l), re.I))
             and "module verification failed" not in l} for l in lines[-250:]]


class H(BaseHTTPRequestHandler):
    server_version = "FrostConsole/1"

    def log_message(self, *a):
        pass

    def authed(self, q):
        # Only known names (blocks DNS rebinding). The port is ignored because a proxy such as
        # `tailscale serve` forwards the client's Host, which carries the proxy's port.
        host = self.headers.get("Host", "").rsplit(":", 1)[0].rstrip(".").lower()
        if host not in ALLOWED_HOSTS:
            return False
        tok = self.headers.get("X-Frost-Token") or q.get("t", [""])[0]
        return secrets.compare_digest(tok, TOKEN)

    def send_json(self, v, code=200):
        b = json.dumps(v).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            b = open(os.path.join(HERE, "index.html"), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; font-src https://fonts.gstatic.com; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com")
            self.end_headers()
            self.wfile.write(b)
            return
        if not self.authed(q):
            return self.send_json({"ok": False, "err": "bad token or host"}, 403)
        if u.path == "/api/system":
            return self.send_json(system_info())
        if u.path == "/api/ps":
            return self.send_json(ctl({"cmd": "ps"}))
        if u.path == "/api/capsules":
            return self.send_json(capsules())
        if u.path == "/api/jobs":
            return self.send_json({k: {"label": v["label"], "kind": v["kind"]} for k, v in jobs().items()})
        if u.path == "/api/klog":
            return self.send_json(klog())
        if u.path == "/api/selftest":
            return self.stream([[frostd(), "gpu-selftest"]])
        if u.path == "/api/run":
            j = jobs().get(q.get("job", [""])[0])
            if not j:
                return self.send_json({"ok": False, "err": "unknown job"}, 404)
            return self.stream(j["cmd"] if j["kind"] == "tests" else [j["cmd"]], j.get("names"))
        self.send_json({"ok": False, "err": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if not self.authed(parse_qs(u.query)):
            return self.send_json({"ok": False, "err": "bad token or host"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.send_json({"ok": False, "err": "bad json"}, 400)
        if u.path == "/api/daemon":
            act = body.get("action")
            if act not in ("start", "stop", "restart"):
                return self.send_json({"ok": False, "err": "bad action"}, 400)
            rc, out = sh(["systemctl", "--user", act, "frostd"], timeout=30)
            _sys_cache["t"] = 0
            return self.send_json({"ok": rc == 0, "out": out})
        if u.path == "/api/launch":
            ok = {c["file"] for c in capsules()}
            f = body.get("file", "")
            if f not in ok:
                return self.send_json({"ok": False, "err": "unknown capsule"}, 400)
            return self.send_json(ctl({"cmd": "launch", "manifest": os.path.join(REPO, f)}))
        if u.path == "/api/kill":
            return self.send_json(ctl({"cmd": "kill", "name": str(body.get("name", ""))}))
        self.send_json({"ok": False, "err": "not found"}, 404)

    def stream(self, cmds, names=None):
        """Run commands one after another and stream their output as server-sent events."""
        if not GPU_LOCK.acquire(blocking=False):
            return self.send_json({"ok": False, "err": "another GPU job is running"}, 409)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def ev(kind, data):
                self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

            rc_all = 0
            for i, cmd in enumerate(cmds):
                if names:
                    ev("section", names[i])
                t0 = time.time()
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     cwd=REPO, bufsize=1)
                try:
                    for line in p.stdout:
                        ev("line", line.rstrip("\n"))
                    rc = p.wait(timeout=600)
                except (BrokenPipeError, ConnectionResetError):
                    p.kill()
                    p.wait()
                    return
                rc_all = rc_all or rc
                ev("exit", {"rc": rc, "ms": round((time.time() - t0) * 1e3, 1), "name": names[i] if names else None})
            ev("done", {"rc": rc_all})
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            GPU_LOCK.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7878)
    ap.add_argument("--open", action="store_true", help="open the console in the default browser")
    ap.add_argument("--allow-host", action="append", default=[],
                    help="also accept this Host name (e.g. the tailnet name when served by `tailscale serve`)")
    ap.add_argument("--token-file", help="keep the access token in this file (created 0600) so the URL survives restarts")
    a = ap.parse_args()
    ALLOWED_HOSTS.update(h.rstrip(".").lower() for h in a.allow_host)
    global TOKEN
    if a.token_file:
        os.makedirs(os.path.dirname(os.path.abspath(a.token_file)), mode=0o700, exist_ok=True)
        try:
            with open(a.token_file) as f:
                TOKEN = f.read().strip() or TOKEN
        except FileNotFoundError:
            fd = os.open(a.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(TOKEN + "\n")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/?t={TOKEN}"
    print(f"Frost Console → {url}", flush=True)
    if a.open and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
