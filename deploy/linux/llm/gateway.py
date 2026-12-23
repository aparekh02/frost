#!/usr/bin/env python3
"""frost-llm gateway: an API-key front door for the sandboxed Ollama on the Mac mini.

Ollama itself has no authentication, so it listens only on 127.0.0.1 inside its sandbox.
This gateway is the only way in from other devices (published to the tailnet by
`tailscale serve`). Python standard library only.

    gateway.py serve   --upstream http://127.0.0.1:11434 --keys FILE [--listen 127.0.0.1:11435]
                       [--ctx 16384] [--threads 4] [--keep-alive -1]
    gateway.py client  --remote http://frost-mini:11434 --key-file FILE [--listen 127.0.0.1:11434]
    gateway.py warm    --upstream http://127.0.0.1:11434 --model qwen3.5:2b [--ctx N] [--threads N]
    gateway.py newkey  NAME        # prints "NAME <sha256>" for the keys file, and the key on stderr
    gateway.py hash                # sha256 of a key read from stdin

serve
  * Auth: `Authorization: Bearer <key>`, `X-API-Key: <key>`, or the key as a path prefix,
    `/k/<key>/api/chat`. The last form exists for clients that only take a base URL
    (OpenUltron reads OLLAMA_HOST): set OLLAMA_HOST=http://frost-mini:11434/k/<key>.
  * The keys file stores only SHA-256 digests (`name hexdigest` per line). Presented keys are
    hashed and compared in constant time; logs name the key, never show it.
  * Only inference and read-only endpoints pass (chat, generate, embeddings, model list,
    OpenAI-compatible /v1). Pulling, pushing, creating or deleting models is refused: models
    are managed on the mini with `frost-llm`.
  * Native requests get the reserved shape forced on them (`--ctx`, `--threads`,
    `--keep-alive`), so every client hits the same resident model instead of making Ollama
    reload it with a different context size, and nobody can unload it or ask for a context
    that would not fit the memory reserved for the model.
  * Repeated bad keys from one client get HTTP 429 for five minutes.
  * Responses stream through unbuffered (NDJSON and SSE token streams).

client (on another computer)
  A localhost forwarder that adds the key, for programs that can neither send a header nor
  take a path in their URL: they talk to http://127.0.0.1:11434 as if Ollama were local.
"""

import argparse
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}
KEY_PATH = re.compile(r"^/k/([A-Za-z0-9_\-]{16,200})(/.*)?$")
KEY_ANY = re.compile(r"/k/[^/?#]+")


def redact(path):
    """A request path as it may appear in logs: any /k/<key> segment replaced."""
    return KEY_ANY.sub("/k/<key>", path or "")

# (method, path) that may pass. Paths are matched without the query string.
ALLOW_EXACT = {
    ("GET", "/"),
    ("HEAD", "/"),
    ("GET", "/api/version"),
    ("GET", "/api/tags"),
    ("GET", "/api/ps"),
    ("POST", "/api/show"),
    ("POST", "/api/chat"),
    ("POST", "/api/generate"),
    ("POST", "/api/embed"),
    ("POST", "/api/embeddings"),
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/embeddings"),
    ("POST", "/v1/responses"),
}
ALLOW_PREFIX = {("GET", "/v1/models/")}
# Native endpoints whose JSON body gets the reserved shape forced on it.
SHAPED = {"/api/chat", "/api/generate", "/api/embed", "/api/embeddings"}
# OpenAI-compatible endpoints: only keep_alive is shaped (Ollama honours it in the body).
OPENAI_SHAPED = {"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses"}


def model_id(name):
    """Ollama's canonical name: a bare name means its :latest tag."""
    name = (name or "").strip()
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


def keep_alive_for(cfg, raw):
    """The keep_alive to force on a request. Resident models get cfg["keep_alive"] (forever:
    loaded at boot, never unloaded). With a resident list configured, every other model gets
    cfg["on_demand_keep_alive"]: it loads when asked for and unloads after that long idle,
    whatever the client sent, so no client can pin a big model in memory."""
    resident = cfg.get("resident")
    if not resident:
        return cfg["keep_alive"]
    try:
        model = json.loads(raw.decode("utf-8")).get("model", "")
    except (UnicodeDecodeError, ValueError, AttributeError):
        return cfg["keep_alive"]
    if model_id(model) in resident:
        return cfg["keep_alive"]
    return cfg.get("on_demand_keep_alive", "30m")


def log(msg):
    sys.stderr.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")
    sys.stderr.flush()


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def load_keys(path):
    """`name hexdigest` per line; '#' comments. Returns [(name, digest)]."""
    keys = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[1]):
                raise ValueError("bad line in %s: %r (want: name sha256hex)" % (path, line))
            keys.append((parts[0], parts[1]))
    return keys


def check_key(keys, presented):
    """Name of the matching key, or None. Hashes first, then compares against every stored
    digest without stopping early, so timing says nothing about which (if any) matched."""
    if not presented:
        return None
    d = digest(presented)
    found = None
    for name, want in keys:
        if hmac.compare_digest(d, want):
            found = name
    return found


class Throttle:
    """Per-client failure counter: `limit` bad keys within `window` s blocks for `block` s."""

    def __init__(self, limit=10, window=60.0, block=300.0):
        self.limit, self.window, self.block = limit, window, block
        self.fails = {}
        self.blocked = {}
        self.lock = threading.Lock()

    def is_blocked(self, who, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            until = self.blocked.get(who)
            if until and until > now:
                return True
            self.blocked.pop(who, None)
            return False

    def fail(self, who, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            q = [t for t in self.fails.get(who, []) if now - t < self.window]
            q.append(now)
            self.fails[who] = q
            if len(q) >= self.limit:
                self.blocked[who] = now + self.block
                self.fails[who] = []
            if len(self.fails) > 10000:  # bound memory under a spray of addresses
                self.fails = {k: v for k, v in self.fails.items() if v and now - v[-1] < self.window}


def shape_body(raw, ctx, threads, keep_alive):
    """Force the reserved model shape onto a native Ollama request body. Non-JSON or
    non-object bodies pass unchanged (Ollama rejects them itself)."""
    if not (ctx or threads or keep_alive is not None):
        return raw
    try:
        body = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, ValueError):
        return raw
    if not isinstance(body, dict):
        return raw
    opts = body.get("options")
    if not isinstance(opts, dict):
        opts = {}
    if ctx:
        opts["num_ctx"] = ctx
    if threads:
        opts["num_thread"] = threads
    if opts:
        body["options"] = opts
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    return json.dumps(body, separators=(",", ":")).encode()


class Upstream:
    def __init__(self, url, timeout=900.0):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("upstream must be an http(s) URL: %r" % url)
        self.scheme, self.host = u.scheme, u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")  # e.g. a /k/<key> prefix in client mode
        self.timeout = timeout

    def connect(self):
        if self.scheme == "https":
            import ssl

            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=ssl.create_default_context())
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def host_header(self):
        default = 443 if self.scheme == "https" else 80
        return self.host if self.port == default else "%s:%d" % (self.host, self.port)


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "frost-llm"
    sys_version = ""
    cfg = None  # set on the subclass per server

    # -- plumbing ----------------------------------------------------------------------

    def log_message(self, fmt, *args):  # BaseHTTPRequestHandler's own logging: silenced
        pass

    def client_id(self):
        peer = self.client_address[0]
        if peer in ("127.0.0.1", "::1") and self.cfg.get("trust_forwarded"):
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return peer

    def reply(self, code, obj, extra=None):
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)
        self.status = code

    def reply_down(self):
        """The model server is not listening: paused on purpose (frost-mode quantum) or starting."""
        if "state_file" not in self.cfg:  # the laptop-side forwarder: the gateway itself is unreachable
            return self.reply(502, {"error": "frost-llm gateway unreachable"})
        st = read_state(self.cfg["state_file"])
        if st.get("MODE") == "quantum":
            self.reply(503, {
                "error": "the model on this machine is paused: its memory is lent to another job; "
                         "it comes back with `frost-mode ai`",
                "state": "paused", "since": st.get("SINCE", ""), "model": st.get("MODELS", ""),
            }, {"Retry-After": "300"})
        else:
            self.reply(503, {"error": "the model server is starting; retry shortly", "state": "starting"},
                       {"Retry-After": "10"})

    def read_body(self, limit):
        te = self.headers.get("Transfer-Encoding", "").lower()
        if "chunked" in te:
            out = bytearray()
            while True:
                line = self.rfile.readline(1024)
                size = int(line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(out)
                if len(out) + size > limit:
                    raise OverflowError
                out += self.rfile.read(size)
                self.rfile.readline(1024)
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            # Swallow a bounded oversized upload so the client reads the 413 instead of a
            # reset mid-send (only key holders get this far; beyond 4x the limit, just close).
            if n <= 4 * limit:
                left = n
                while left > 0:
                    got = self.rfile.read(min(left, 1 << 16))
                    if not got:
                        break
                    left -= len(got)
            raise OverflowError
        return self.rfile.read(n) if n else b""

    def forward(self, up, path, body, add_headers):
        conn = up.connect()
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() not in self.cfg["strip_headers"]}
            headers.update(add_headers)
            headers["Host"] = up.host_header()
            if body or self.command in ("POST", "PUT", "PATCH"):
                headers["Content-Length"] = str(len(body))
            conn.request(self.command, up.prefix + path, body=body or None, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            length = resp.getheader("Content-Length")
            chunked = length is None and self.command != "HEAD" and resp.status not in (204, 304)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if length is not None:
                self.send_header("Content-Length", length)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.status = resp.status
            if self.command == "HEAD":
                return
            # Token streams: pass every piece on as soon as it arrives.
            ctype = (resp.getheader("Content-Type") or "").lower()
            while True:
                try:
                    piece = resp.read1(65536)
                except (http.client.HTTPException, OSError) as e:
                    # The model server died mid-response (e.g. killed at its memory cap).
                    # End the stream with an error record in the stream's own format and a
                    # proper terminator, so the client sees an error, not a torn connection.
                    log("upstream failed mid-stream after %dB: %s" % (self.sent, e.__class__.__name__))
                    self.close_connection = True
                    if not chunked:
                        raise
                    err = json.dumps({"error": "model server stopped mid-response (%s); retry" % e.__class__.__name__})
                    if "event-stream" in ctype:
                        piece = ("data: %s\n\n" % err).encode()
                    elif "ndjson" in ctype:
                        piece = (err + "\n").encode()
                    else:
                        raise
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                    break
                if not piece:
                    break
                self.sent += len(piece)
                if chunked:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                else:
                    self.wfile.write(piece)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        finally:
            conn.close()  # a client that hung up mid-stream cancels the generation upstream

    # -- request handling ----------------------------------------------------------------

    def do_GET(self):
        self.handle_any()

    do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_GET

    def handle_any(self):
        self.status, self.sent, self.who_key = 0, 0, "-"
        t0 = time.monotonic()
        shown = redact(self.path)  # never log a key, even if routing fails early
        try:
            if not self.cfg["sem"].acquire(timeout=30):
                return self.reply(503, {"error": "gateway busy"})
            try:
                shown = self.route()
            finally:
                self.cfg["sem"].release()
        except OverflowError:
            self.reply(413, {"error": "request body too large"})
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except ConnectionRefusedError:
            if not self.status:
                self.reply_down()
            self.close_connection = True
        except (socket.timeout, http.client.HTTPException, OSError) as e:
            if not self.status:
                self.reply(502, {"error": "model server unavailable: %s" % e.__class__.__name__})
            self.close_connection = True
        finally:
            user = self.headers.get("Tailscale-User-Login", "-") if self.headers else "-"
            log(
                "%s %s key=%s %s %s -> %s %dB %.2fs"
                % (self.client_id(), user, self.who_key, self.command, shown, self.status or "-", self.sent, time.monotonic() - t0)
            )


class ServeHandler(Proxy):
    def route(self):
        cfg = self.cfg
        raw_path = self.path
        path_key = None
        m = KEY_PATH.match(urllib.parse.urlsplit(raw_path).path)
        if m:
            path_key = m.group(1)
            rest = raw_path[len("/k/") + len(path_key):] or "/"
            raw_path = rest
        shown = ("/k/<key>" if path_key else "") + raw_path
        path = urllib.parse.urlsplit(raw_path).path or "/"

        if path == "/healthz" and self.command in ("GET", "HEAD"):
            self.reply(200, {"ok": True})
            return shown
        who = self.client_id()
        if cfg["throttle"].is_blocked(who):
            self.reply(429, {"error": "too many bad API keys from this client; try again later"}, {"Retry-After": "300"})
            return shown
        auth = self.headers.get("Authorization", "")
        presented = path_key or (auth[7:].strip() if auth[:7].lower() == "bearer " else "") or self.headers.get("X-API-Key", "").strip()
        name = check_key(cfg["keys"], presented)
        if not name:
            cfg["throttle"].fail(who)
            self.reply(401, {"error": "missing or invalid API key"}, {"WWW-Authenticate": 'Bearer realm="frost-llm"'})
            self.close_connection = True
            return shown
        self.who_key = name
        if (self.command, path) not in ALLOW_EXACT and not any(self.command == m_ and path.startswith(p) for m_, p in ALLOW_PREFIX):
            self.reply(403, {"error": "%s %s is not available through the frost-llm gateway (models are managed on the Mac mini with `frost-llm`)" % (self.command, path)})
            return shown
        body = self.read_body(cfg["max_body"])
        if self.command == "POST" and path in SHAPED:
            body = shape_body(body, cfg["ctx"], cfg["threads"], keep_alive_for(cfg, body))
        elif self.command == "POST" and path in OPENAI_SHAPED:
            body = shape_body(body, 0, 0, keep_alive_for(cfg, body))
        self.forward(cfg["upstream"], raw_path, body, {})
        return shown


LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


class ClientHandler(Proxy):
    def route(self):
        cfg = self.cfg
        # Only local programs, not web pages: a browser tab could otherwise reach this port
        # (DNS rebinding / cross-site POST) and spend your key.
        hostport = self.headers.get("Host") or ""
        if hostport.startswith("["):  # [v6]:port
            host = hostport.split("]", 1)[0] + "]"
        else:
            host = hostport.rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        if host not in LOCAL_HOSTS or (origin and urllib.parse.urlsplit(origin).hostname not in ("127.0.0.1", "localhost", "::1")):
            self.reply(403, {"error": "frost-llm client forwarder accepts local programs only"})
            return self.path
        body = self.read_body(cfg["max_body"])
        self.forward(cfg["upstream"], self.path, body, {"Authorization": "Bearer " + cfg["key"]})
        return self.path


def parse_listen(s):
    host, _, port = s.rpartition(":")
    return (host.strip("[]") or "127.0.0.1", int(port))


def make_server(handler_cls, listen, cfg):
    cfg.setdefault("sem", threading.BoundedSemaphore(cfg.get("max_conns", 32)))
    handler = type(handler_cls.__name__, (handler_cls,), {"cfg": cfg})
    host, port = listen
    srv_cls = ThreadingHTTPServer
    if ":" in host:
        srv_cls = type("V6Server", (ThreadingHTTPServer,), {"address_family": socket.AF_INET6})
    srv = srv_cls((host, port), handler)
    srv.daemon_threads = True
    return srv


def keep_alive_arg(s):
    if s.lower() in ("", "none", "client"):
        return None
    try:
        return int(s)
    except ValueError:
        return s  # e.g. "30m"


def sd_notify(msg):
    """Tell systemd (Type=notify) we're listening, so `systemctl restart` returns only then."""
    path = os.environ.get("NOTIFY_SOCKET", "")
    if not path:
        return
    if path.startswith("@"):  # abstract socket
        path = "\0" + path[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(path)
            s.sendall(msg.encode())
    except OSError as e:
        log("sd_notify failed: %s" % e)


def read_state(path):
    """frost-mode's state file (KEY=value lines); {} if absent or unreadable."""
    out = {}
    try:
        with open(path or "", encoding="utf-8") as f:
            for line in f:
                k, sep, v = line.strip().partition("=")
                if sep and k and not k.startswith("#"):
                    out[k] = v
    except OSError:
        pass
    return out


def cmd_serve(a):
    keys_path = a.keys or os.path.join(os.environ.get("CREDENTIALS_DIRECTORY", ""), "api-keys")
    keys = load_keys(keys_path)
    if not keys:
        log("warning: no API keys in %s; every request will be refused" % keys_path)
    host, port = parse_listen(a.listen)
    if host not in ("127.0.0.1", "::1", "localhost") and not a.allow_non_local:
        sys.exit("refusing to listen on %s: publish it with `tailscale serve` instead (or pass --allow-non-local)" % host)
    cfg = {
        "upstream": Upstream(a.upstream),
        "keys": keys,
        "throttle": Throttle(),
        "ctx": a.ctx,
        "threads": a.threads,
        "keep_alive": keep_alive_arg(a.keep_alive),
        "resident": {model_id(m) for m in re.split(r"[,\s]+", a.resident or "") if m},
        "on_demand_keep_alive": keep_alive_arg(a.on_demand_keep_alive),
        "max_body": a.max_body_mb << 20,
        "max_conns": a.max_conns,
        "trust_forwarded": host in ("127.0.0.1", "::1", "localhost"),
        "strip_headers": {"authorization", "x-api-key"},
        "state_file": a.state_file,
    }
    srv = make_server(ServeHandler, (host, port), cfg)
    log("serving %s -> %s with %d key(s); ctx=%s threads=%s keep_alive=%s resident=%s on-demand keep_alive=%s"
        % (a.listen, a.upstream, len(keys), a.ctx, a.threads, cfg["keep_alive"], ",".join(sorted(cfg["resident"])) or "all",
           cfg["on_demand_keep_alive"]))
    sd_notify("READY=1\nSTATUS=serving %s with %d key(s)" % (a.listen, len(keys)))
    srv.serve_forever()


def cmd_client(a):
    key = (open(os.path.expanduser(a.key_file)).read() if a.key_file else os.environ.get("FROST_LLM_KEY", "")).strip()
    if not key:
        sys.exit("no key: pass --key-file or set FROST_LLM_KEY")
    host, port = parse_listen(a.listen)
    if host not in ("127.0.0.1", "::1", "localhost"):
        sys.exit("the client forwarder only listens on localhost")
    cfg = {"upstream": Upstream(a.remote), "key": key, "max_body": a.max_body_mb << 20, "max_conns": 32, "strip_headers": {"authorization", "x-api-key"}}
    srv = make_server(ClientHandler, (host, port), cfg)
    log("forwarding http://%s:%d -> %s" % (host, port, a.remote))
    srv.serve_forever()


def cmd_warm(a):
    """Load the model into its reserved memory now (and keep it there), with exactly the
    shape the gateway forces, so the first real request does not pay the load or a reload."""
    up = Upstream(a.upstream, timeout=600)
    deadline = time.monotonic() + a.wait
    for model in [m for m in re.split(r"[,\s]+", a.model) if m]:
        body = shape_body(json.dumps({"model": model}).encode(), a.ctx, a.threads, keep_alive_arg(a.keep_alive))
        while True:
            try:
                conn = up.connect()
                conn.request("POST", "/api/generate", body=body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                out = r.read()
                conn.close()
                if r.status == 200:
                    log("model %s loaded" % model)
                    break
                sys.exit("warm-up failed for %s: HTTP %d %s" % (model, r.status, out[:300].decode(errors="replace")))
            except (ConnectionRefusedError, OSError) as e:
                if time.monotonic() > deadline:
                    sys.exit("warm-up failed: model server not reachable (%s)" % e)
                time.sleep(1)


def cmd_newkey(a):
    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,64}", a.name):
        sys.exit("key name: letters, digits and _ . @ - only")
    key = "fk_" + secrets.token_urlsafe(32)
    sys.stderr.write(key + "\n")
    print("%s %s" % (a.name, digest(key)))


def cmd_hash(a):
    print(digest(sys.stdin.readline().strip()))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="gateway.py",
        description="frost-llm API-key gateway for the sandboxed Ollama, and its laptop-side forwarder. "
        "Python standard library only. See deploy/linux/llm/README.md.",
    )
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    s = sub.add_parser("serve", help="the gateway (on the Mac mini; run by frost-llm-gateway.service)",
                       description="Check API keys, allow only inference and read-only endpoints, force the "
                       "reserved request shape, and stream responses through.")
    s.add_argument("--listen", default="127.0.0.1:11435", help="address:port to listen on (default %(default)s)")
    s.add_argument("--upstream", default="http://127.0.0.1:11434", help="Ollama's URL (default %(default)s)")
    s.add_argument("--keys", help="keys file of 'name sha256hex' lines (default: $CREDENTIALS_DIRECTORY/api-keys)")
    s.add_argument("--ctx", type=int, default=0, help="force options.num_ctx on native requests (0 = leave as sent)")
    s.add_argument("--threads", type=int, default=0, help="force options.num_thread on native requests (0 = leave as sent)")
    s.add_argument("--keep-alive", default="-1", help="force keep_alive (-1 = stay loaded; 'client' = leave as sent)")
    s.add_argument("--resident", default="", help="comma-separated models that get --keep-alive; others get "
                   "--on-demand-keep-alive (default: every model gets --keep-alive)")
    s.add_argument("--on-demand-keep-alive", default="30m", help="keep_alive forced on non-resident models (default %(default)s)")
    s.add_argument("--max-body-mb", type=int, default=64, help="largest request body in MiB (default %(default)s)")
    s.add_argument("--max-conns", type=int, default=32, help="concurrent requests before 503 (default %(default)s)")
    s.add_argument("--allow-non-local", action="store_true", help="allow a non-localhost --listen (use tailscale serve instead)")
    s.add_argument("--state-file", default="/var/lib/frost-mode/state", help="frost-mode state, to explain a paused model (default %(default)s)")
    s.set_defaults(fn=cmd_serve)
    c = sub.add_parser("client", help="localhost forwarder that adds the key (on another computer)",
                       description="Listen on localhost and forward to the gateway with the key added, for programs "
                       "that can't send an API key. Refuses requests from web pages.")
    c.add_argument("--remote", required=True, help="the gateway, e.g. http://frost-mini:11434")
    c.add_argument("--key-file", help="file holding the key (default: $FROST_LLM_KEY)")
    c.add_argument("--listen", default="127.0.0.1:11434", help="localhost address:port (default %(default)s)")
    c.add_argument("--max-body-mb", type=int, default=64, help="largest request body in MiB (default %(default)s)")
    c.set_defaults(fn=cmd_client)
    w = sub.add_parser("warm", help="load a model and keep it loaded (run by frost-llm-warm.service)")
    w.add_argument("--upstream", default="http://127.0.0.1:11434", help="Ollama's URL (default %(default)s)")
    w.add_argument("--model", required=True, help="model(s) to load, comma-separated, e.g. qwen3.5:2b,qwen2.5-coder:7b")
    w.add_argument("--ctx", type=int, default=0, help="num_ctx to load it with (0 = Ollama's default)")
    w.add_argument("--threads", type=int, default=0, help="num_thread to load it with (0 = Ollama's default)")
    w.add_argument("--keep-alive", default="-1", help="keep_alive (default %(default)s = forever)")
    w.add_argument("--wait", type=float, default=120, help="seconds to wait for Ollama to come up (default %(default)s)")
    w.set_defaults(fn=cmd_warm)
    n = sub.add_parser("newkey", help="make a key: prints 'NAME sha256' for the keys file, the key itself on stderr")
    n.add_argument("name", help="the device's name, e.g. laptop")
    n.set_defaults(fn=cmd_newkey)
    h = sub.add_parser("hash", help="print the sha256 of a key read from stdin")
    h.set_defaults(fn=cmd_hash)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
