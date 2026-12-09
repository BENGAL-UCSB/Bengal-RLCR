#!/usr/bin/env python3
"""Streaming reverse proxy over identical vLLM replicas (weighted least-connections).

One served model, several backends (the judge replicas, one per GPU). Every request is
forwarded unchanged (method, path, headers, body). Requests whose first message
is the same go to the same backend (rendezvous hashing on its first 4000
characters, leaving out its last 300), so the calls that share a context reuse that backend's prefix
cache: the turns of one search loop, the per-chain judge calls of one
statement. A backend more than --max-skew requests busier than the idlest one
is passed over for the idlest. The response is streamed back chunk by chunk, so
SSE token streams work. A backend that fails its /v1/models probe is skipped
until it passes again. Nothing is cached, rewritten or retried: an error is
returned to the client as-is so the pipeline's own retry logic sees it.

Every proxied request is logged (backend, status, elapsed) to --log-jsonl so
provenance per call can be reconstructed. /lb/status reports counters.
"""
import argparse, asyncio, hashlib, json, os, time
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
_RELOAD_STATE = {}   # mtime of the backends file last applied (kept outside the frozen aiohttp app state)


class Backend:
    def __init__(self, url, weight):
        self.url, self.weight = url.rstrip("/"), float(weight)
        self.active, self.total, self.errors, self.healthy = 0, 0, 0, True
        self.last_check = 0.0

    def load(self):
        return self.active / self.weight if self.weight > 0 else float("inf")


def reload_backends(app):
    """Re-read --backends-file (one 'URL=weight' per line, '#' comments) when its
    mtime changes: new URLs are added, weights of known URLs updated, URLs no
    longer listed are drained (weight 0 -> never picked while others exist) but
    kept so their counters and in-flight requests survive. Lets a replica be
    added or removed without restarting the proxy mid-stage."""
    path = app.get("backends_file")
    if not path or not os.path.exists(path):
        return
    mtime = os.path.getmtime(path)
    if mtime == _RELOAD_STATE.get("mtime"):
        return
    _RELOAD_STATE["mtime"] = mtime
    wanted = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            url, _, w = line.rpartition("=")
            wanted[(url or w).rstrip("/")] = float(w) if url else 1.0
    known = {b.url: b for b in app["backends"]}
    for url, w in wanted.items():
        if url in known:
            if known[url].weight != w:
                print(f"[lb] {url} weight {known[url].weight} -> {w}", flush=True)
                known[url].weight = w
        else:
            app["backends"].append(Backend(url, w))
            print(f"[lb] added backend {url} (w={w})", flush=True)
    for url, b in known.items():
        if url not in wanted and b.weight > 0:
            print(f"[lb] draining backend {url} (not in backends file)", flush=True)
            b.weight = 0.0


async def health_loop(app):
    session = app["session"]
    while True:
        try:
            reload_backends(app)
        except Exception as e:
            print(f"[lb] backends file reload failed: {e}", flush=True)
        for b in app["backends"]:
            try:
                async with session.get(b.url + "/v1/models", timeout=ClientTimeout(total=10)) as r:
                    ok = r.status == 200 and (await r.json()).get("data")
            except Exception:
                ok = False
            if bool(ok) != b.healthy:
                print(f"[lb] {b.url} healthy={bool(ok)}", flush=True)
            b.healthy = bool(ok)
            b.last_check = time.time()
        await asyncio.sleep(15)


def affinity_key(body):
    """The start of the request's first message, or None."""
    try:
        msgs = json.loads(body).get("messages") or []
        c = msgs[0].get("content") if msgs else None
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        # the last 300 characters are left out: that is where calls sharing a
        # context differ (the judge names the chain to score at the end)
        return c[:min(4000, max(1, len(c) - 300))] if isinstance(c, str) and c else None
    except Exception:
        return None


def pick(app, key=None):
    live = [b for b in app["backends"] if b.healthy and b.weight > 0] or [b for b in app["backends"] if b.weight > 0] or app["backends"]
    idlest = min(live, key=Backend.load)
    if key is None:
        return idlest
    h = lambda b: int.from_bytes(hashlib.blake2b((b.url + key).encode(), digest_size=8).digest(), "big") * b.weight
    b = max(live, key=h)
    return b if b.active - idlest.active <= app["max_skew"] else idlest


async def proxy(request):
    app = request.app
    if request.path == "/lb/status":
        return web.json_response({"backends": [{"url": b.url, "weight": b.weight, "active": b.active,
                                                "total": b.total, "errors": b.errors, "healthy": b.healthy}
                                               for b in app["backends"]]})
    body = await request.read()
    b = pick(app, affinity_key(body) if app["affinity"] else None)
    b.active += 1; b.total += 1
    t0 = time.time()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    status, streamed = None, 0
    try:
        async with app["session"].request(request.method, b.url + request.path_qs, data=body,
                                          headers=headers) as upstream:
            status = upstream.status
            resp = web.StreamResponse(status=upstream.status)
            for k, v in upstream.headers.items():
                if k.lower() not in HOP:
                    resp.headers[k] = v
            await resp.prepare(request)
            async for chunk in upstream.content.iter_any():
                await resp.write(chunk)
                streamed += len(chunk)
            await resp.write_eof()
            return resp
    except Exception as e:
        b.errors += 1
        status = status or 502
        if streamed:
            raise  # client already received part of a stream; let it see the break
        return web.json_response({"error": {"message": f"lb upstream failure: {type(e).__name__}: {e}",
                                            "backend": b.url}}, status=502)
    finally:
        b.active -= 1
        if app["log"] is not None:
            app["log"].write(json.dumps({"ts": round(t0, 3), "backend": b.url, "path": request.path,
                                         "status": status, "elapsed_s": round(time.time() - t0, 3),
                                         "bytes": streamed}) + "\n")
            app["log"].flush()


async def on_startup(app):
    app["session"] = ClientSession(timeout=ClientTimeout(total=None, sock_read=1800),
                                   connector=TCPConnector(limit=0))
    app["health_task"] = asyncio.create_task(health_loop(app))


async def on_cleanup(app):
    app["health_task"].cancel()
    await app["session"].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--backend", action="append", required=True, help="URL=weight, e.g. http://127.0.0.1:18080=3")
    ap.add_argument("--log-jsonl")
    ap.add_argument("--backends-file", help="optional file of URL=weight lines re-read on change (see reload_backends)")
    ap.add_argument("--no-affinity", dest="affinity", action="store_false", help="least-loaded routing only")
    ap.add_argument("--max-skew", type=int, default=32, help="active requests a backend may exceed the idlest by")
    args = ap.parse_args()
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["backends"] = [Backend(*b.rsplit("=", 1)) if "=" in b else Backend(b, 1) for b in args.backend]
    app["backends_file"] = args.backends_file
    app["affinity"], app["max_skew"] = args.affinity, args.max_skew
    reload_backends(app)
    app["log"] = open(args.log_jsonl, "a") if args.log_jsonl else None
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", proxy)
    print(f"[lb] port {args.port} backends " + ", ".join(f"{b.url}(w={b.weight})" for b in app["backends"]), flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
