"""FastAPI app: static UI, WebSocket stream, and a small control API."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .engine import Engine
from .hackrf import SweepParams

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(engine: Engine, on_ready=None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start(asyncio.get_running_loop())
        if on_ready:
            on_ready()
        try:
            yield
        finally:
            # Always release the radio, even on Ctrl+C.
            await asyncio.to_thread(engine.stop)

    app = FastAPI(title="Spectrum Awareness Dashboard", lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/swarm")
    async def swarm_notebook():
        page = WEB_DIR.parent / "swarm" / "data" / "notebook.html"
        if not page.exists():
            return HTMLResponse("<body style='background:#07090b;color:#c8d2d8;font-family:monospace;padding:24px'>"
                                "No swarm notebook found. <a style='color:#3fd0c9' href='/'>Back</a></body>")
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/api/guide")
    async def guide():
        g = engine.classifier.guide
        return {"categories": g.categories, "bands": g.overlay()}

    @app.get("/api/signals")
    async def signals():
        return engine.signals or {"type": "signals", "items": [], "summary": [], "alerts": [], "note": None}

    @app.get("/api/status")
    async def status():
        return engine.status()

    @app.post("/api/config")
    async def configure(body: dict):
        if not engine.source.can_retune:
            raise HTTPException(409, f"The {engine.source.name} source can't be retuned")
        current = engine.source.params.to_dict() if engine.source.params else {}
        try:
            params = SweepParams.from_dict({**current, **body})
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        await asyncio.to_thread(engine.source.reconfigure, params)
        return {"ok": True, "params": params.to_dict()}

    @app.post("/api/record")
    async def record(body: dict):
        if body.get("on"):
            p = engine.source.params
            label = f"{p.f_min_mhz}-{p.f_max_mhz}MHz" if p else engine.source.name
            path = engine.recorder.start(label)
            return {"ok": True, "file": path.name}
        engine.recorder.stop()
        return {"ok": True}

    @app.get("/api/spectrum")
    async def spectrum(lo_mhz: float, hi_mhz: float, points: int = 48):
        return engine.classifier.spectrum_summary(lo_mhz * 1e6, hi_mhz * 1e6, max(8, min(points, 200)))

    @app.post("/api/background")
    async def background(body: dict):
        action = body.get("action")
        if action == "learn":
            engine.classifier.start_calibration()
        elif action == "clear":
            engine.classifier.clear_background()
        else:
            raise HTTPException(400, "action must be 'learn' or 'clear'")
        return {"ok": True, "background": engine.classifier.background_status()}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        ev = engine.subscribe()
        sent_meta = sent_frame = -1
        loop = asyncio.get_running_loop()
        last_status = 0.0
        try:
            while True:
                if loop.time() - last_status >= 1.0:
                    last_status = loop.time()
                    await sock.send_text(json.dumps(engine.status()))
                    if engine.signals is not None:
                        await sock.send_text(json.dumps(engine.signals))
                try:
                    await asyncio.wait_for(ev.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                ev.clear()
                if engine.meta_version != sent_meta and engine.meta:
                    sent_meta = engine.meta_version
                    await sock.send_text(json.dumps(engine.meta))
                if engine.frame_version != sent_frame and engine.frame:
                    sent_frame = engine.frame_version
                    await sock.send_bytes(engine.frame)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.unsubscribe(ev)

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
