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

    @app.middleware("http")
    async def always_revalidate(request, call_next):
        # Without this, browsers may keep showing an old page or script after an update.
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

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
        await asyncio.to_thread(engine.stop_listening)   # retuning means "back to sweeping"
        return {"ok": True, "params": params.to_dict()}

    @app.post("/api/record")
    async def record(body: dict):
        if body.get("on"):
            path = engine.start_recording()
            return {"ok": True, "file": path.name}
        engine.recorder.stop()
        return {"ok": True}

    @app.post("/api/listen")
    async def listen(body: dict):
        if not body.get("on"):
            await asyncio.to_thread(engine.stop_listening)
            return {"ok": True}
        try:
            mhz = None if body.get("mhz") is None else float(body["mhz"])
            await asyncio.to_thread(engine.start_listening, str(body.get("mode", "noaa")), mhz)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))
        listener = engine.listener
        if listener is None:
            raise HTTPException(409, engine.listen_error or "Listening stopped right away.")
        return {"ok": True, "audio_rate": listener.rx.AUDIO_RATE, "channels": listener.rx.CHANNELS}

    @app.get("/api/songs.csv")
    async def songs():
        if not engine.song_log.path.exists():
            raise HTTPException(404, "No songs logged yet.")
        return FileResponse(engine.song_log.path, media_type="text/csv", filename="fm_songs.csv")

    @app.websocket("/ws/audio")
    async def ws_audio(sock: WebSocket):
        """16-bit PCM (rate and channels as /api/listen returned them), 0.1 s per message."""
        await sock.accept()
        listener = engine.listener
        if listener is None:
            await sock.close()
            return
        q: asyncio.Queue = asyncio.Queue(maxsize=20)
        listener.clients.add(q)
        try:
            while engine.listener is listener:
                try:
                    await sock.send_bytes(await asyncio.wait_for(q.get(), timeout=1.0))
                except asyncio.TimeoutError:
                    continue
            await sock.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            listener.clients.discard(q)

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
