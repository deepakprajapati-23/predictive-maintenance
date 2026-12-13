"""HTTP API + dashboard host.

    uvicorn pdm.api:app --port 8000

Endpoints
  GET  /                       live dashboard
  GET  /api/stream             Server-Sent Events: a fleet snapshot every second
  GET  /api/state              the same snapshot as plain JSON
  GET  /api/history/{id}       recent sensor values + probabilities for one machine
  POST /api/predict            model serving: score a window of raw readings
  POST /api/machines/{id}/inject-fault   demo: push a machine into degradation
  POST /api/alerts/test        send a test notification through every channel
  GET  /api/model              model card (metrics, top features)
  GET  /health                 liveness / readiness
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import SENSOR_META, SENSORS, Settings
from .runtime import Runtime

STATIC_DIR = Path(__file__).parent / "static"


class PredictRequest(BaseModel):
    readings: list[dict[str, float | None]] = Field(..., min_length=1, max_length=500,
                                                    description="Chronological sensor readings, oldest first")


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        rt = runtime or Runtime(settings)
        rt.start()
        app.state.rt = rt
        yield
        rt.stop()

    app = FastAPI(title="Predictive Maintenance", version="1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def rt_of(request: Request) -> Runtime:
        return request.app.state.rt

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health(request: Request):
        rt = rt_of(request)
        stats = rt.processor.stats
        return {"status": "ok", "model_version": rt.bundle["version"], "processed": stats["processed"],
                "bus": rt.settings.bus_backend, "channels": [c.name for c in rt.alerts.channels]}

    @app.get("/api/state")
    def state(request: Request):
        return rt_of(request).processor.snapshot()

    @app.get("/api/stream")
    async def stream(request: Request):
        rt = rt_of(request)

        async def events():
            while not await request.is_disconnected():
                yield f"data: {json.dumps(rt.processor.snapshot())}\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/history/{machine_id}")
    def history(machine_id: str, request: Request, n: int = 300):
        data = rt_of(request).processor.history(machine_id, max(1, min(n, 2000)))
        if data is None:
            raise HTTPException(404, f"unknown machine {machine_id!r}")
        return data

    @app.post("/api/predict")
    def predict(body: PredictRequest, request: Request):
        return rt_of(request).processor.score_window(body.readings)

    @app.post("/api/machines/{machine_id}/inject-fault", status_code=202)
    def inject_fault(machine_id: str, request: Request):
        rt = rt_of(request)
        if machine_id not in rt.machine_ids:
            raise HTTPException(404, f"unknown machine {machine_id!r}")
        rt.inject_fault(machine_id)
        return {"accepted": True, "machine_id": machine_id}

    @app.post("/api/alerts/test", status_code=202)
    def test_alert(request: Request):
        return rt_of(request).alerts.send_test()

    @app.get("/api/model")
    def model_card(request: Request):
        b = rt_of(request).bundle
        return {"version": b["version"], "trained_at": b["trained_at"], "metrics": b["metrics"],
                "sensors": [{"name": s, **SENSOR_META[s]} for s in SENSORS]}

    # Demo receiver so the compose stack can show webhook delivery end to end.
    @app.post("/api/webhook-sink", include_in_schema=False)
    def webhook_sink(request: Request, payload: dict = Body(...)):
        sink = rt_of(request).webhook_sink
        sink.append(payload)
        del sink[:-50]
        return {"received": True}

    @app.get("/api/webhook-sink", include_in_schema=False)
    def webhook_sink_list(request: Request):
        return rt_of(request).webhook_sink[::-1]

    return app


app = create_app()
