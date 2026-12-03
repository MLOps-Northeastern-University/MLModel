"""The engine's HTTP API.

    GET  /healthz     the process answers (liveness)
    GET  /readyz      a model is loaded: 503 until then, so Cloud Run sends no traffic before
    GET  /v1/model    the version served, what it needs and predicts, the one before, the last check
    POST /v1/score    score a patient's hours: {"patient": {"id", "affected_side"}, "hours": [...]};
                      each hour comes back with its scores, whether it's final, and (for a model
                      that scores windows) every worn 10-s window's P(OFF) and P(dyskinetic) if
                      awake, P(asleep), P(any tremor) and the expected tremor (0 to 2)

Who may call it is Cloud Run's to enforce, before a request reaches this code: the service allows
only the Backend's accounts (run.invoker, infra/engine.tf), and can be limited to traffic from
inside the project too (engine_ingress). Nothing here checks a caller.

Errors: 422 for a request it can't score as asked (and says why), 503 while no model is loaded,
500 for anything else, logged with its traceback and answered without details.

    python -m serving          # uvicorn on $PORT (8080), as the image runs it
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from model_pipeline.utils.logging_setup import get_logger
from serving.chunks import ChunkStore
from serving.loader import ModelHolder, NotReady
from serving.scoring import MAX_HOURS, InputsMissing, Patient, Scorer, ScoringError
from serving.settings import Settings

logger = get_logger(__name__)


class PatientIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The Backend's patient id: also a folder name in the stores, so nothing but letters, digits, - and _.
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    affected_side: Optional[Literal["left", "right"]] = None


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient: PatientIn
    hours: List[AwareDatetime] = Field(min_length=1, max_length=MAX_HOURS)


def create_app(settings: Optional[Settings] = None, holder: Optional[ModelHolder] = None,
               scorer: Optional[Scorer] = None) -> FastAPI:
    """The app, from the environment's settings unless given (tests give their own)."""
    if scorer is None or holder is None:
        settings = settings or Settings.from_env(serving=True)
        holder = holder or ModelHolder(settings)
        scorer = scorer or Scorer(holder, ChunkStore(settings.chunks), settings.store, settings.grace_minutes)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(holder.start)        # loads the active version, then watches active.json
        yield
        holder.stop()

    app = FastAPI(title="MedNova inference engine", version="1", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.holder, app.state.scorer = holder, scorer

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        started, request_id = time.perf_counter(), uuid.uuid4().hex[:12]
        response = await call_next(request)
        if request.url.path not in ("/healthz", "/readyz"):
            logger.info("%s %s %d", request.method, request.url.path, response.status_code,
                        extra={"event": "request", "request_id": request_id, "path": request.url.path,
                               "status": response.status_code,
                               "duration_ms": round((time.perf_counter() - started) * 1000, 1)})
        return response

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        status = holder.status()
        return JSONResponse(status, status_code=200 if status["ready"] else 503)

    @app.get("/v1/model")
    def model():
        status = holder.status()
        return JSONResponse(status, status_code=200 if status["ready"] else 503)

    # A plain def: FastAPI runs it in its thread pool, so scoring (CPU-bound) never blocks the event loop.
    @app.post("/v1/score")
    def score(request: ScoreRequest):
        try:
            result = scorer.score(Patient(request.patient.id, request.patient.affected_side), request.hours)
        except NotReady as exc:
            return JSONResponse({"detail": f"no model loaded: {exc}"}, status_code=503)
        except (InputsMissing, ScoringError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except Exception:
            logger.exception("scoring %s failed", request.patient.id,
                             extra={"event": "scoring_failed", "patient": request.patient.id})
            return JSONResponse({"detail": "scoring failed"}, status_code=500)
        return result.to_dict()

    return app
