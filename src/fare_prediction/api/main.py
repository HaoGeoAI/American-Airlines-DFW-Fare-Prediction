import logging
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from fare_prediction.config import settings
from fare_prediction.features import request_to_frame
from fare_prediction.model import FareModel
from fare_prediction.schemas import FarePrediction, FareRequest, HealthResponse

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)
model_service = FareModel(settings.model_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        model_service.load()
        logger.info("Loaded model artifact from %s", settings.model_path)
    except FileNotFoundError:
        logger.warning("Model artifact is unavailable at startup")
    yield


app = FastAPI(
    title="AA/DFW Fare Prediction API",
    version="0.2.0",
    description="Predicts quoted AA nonstop coach fares for routes involving DFW.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
    logger.info("%s %s %s", request.method, request.url.path, response.status_code)
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        model_name=model_service.model_name,
    )


@app.get("/ready", response_model=HealthResponse)
def ready() -> HealthResponse:
    try:
        model_service.load()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(status="ready", model_loaded=True, model_name=model_service.model_name)


@app.post("/predict", response_model=FarePrediction)
def predict(request: FareRequest) -> FarePrediction:
    try:
        frame = request_to_frame(request)
        prediction = float(model_service.predict(frame)[0])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return FarePrediction(
        predicted_total_fare=round(prediction, 2),
        model_name=model_service.model_name or "unknown",
        route=frame.loc[0, "ROUTE"],
        days_until_departure=int(frame.loc[0, "DAYS_UNTIL_DEPARTURE"]),
    )


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception):
    logger.exception("Unhandled API error")
    return JSONResponse(status_code=500, content={"detail": "Internal prediction error"})


def run() -> None:
    uvicorn.run("fare_prediction.api.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    run()
