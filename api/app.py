import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    Info,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, FiniteFloat

REQUESTS = Counter("emg_predict_requests", "Prediction requests", ["status"])
REQUEST_TIME = Histogram("emg_predict_duration_seconds", "Prediction request duration")
INFERENCE_TIME = Histogram("emg_onnx_duration_seconds", "ONNX Runtime duration",
                           buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1))
LABELS = Counter("emg_predictions", "Predicted gestures", ["class_id"])
CONFIDENCE = Histogram("emg_prediction_confidence", "Softmax probability of the returned class",
                       buckets=(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0))
MODEL = Info("emg_model", "Loaded model version and checksum")


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    samples: list[list[FiniteFloat]]


class Prediction(BaseModel):
    model_version: str
    class_id: int
    probability: float
    probabilities: list[float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "/models/model.onnx"))
    data = path.read_bytes()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    info = json.loads(session.get_modelmeta().custom_metadata_map["emg"])
    decision = info.get("decision", "argmax")
    threshold = info.get("rest_margin")
    inp, = session.get_inputs()
    out, = session.get_outputs()
    window, channels, labels = info["window"], info["channels"], info["class_ids"]
    if (info["schema"] != 1 or not info["version"] or window < 1 or channels < 1
            or not labels or len(set(labels)) != len(labels)
            or decision not in ("argmax", "rest_limit")
            or decision == "rest_limit" and (labels[0] != 0 or len(labels) < 2
                                               or not isinstance(threshold, (float, int))
                                               or not np.isfinite(threshold))
            or (inp.name, inp.type, inp.shape) != ("samples", "tensor(float)", [1, window, channels])
            or (out.name, out.type, out.shape) != ("logits", "tensor(float)", [1, len(labels)])):
        raise ValueError("Incompatible EMG model metadata or ONNX signature")
    probe = np.zeros((1, window, channels), dtype=np.float32)
    if not np.isfinite(session.run(["logits"], {"samples": probe})[0]).all():
        raise ValueError("Model warm-up produced non-finite logits")
    app.state.session = session
    app.state.info = {**info, "sha256": hashlib.sha256(data).hexdigest()}
    MODEL.info({"version": info["version"], "sha256": app.state.info["sha256"],
                "decision": decision})
    logging.getLogger("uvicorn.error").info("Loaded EMG model %s (%s)", info["version"], app.state.info["sha256"])
    yield


app = FastAPI(title="EMG inference", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def monitor_predictions(request: Request, call_next):
    if request.url.path != "/v1/predict":
        return await call_next(request)
    status = "500"
    started = perf_counter()
    try:
        result = await call_next(request)
        status = str(result.status_code)
        return result
    finally:
        REQUESTS.labels(status=status).inc()
        REQUEST_TIME.observe(perf_counter() - started)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    # Raw inputs can contain NaN/Inf, which cannot be serialized in a JSON response.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": item["loc"], "msg": item["msg"]} for item in error.errors()[:3]
    ]})


@app.get("/health")
def health():
    return {"status": "ready", "model_version": app.state.info["version"]}


@app.get("/v1/model")
def model_info():
    return app.state.info


@app.get("/metrics", include_in_schema=False)
def monitoring():
    return Response(content=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/v1/predict", response_model=Prediction)
def predict(body: Window, response: Response):
    info = app.state.info
    if len(body.samples) != info["window"] or any(len(row) != info["channels"] for row in body.samples):
        raise HTTPException(422, f"Expected samples[{info['window']}][{info['channels']}]")
    with np.errstate(over="ignore"):
        samples = np.asarray(body.samples, dtype=np.float32)[None]
    if not np.isfinite(samples).all():
        raise HTTPException(422, "Samples must be finite in float32")
    started = perf_counter()
    try:
        result = app.state.session.run(["logits"], {"samples": samples})[0]
    finally:
        latency = perf_counter() - started
        INFERENCE_TIME.observe(latency)
    response.headers["Server-Timing"] = f"onnx;dur={latency * 1000:.3f}"
    logits = result[0].astype(np.float64)
    if not np.isfinite(logits).all():
        raise HTTPException(500, "Model produced non-finite logits")
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    index = int(probs.argmax())
    if info.get("decision") == "rest_limit":
        gesture = int(logits[1:].argmax()) + 1
        margin = float(result[0, gesture] - result[0, 0])
        index = gesture if margin > info["rest_margin"] else 0
    label = info["class_ids"][index]
    LABELS.labels(class_id=str(label)).inc()
    CONFIDENCE.observe(float(probs[index]))
    return Prediction(model_version=info["version"], class_id=label,
                      probability=float(probs[index]), probabilities=probs.tolist())
