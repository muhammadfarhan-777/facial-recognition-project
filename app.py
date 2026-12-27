"""Parts D/F: FastAPI backend that also serves the frontend. Run: uvicorn app:app"""
import json
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from core import ROOT, Detector, align, embed, load_model

GALLERY = ROOT / "gallery" / "gallery.json"
state, lock = {}, threading.Lock()


@asynccontextmanager
async def lifespan(app):
    state.update(detector=Detector(), model=None, error=None, people={})
    try:  # the model is loaded exactly once
        state["model"], bundle, state["model_id"] = load_model()
        state["threshold"] = bundle["threshold"]
        if GALLERY.is_file():
            saved = json.loads(GALLERY.read_text())
            # Embeddings from a different model cannot be compared, so drop them.
            if saved.get("model_id") == state["model_id"]:
                state["people"] = saved["people"]
    except Exception as e:
        state["error"] = str(e)
    yield


app = FastAPI(lifespan=lifespan)


def ready():
    if state["model"] is None:
        raise HTTPException(503, f"Model not loaded. {state['error']}")


def decode(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise HTTPException(400, "That file is not a readable image.")
    return image


def recognise(image):
    """Detect every face and match it to the nearest class centroid."""
    faces = state["detector"].detect(image)
    if not len(faces):
        return []
    with lock:
        vectors = embed(state["model"], [align(image, f) for f in faces])
        people = dict(state["people"])
    results = []
    for face, vector in zip(faces, vectors):
        name, distance = "Unknown", None
        if people:
            scores = {n: float(np.linalg.norm(np.array(v["centroid"]) - vector)) for n, v in people.items()}
            best = min(scores, key=scores.get)
            distance = round(scores[best], 3)
            if distance <= state["threshold"]:
                name = best
        results.append({"box": [round(float(v)) for v in face[:4]], "name": name, "distance": distance})
    return results


def save_gallery():
    GALLERY.parent.mkdir(exist_ok=True)
    temp = GALLERY.with_suffix(".tmp")
    temp.write_text(json.dumps({"model_id": state["model_id"], "people": state["people"]}))
    temp.replace(GALLERY)


@app.get("/api/health")
def health():
    return {"ready": state["model"] is not None, "error": state["error"], "threshold": state.get("threshold")}


@app.post("/api/settings")
def settings(threshold: float = Form(...)):
    ready()
    if not 0 < threshold <= 2:
        raise HTTPException(422, "Threshold must be between 0 and 2.")
    state["threshold"] = threshold
    return {"threshold": threshold}


@app.post("/api/recognize")
def recognize_image(file: UploadFile = File(...)):
    ready()
    image = decode(file.file.read())
    start = time.perf_counter()
    faces = recognise(image)
    return {"faces": faces, "ms": round((time.perf_counter() - start) * 1000)}


@app.post("/api/video")
def recognize_video(file: UploadFile = File(...), every: int = Form(3)):
    """Run the model on every Nth frame; the browser draws the boxes during playback."""
    ready()
    every = min(max(every, 2), 4)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("video" + Path(file.filename or "").suffix)
        path.write_bytes(file.file.read())
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        frames, index, start = [], 0, time.perf_counter()
        while capture.grab():
            if index % every == 0:
                ok, image = capture.retrieve()
                if ok:
                    frames.append({"t": index / fps, "faces": recognise(image),
                                   "width": image.shape[1], "height": image.shape[0]})
            index += 1
            if index > fps * 120:
                break
        capture.release()
    if not frames:
        raise HTTPException(400, "Could not read that video. Use an MP4 file.")
    return {"frames": frames, "processing_fps": round(index / (time.perf_counter() - start), 1)}


@app.websocket("/ws")
async def live(socket: WebSocket):
    """Live webcam stream: JPEG frame in, faces out."""
    await socket.accept()
    try:
        while True:
            data = await socket.receive_bytes()
            try:
                ready()
                start = time.perf_counter()
                faces = await run_in_threadpool(lambda: recognise(decode(data)))
                await socket.send_json({"faces": faces, "ms": round((time.perf_counter() - start) * 1000)})
            except HTTPException as e:
                await socket.send_json({"error": e.detail})
    except WebSocketDisconnect:
        pass


@app.get("/api/gallery")
def gallery():
    return [{"name": n, "photos": v["photos"]} for n, v in state["people"].items()]


@app.post("/api/enroll")
def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    ready()
    name = " ".join(name.split())
    if not name or len(name) > 50 or name.lower() == "unknown" or "/" in name or "\\" in name:
        raise HTTPException(422, "Enter a name of 1 to 50 characters (not 'Unknown').")
    crops, skipped = [], []
    for file in files[:20]:
        image = decode(file.file.read())
        faces = state["detector"].detect(image)
        if len(faces) == 1:
            crops.append(align(image, faces[0]))
        else:
            skipped.append(f"{file.filename}: {len(faces)} faces")
    if not crops:
        raise HTTPException(422, "No usable photo. Each needs exactly one face. " + "; ".join(skipped))
    with lock:
        vectors = embed(state["model"], crops)
        old = state["people"].get(name, {}).get("vectors", [])
        all_vectors = np.array(old + vectors.tolist())[-30:]
        centroid = all_vectors.mean(0)
        state["people"][name] = {"vectors": all_vectors.tolist(), "photos": len(all_vectors),
                                 "centroid": (centroid / np.linalg.norm(centroid)).tolist()}
        save_gallery()
    return {"name": name, "added": len(crops), "skipped": skipped}


@app.delete("/api/gallery/{name}")
def delete(name: str):
    with lock:
        if state["people"].pop(name, None) is None:
            raise HTTPException(404, "No such person.")
        save_gallery()
    return {"deleted": name}


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")
