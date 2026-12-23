from contextlib import asynccontextmanager
from typing import Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.detector import ItemDetector
from app.schemas import AnalyzeResponse, HealthResponse

detector: Optional[ItemDetector] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = ItemDetector(device="cpu", score_threshold=0.30)
    yield


app = FastAPI(title="LostNFound AI Service", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", model_loaded=detector is not None)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(file: UploadFile = File(...)):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model AI belum siap")

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid")

    return detector.predict(image)