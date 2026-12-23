from typing import Optional
from pydantic import BaseModel, Field


class ColorItem(BaseModel):
    name: str = Field(..., description="Nama warna resmi dalam bahasa Indonesia (huruf kecil)")
    hex: str = Field(..., description="Kode warna hex, contoh: #1F3A93")
    ratio: float = Field(..., ge=0.0, le=1.0, description="Proporsi piksel warna pada area objek")


class DetectionItem(BaseModel):
    label: str = Field(..., description="Label objek terdeteksi dalam bahasa Indonesia")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score deteksi (0.0 - 1.0)")


class AnalyzeResponse(BaseModel):
    label: Optional[str] = Field(None, description="Label objek utama dengan skor tertinggi")
    score: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score objek utama")
    colors: list[ColorItem] = Field(default_factory=list, description="Daftar warna dominan objek utama")
    detections: list[DetectionItem] = Field(default_factory=list, description="Semua objek relevan yang terdeteksi")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool