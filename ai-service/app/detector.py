from typing import Optional
import cv2
import numpy as np
from mmdet.apis import DetInferencer

from app.schemas import AnalyzeResponse, ColorItem, DetectionItem

# Daftar 80 kelas COCO sesuai indeks pretrained MMDetection
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Mapping kelas COCO (Inggris) -> Label Bahasa Indonesia sesuai aiMapping.js
COCO_TO_ID = {
    "laptop": "laptop",
    "cell phone": "handphone",
    "keyboard": "keyboard",
    "mouse": "mouse",
    "remote": "remote",
    "backpack": "tas ransel",
    "handbag": "tas tangan",
    "suitcase": "koper",
    "clock": "jam",
    "tie": "dasi",
    "book": "buku",
    "scissors": "gunting",
    "umbrella": "payung",
    "bottle": "botol minum",
    "cup": "gelas",
}

# Tepat 8 warna resmi yang dipetakan COLOR_NAMES di backend/src/lib/aiMapping.js
COLOR_PALETTE = [
    {"name": "hitam",   "hex": "#1B1B1B", "lower": (0, 0, 0),     "upper": (179, 255, 50)},
    {"name": "putih",   "hex": "#F5F5F5", "lower": (0, 0, 200),   "upper": (179, 45, 255)},
    {"name": "abu-abu", "hex": "#808080", "lower": (0, 0, 51),    "upper": (179, 45, 199)},
    {"name": "merah",   "hex": "#C8102E", "lower": (0, 70, 50),   "upper": (8, 255, 255)},
    {"name": "merah",   "hex": "#C8102E", "lower": (165, 70, 50), "upper": (179, 255, 255)},
    {"name": "cokelat", "hex": "#8B4513", "lower": (9, 60, 35),   "upper": (22, 255, 170)},
    {"name": "kuning",  "hex": "#F2C500", "lower": (23, 70, 50),  "upper": (36, 255, 255)},
    {"name": "hijau",   "hex": "#2E8B57", "lower": (37, 60, 40),  "upper": (88, 255, 255)},
    {"name": "biru",    "hex": "#1F3A93", "lower": (89, 60, 40),  "upper": (135, 255, 255)},
]


class ItemDetector:
    def __init__(
        self,
        config_path: str = "/app/weights/rtmdet-ins_s_8xb32-300e_coco.py",
        weights_path: str = "/app/weights/rtmdet-ins_s_8xb32-300e_coco_20221121_212604-fdc5d7ec.pth",
        device: str = "cpu",
        score_threshold: float = 0.30,
    ):
        self.score_threshold = score_threshold
        self.inferencer = DetInferencer(
            model=config_path,
            weights=weights_path,
            device=device,
        )

    def extract_colors(
        self,
        image_bgr: np.ndarray,
        mask: Optional[np.ndarray] = None,
        top_k: int = 2,
    ) -> list[ColorItem]:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        if mask is not None and np.any(mask > 0):
            pixels = hsv[mask > 0]
        else:
            h, w, _ = hsv.shape
            crop = hsv[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
            pixels = crop.reshape(-1, 3)

        total_pixels = len(pixels)
        if total_pixels == 0:
            return []

        color_counts: dict[str, dict] = {}
        for entry in COLOR_PALETTE:
            lower = np.array(entry["lower"], dtype=np.uint8)
            upper = np.array(entry["upper"], dtype=np.uint8)
            matches = int(np.sum(np.all((pixels >= lower) & (pixels <= upper), axis=1)))
            if matches > 0:
                name = entry["name"]
                if name not in color_counts:
                    color_counts[name] = {"name": name, "hex": entry["hex"], "count": 0}
                color_counts[name]["count"] += matches

        sorted_colors = sorted(color_counts.values(), key=lambda x: x["count"], reverse=True)[:top_k]
        return [
            ColorItem(
                name=c["name"],
                hex=c["hex"],
                ratio=round(c["count"] / total_pixels, 2),
            )
            for c in sorted_colors
        ]

    def predict(self, image_bgr: np.ndarray) -> AnalyzeResponse:
        result = self.inferencer(image_bgr, return_datasamples=True, no_save_vis=True)
        data_sample = result["predictions"][0]
        pred_instances = data_sample.pred_instances

        labels = pred_instances.labels.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        masks = pred_instances.masks.cpu().numpy() if hasattr(pred_instances, "masks") else None

        detections: list[DetectionItem] = []
        primary_label: Optional[str] = None
        primary_score: float = 0.0
        primary_mask: Optional[np.ndarray] = None

        for idx, (label_id, score) in enumerate(zip(labels, scores)):
            score_val = float(score)
            if score_val < self.score_threshold:
                continue

            raw_name = COCO_CLASSES[int(label_id)] if int(label_id) < len(COCO_CLASSES) else None
            if not raw_name or raw_name not in COCO_TO_ID:
                continue

            indonesian_label = COCO_TO_ID[raw_name]
            rounded_score = round(score_val, 4)
            detections.append(DetectionItem(label=indonesian_label, score=rounded_score))

            if primary_label is None or rounded_score > primary_score:
                primary_label = indonesian_label
                primary_score = rounded_score
                if masks is not None:
                    primary_mask = masks[idx]

        if primary_label is None:
            return AnalyzeResponse(label=None, score=0.0, colors=[], detections=[])

        colors = self.extract_colors(image_bgr, mask=primary_mask)

        return AnalyzeResponse(
            label=primary_label,
            score=primary_score,
            colors=colors,
            detections=detections,
        )