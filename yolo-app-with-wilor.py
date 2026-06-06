import json
import math
import os
import shutil
import uuid
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
RUNTIME_DIR = ROOT / "runtime"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
RESULT_DIR = RUNTIME_DIR / "results"
MODEL_PATH = Path(
    os.environ.get("NAIL_SEG_MODEL", ROOT / "models" / "nails_seg_s_yolov8_v1.pt")
)
CONFIDENCE = float(os.environ.get("NAIL_SEG_CONF", "0.2"))

# WiLoR paths
WILOR_DIR = Path("/home/ubuntu/wilor-lightweight")
WILOR_SRC_DIR = WILOR_DIR / "wilor_mini_src"

app = FastAPI(title="Precise Nail Try-On YOLO + WiLoR API")
model = None
wilor_model = None


def ensure_dirs():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Missing model file: {MODEL_PATH}")
        model = YOLO(str(MODEL_PATH))
    return model


def get_wilor_model():
    """Load WiLoR model for hand detection"""
    global wilor_model

    if wilor_model is None:
        try:
            # Add WiLoR source to path
            if str(WILOR_SRC_DIR) not in sys.path:
                sys.path.insert(0, str(WILOR_SRC_DIR))

            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )

            device = torch.device("cpu")
            wilor_model = WiLorHandPose3dEstimationPipeline(
                device=device,
                dtype=torch.float32,
                wilor_pretrained_dir=str(WILOR_DIR),
                verbose=False,  # Reduce logging
            )
        except Exception as e:
            print(f"Warning: Failed to load WiLoR model: {e}")
            return None

    return wilor_model


def polygon_from_mask(mask_xy):
    if mask_xy is None or len(mask_xy) == 0:
        return []
    polygon = np.array(mask_xy, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        return []
    if len(polygon) > 80:
        step = math.ceil(len(polygon) / 80)
        polygon = polygon[::step]
    return [[round(float(x), 2), round(float(y), 2)] for x, y in polygon]


def oriented_box_from_polygon(polygon, fallback_bbox, scale=1.22):
    if polygon:
        pts = np.array(polygon, dtype=np.float32)
    else:
        x1, y1, x2, y2 = [float(v) for v in fallback_bbox[:4]]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        x1, y1, x2, y2 = [float(v) for v in fallback_bbox[:4]]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

    rect = cv2.minAreaRect(pts)
    (cx, cy), (width, height), angle = rect
    if width <= 0 or height <= 0:
        x1, y1, x2, y2 = [float(v) for v in fallback_bbox[:4]]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        width, height = abs(x2 - x1), abs(y2 - y1)
        angle = 0.0

    if width < height:
        width, height = height, width
        angle += 90.0

    width *= scale
    height *= scale
    box = cv2.boxPoints(((cx, cy), (width, height), angle))
    return {
        "center": [round(float(cx), 2), round(float(cy), 2)],
        "width": round(float(width), 2),
        "height": round(float(height), 2),
        "angle": round(float(angle), 2),
        "points": [[round(float(x), 2), round(float(y), 2)] for x, y in box],
        "scale": scale,
    }


def draw_oriented_box(image, oriented_box, color):
    points = oriented_box.get("points") or []
    if len(points) < 4:
        return
    pts = np.array(points, dtype=np.int32)
    cv2.polylines(image, [pts], True, color, 2)


def public_runtime_path(path: Path):
    return "/" + path.relative_to(ROOT).as_posix()


@app.on_event("startup")
def startup():
    ensure_dirs()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "precise-tryon.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "wilor_available": WILOR_SRC_DIR.exists(),
    }


@app.post("/api/hand-detect-clean")
async def hand_detect_clean(file: UploadFile = File(...)):
    """
    Detect hands using WiLoR
    Returns hand bounding boxes, keypoints, and left/right classification
    """
    ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename or "hand.png").suffix or ".png"
    input_path = UPLOAD_DIR / f"{job_id}-hand{suffix}"

    with input_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    # Try to use WiLoR
    wilor = get_wilor_model()

    if wilor is None:
        # Fallback: WiLoR not available
        return {
            "id": job_id,
            "num_hands": 0,
            "hands": [],
            "hand_layers": [],
            "visual_layers": [],
            "visual_occlusion_relations": [],
            "render_plan": {},
            "imageUrl": public_runtime_path(input_path),
            "message": "WiLoR model not loaded. Please check server configuration.",
        }

    try:
        # Read and process image
        image = cv2.imread(str(input_path))
        if image is None:
            return JSONResponse({"error": "Invalid image file"}, status_code=400)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect hands
        results = wilor.predict(image_rgb)

        # Format results
        hands = []
        for result in results:
            hand_info = {
                "is_right": bool(result.get("is_right", 1)),
                "bbox": result.get("hand_bbox", []),
                "label": "right" if result.get("is_right", 1) else "left",
            }

            if "wilor_preds" in result:
                preds = result["wilor_preds"]

                # 2D keypoints
                kpts_2d = preds.get("pred_keypoints_2d")
                if kpts_2d is not None and len(kpts_2d) > 0:
                    hand_info["keypoints_2d"] = kpts_2d[0].tolist()

                # 3D keypoints (optional)
                kpts_3d = preds.get("pred_keypoints_3d")
                if kpts_3d is not None and len(kpts_3d) > 0:
                    hand_info["keypoints_3d"] = kpts_3d[0].tolist()

            hands.append(hand_info)

        return {
            "id": job_id,
            "num_hands": len(hands),
            "hands": hands,
            "hand_layers": [],  # For compatibility
            "visual_layers": [],
            "visual_occlusion_relations": [],
            "render_plan": {},
            "imageUrl": public_runtime_path(input_path),
            "message": "Success" if hands else "No hands detected",
        }

    except Exception as e:
        return JSONResponse(
            {
                "error": f"Hand detection failed: {str(e)}",
                "id": job_id,
                "num_hands": 0,
                "hands": [],
            },
            status_code=500,
        )


@app.post("/api/nail-segment")
async def nail_segment(file: UploadFile = File(...)):
    ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename or "hand.png").suffix or ".png"
    input_path = UPLOAD_DIR / f"{job_id}-nail-input{suffix}"
    output_path = RESULT_DIR / f"{job_id}-nail-segmented.jpg"
    json_path = RESULT_DIR / f"{job_id}-nail-segmentation.json"

    with input_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    image = cv2.imread(str(input_path))
    if image is None:
        return JSONResponse({"error": "Invalid image file"}, status_code=400)

    result = get_model()(image, conf=CONFIDENCE, verbose=False)[0]
    detections = []
    names = getattr(result, "names", {}) or {}
    masks_xy = result.masks.xy if result.masks is not None else []

    for index, box in enumerate(result.boxes):
        xyxy = box.xyxy[0].detach().cpu().numpy().astype(float).tolist()
        conf = float(box.conf[0].detach().cpu().item()) if box.conf is not None else 0.0
        cls_id = int(box.cls[0].detach().cpu().item()) if box.cls is not None else 0
        polygon = polygon_from_mask(masks_xy[index] if index < len(masks_xy) else None)
        oriented_box = oriented_box_from_polygon(polygon, xyxy)
        detections.append(
            {
                "id": index + 1,
                "class_id": cls_id,
                "class_name": names.get(cls_id, str(cls_id))
                if isinstance(names, dict)
                else str(cls_id),
                "confidence": round(conf, 4),
                "bbox": [round(float(v), 2) for v in xyxy],
                "center": oriented_box["center"],
                "polygon": polygon,
                "oriented_box": oriented_box,
                "assignment": {"assigned": False},
            }
        )

        x1, y1, x2, y2 = [int(v) for v in xyxy]
        if polygon:
            cv2.polylines(
                image, [np.array(polygon, dtype=np.int32)], True, (68, 154, 139), 2
            )
        cv2.rectangle(image, (x1, y1), (x2, y2), (120, 120, 120), 1)
        draw_oriented_box(image, oriented_box, (217, 79, 85))

    ai_orientation_payload = [
        {
            "nail_id": item.get("id"),
            "finger": None,
            "finger_label": None,
            "hand_side": None,
            "hand_side_label": None,
            "center": item["oriented_box"].get("center"),
            "oriented_box_points": item["oriented_box"].get("points") or [],
            "angle_degrees": item["oriented_box"].get("angle"),
            "long_axis_vector": None,
        }
        for item in detections
    ]

    payload = {
        "id": job_id,
        "inputUrl": public_runtime_path(input_path),
        "imageUrl": public_runtime_path(output_path),
        "jsonUrl": public_runtime_path(json_path),
        "handDetection": {"num_hands": 0, "hands": []},
        "num_nails": len(detections),
        "detections": detections,
        "ai_orientation_payload": ai_orientation_payload,
        "hand_count": 0,
        "hand_layers": [],
        "message": "Success",
    }

    cv2.imwrite(str(output_path), image)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


app.mount("/runtime", StaticFiles(directory=RUNTIME_DIR), name="runtime")
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
