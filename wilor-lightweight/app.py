"""
Lightweight WiLoR Hand Detection API - 2D only, no 3D rendering
适合低内存服务器部署
"""

import os
import io
import base64
import logging
from typing import Optional
import numpy as np
import cv2
from PIL import Image
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import WiLoR-mini
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)

app = FastAPI(title="WiLoR Hand Detection API - Lightweight")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Global model instance
_model = None


def get_model():
    """Lazy load model to avoid loading on import"""
    global _model
    if _model is None:
        logger.info("Loading WiLoR model...")
        pretrained_dir = "/home/ubuntu/wilor-api"

        device = torch.device("cpu")  # Force CPU for low memory
        logger.info(f"Using device: {device}")

        _model = WiLorHandPose3dEstimationPipeline(
            device=device,
            dtype=torch.float32,
            wilor_pretrained_dir=pretrained_dir,
            verbose=True,
        )
        logger.info("WiLoR model loaded successfully")
    return _model


class DetectionResult(BaseModel):
    """Detection result schema"""

    num_hands: int
    hands: list
    message: str = "Success"


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "healthy", "service": "wilor-lightweight"}


@app.post("/api/hand-detect", response_model=DetectionResult)
async def detect_hands(file: UploadFile = File(...)):
    """
    Detect hands in an image and return 2D/3D pose estimation

    Returns:
        - num_hands: Number of hands detected
        - hands: List of hand detection results with 2D/3D keypoints
    """
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get model and predict
        model = get_model()
        results = model.predict(image_rgb)

        # Format results
        hands = []
        for result in results:
            hand_info = {
                "is_right": bool(result.get("is_right", 1)),
                "bbox": result.get("hand_bbox", []),
            }

            if "wilor_preds" in result:
                preds = result["wilor_preds"]
                hand_info["keypoints_3d"] = (
                    preds.get("pred_keypoints_3d", []).tolist()
                    if preds.get("pred_keypoints_3d") is not None
                    else None
                )
                hand_info["keypoints_2d"] = (
                    preds.get("pred_keypoints_2d", []).tolist()
                    if preds.get("pred_keypoints_2d") is not None
                    else None
                )

            hands.append(hand_info)

        return DetectionResult(num_hands=len(hands), hands=hands)

    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/hand-detect-2d")
async def detect_hands_2d(file: UploadFile = File(...)):
    """
    Detect hands and return 2D keypoints only (lightweight)
    """
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        model = get_model()
        results = model.predict(image_rgb)

        # Format for precise-tryon compatibility
        hands = []
        for result in results:
            hand_info = {
                "is_right": bool(result.get("is_right", 1)),
                "bbox": result.get("hand_bbox", []),
                "label": "right" if result.get("is_right", 1) else "left",
            }

            if "wilor_preds" in result:
                kpts_2d = result["wilor_preds"].get("pred_keypoints_2d")
                if kpts_2d is not None and len(kpts_2d) > 0:
                    hand_info["keypoints_2d"] = kpts_2d[0].tolist()

            hands.append(hand_info)

        return JSONResponse(
            {"num_hands": len(hands), "hands": hands, "message": "Success"}
        )

    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/hand-detect-visualization")
async def detect_with_visualization(file: UploadFile = File(...)):
    """
    Detect hands and return visualization image (2D keypoints only)
    """
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        model = get_model()
        results = model.predict(image_rgb)

        # Draw results on image
        output_image = image.copy()

        for result in results:
            bbox = result.get("hand_bbox", [])
            is_right = result.get("is_right", 1)

            # Draw bounding box
            if len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 255, 0) if is_right else (255, 0, 0)
                cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)
                label = "Right" if is_right else "Left"
                cv2.putText(
                    output_image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                )

            # Draw 2D keypoints
            if "wilor_preds" in result:
                keypoints_2d = result["wilor_preds"].get("pred_keypoints_2d")
                if keypoints_2d is not None and len(keypoints_2d) > 0:
                    kps = keypoints_2d[0]
                    for kp in kps:
                        x, y = int(kp[0]), int(kp[1])
                        cv2.circle(output_image, (x, y), 3, (0, 0, 255), -1)

        # Encode result image
        _, buffer = cv2.imencode(".jpg", output_image)

        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
