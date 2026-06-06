"""
Lightweight WiLoR Hand Detection API - Minimal version
适合低内存服务器（2GB RAM）
仅支持 2D 检测，不包含 3D 渲染
"""

import os
import sys
import logging
from typing import Optional
import numpy as np
import cv2
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
_wilor_module = None


def setup_wilor_paths():
    """Setup WiLoR-mini module paths"""
    base_dir = "/home/ubuntu/wilor-lightweight/wilor_mini_src"
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    return base_dir


def download_wilor_models():
    """Download WiLoR models from HuggingFace"""
    from huggingface_hub import hf_hub_download

    base_dir = "/home/ubuntu/wilor-lightweight"
    pretrained_dir = os.path.join(base_dir, "pretrained_models")
    mano_dir = os.path.join(base_dir, "mano_data")

    os.makedirs(pretrained_dir, exist_ok=True)
    os.makedirs(mano_dir, exist_ok=True)

    # Download models
    models = [
        ("pretrained_models", "detector.pt"),
        ("pretrained_models", "wilor_final.ckpt"),
        ("pretrained_models", "mano_mean_params.npz"),
        ("pretrained_models", "MANO_RIGHT.pkl"),
    ]

    for subfolder, filename in models:
        local_path = os.path.join(base_dir, subfolder, filename)
        if not os.path.exists(local_path):
            logger.info(f"Downloading {filename}...")
            try:
                hf_hub_download(
                    repo_id="warmshao/WiLoR-mini",
                    subfolder=subfolder,
                    filename=filename,
                    local_dir=base_dir,
                )
            except Exception as e:
                logger.error(f"Failed to download {filename}: {e}")
                raise

    return pretrained_dir, mano_dir


def get_model():
    """Lazy load WiLoR model"""
    global _model

    if _model is None:
        logger.info("Setting up WiLoR...")

        # Setup paths
        base_dir = setup_wilor_paths()

        # Download models if needed
        pretrained_dir, mano_dir = download_wilor_models()

        # Import WiLoR
        try:
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )
        except ImportError as e:
            logger.error(f"Failed to import WiLoR: {e}")
            logger.info("Attempting manual setup...")

            # Create wilor_mini module structure
            wilor_mini_src = os.path.join(base_dir, "wilor_mini_src")
            if not os.path.exists(wilor_mini_src):
                logger.error("WiLoR-mini source not found")
                raise

            sys.path.insert(0, wilor_mini_src)
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline,
            )

        logger.info("Loading WiLoR model...")
        device = torch.device("cpu")
        logger.info(f"Using device: {device}")

        _model = WiLorHandPose3dEstimationPipeline(
            device=device,
            dtype=torch.float32,
            wilor_pretrained_dir=base_dir,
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
    Detect hands in an image

    Returns:
        - num_hands: Number of hands detected
        - hands: List with bbox, is_right, keypoints_2d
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

        return DetectionResult(num_hands=len(hands), hands=hands)

    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/hand-detect-visualization")
async def detect_with_visualization(file: UploadFile = File(...)):
    """
    Detect hands and return visualization image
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

        # Draw results
        output_image = image.copy()

        for result in results:
            bbox = result.get("hand_bbox", [])
            is_right = result.get("is_right", 1)

            # Draw bbox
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

        # Encode result
        _, buffer = cv2.imencode(".jpg", output_image)

        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
