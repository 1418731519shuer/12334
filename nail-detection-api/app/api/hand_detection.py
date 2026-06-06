"""
Hand Detection API Router with 3D Rendering
"""
import os
# Set EGL platform for pyrender (Linux only)
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import io
import base64
import logging
from typing import Optional, List
import numpy as np
import cv2
from PIL import Image
import torch
import pyrender
import trimesh
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import Response
from pydantic import BaseModel

# Import WiLoR-mini
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline

router = APIRouter()
logger = logging.getLogger(__name__)

# Global model instance
_model = None
_mano_faces = None
_mano_faces_left = None
LIGHT_PURPLE = (0.25098039, 0.274117647, 0.65882353)


def get_model():
    """Lazy load model to avoid loading on import"""
    global _model
    if _model is None:
        logger.info("Loading WiLoR model...")
        # Use /app as pretrained dir (where models are mounted)
        pretrained_dir = "/app"
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")
        
        _model = WiLorHandPose3dEstimationPipeline(
            device=device,
            dtype=torch.float32,
            wilor_pretrained_dir=pretrained_dir
        )
        logger.info("WiLoR model loaded successfully")
    return _model


def get_mano_faces():
    """Get MANO faces for rendering"""
    global _mano_faces, _mano_faces_left
    if _mano_faces is None:
        from wilor_mini.models.wilor import WiLor
        # Load a temporary model to get faces
        tmp_model = WiLor(
            mano_model_path='/app/pretrained_models/MANO_RIGHT.pkl',
            mano_mean_path='/app/pretrained_models/mano_mean_params.npz'
        )
        faces = tmp_model.mano.faces
        
        # Add faces that make the hand mesh watertight (from official renderer)
        faces_new = np.array([[92, 38, 234],
                              [234, 38, 239],
                              [38, 122, 239],
                              [239, 122, 279],
                              [122, 118, 279],
                              [279, 118, 215],
                              [118, 117, 215],
                              [215, 117, 214],
                              [117, 119, 214],
                              [214, 119, 121],
                              [119, 120, 121],
                              [121, 120, 78],
                              [120, 108, 78],
                              [78, 108, 79]])
        _mano_faces = np.concatenate([faces, faces_new], axis=0)
        _mano_faces_left = _mano_faces[:, [0, 2, 1]]  # Flip for left hand
    return _mano_faces, _mano_faces_left


def get_light_poses(n_lights=5, elevation=np.pi / 3, dist=12):
    """Get lights in a circle around origin at elevation"""
    def make_translation(t):
        return make_4x4_pose(np.eye(3), t)
    
    def make_rotation(rx=0, ry=0, rz=0, order="xyz"):
        def rotx(theta):
            return np.array([
                [1, 0, 0],
                [0, np.cos(theta), -np.sin(theta)],
                [0, np.sin(theta), np.cos(theta)],
            ], dtype=np.float32)
        def roty(theta):
            return np.array([
                [np.cos(theta), 0, np.sin(theta)],
                [0, 1, 0],
                [-np.sin(theta), 0, np.cos(theta)],
            ], dtype=np.float32)
        def rotz(theta):
            return np.array([
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ], dtype=np.float32)
        Rx, Ry, Rz = rotx(rx), roty(ry), rotz(rz)
        if order == "xyz":
            R = Rz @ Ry @ Rx
        return make_4x4_pose(R, np.zeros(3))
    
    def make_4x4_pose(R, t):
        pose_3x4 = np.concatenate([R, t.reshape(3, 1)], axis=-1)
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        return np.concatenate([pose_3x4, bottom], axis=-2)
    
    thetas = elevation * np.ones(n_lights)
    phis = 2 * np.pi * np.arange(n_lights) / n_lights
    poses = []
    trans = make_translation(np.array([0, 0, dist]))
    for phi, theta in zip(phis, thetas):
        rot = make_rotation(rx=-theta, ry=phi, order="xyz")
        poses.append((rot @ trans))
    return poses


def create_raymond_lights() -> List[pyrender.Node]:
    """Return raymond light nodes for the scene."""
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])

    nodes = []
    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)

        z = np.array([xp, yp, zp])
        z = z / np.linalg.norm(z)
        x = np.array([-z[1], z[0], 0.0])
        if np.linalg.norm(x) == 0:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)

        matrix = np.eye(4)
        matrix[:3,:3] = np.c_[x,y,z]
        nodes.append(pyrender.Node(
            light=pyrender.DirectionalLight(color=np.ones(3), intensity=1.0),
            matrix=matrix
        ))
    return nodes


def vertices_to_trimesh(vertices, camera_translation, faces, faces_left, mesh_base_color=LIGHT_PURPLE, is_right=1):
    """Convert vertices to trimesh object (matching official implementation)"""
    vertex_colors = np.array([(*mesh_base_color, 1.0)] * vertices.shape[0])
    
    # Add camera translation to vertices (key step!)
    if is_right:
        mesh = trimesh.Trimesh(vertices.copy() + camera_translation, faces.copy(), vertex_colors=vertex_colors)
    else:
        mesh = trimesh.Trimesh(vertices.copy() + camera_translation, faces_left.copy(), vertex_colors=vertex_colors)
    
    # Apply 180 degree rotation around X axis
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    
    return mesh


class DetectionResult(BaseModel):
    """Detection result schema"""
    num_hands: int
    hands: list
    message: str = "Success"


class HandInfo(BaseModel):
    """Single hand information"""
    is_right: bool
    bbox: list
    keypoints_3d: Optional[list] = None
    keypoints_2d: Optional[list] = None


@router.post("/detect", response_model=DetectionResult)
async def detect_hands(file: UploadFile = File(...)):
    """
    Detect hands in an image and return 3D pose estimation
    
    Returns:
        - num_hands: Number of hands detected
        - hands: List of hand detection results with 3D keypoints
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
                "bbox": result.get("hand_bbox", [])
            }
            
            if "wilor_preds" in result:
                preds = result["wilor_preds"]
                hand_info["keypoints_3d"] = preds.get("pred_keypoints_3d", []).tolist() if preds.get("pred_keypoints_3d") is not None else None
                hand_info["keypoints_2d"] = preds.get("pred_keypoints_2d", []).tolist() if preds.get("pred_keypoints_2d") is not None else None
                hand_info["vertices"] = preds.get("pred_vertices", []).tolist() if preds.get("pred_vertices") is not None else None
                hand_info["cam_t"] = preds.get("pred_cam_t_full", []).tolist() if preds.get("pred_cam_t_full") is not None else None
                hand_info["focal_length"] = float(preds.get("scaled_focal_length", 5000))
            
            hands.append(hand_info)
        
        return DetectionResult(
            num_hands=len(hands),
            hands=hands
        )
        
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/detect-with-visualization")
async def detect_with_visualization(file: UploadFile = File(...)):
    """
    Detect hands and return visualization image (2D only, no 3D rendering)
    
    Returns:
        - Image with detected hands and 2D keypoints drawn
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
                cv2.putText(output_image, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Draw 2D keypoints
            if "wilor_preds" in result:
                keypoints_2d = result["wilor_preds"].get("pred_keypoints_2d")
                if keypoints_2d is not None and len(keypoints_2d) > 0:
                    kps = keypoints_2d[0]  # First batch
                    for kp in kps:
                        x, y = int(kp[0]), int(kp[1])
                        cv2.circle(output_image, (x, y), 3, (0, 0, 255), -1)
        
        # Encode result image
        _, buffer = cv2.imencode('.jpg', output_image)
        
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg"
        )
        
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/detect-with-3d")
async def detect_with_3d_rendering(file: UploadFile = File(...)):
    """
    Detect hands and return image with 3D mesh rendering overlay
    
    Returns:
        - Image with 3D hand mesh rendered on top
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
        img_size = np.array([image.shape[1], image.shape[0]])
        
        # Get model and predict
        model = get_model()
        results = model.predict(image_rgb)
        
        if len(results) == 0:
            # No hands detected, return original image
            _, buffer = cv2.imencode('.jpg', image)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        
        # Get MANO faces
        faces, faces_left = get_mano_faces()
        
        # Prepare data for rendering
        all_verts = []
        all_cam_t = []
        all_is_right = []
        focal_length = None
        
        for result in results:
            if "wilor_preds" not in result:
                continue
            
            preds = result["wilor_preds"]
            vertices = preds.get("pred_vertices")
            cam_t = preds.get("pred_cam_t_full")
            is_right = result.get("is_right", 1)
            focal_length = preds.get("scaled_focal_length", 5000)
            
            if vertices is None or cam_t is None:
                continue
            
            # Get vertices (first batch)
            # NOTE: wilor_mini already flips vertices for left hands internally, so no need to flip again
            verts = vertices[0].copy()
            
            all_verts.append(verts)
            all_cam_t.append(cam_t[0])
            all_is_right.append(is_right)
        
        if len(all_verts) == 0:
            _, buffer = cv2.imencode('.jpg', image)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        
        # Create renderer
        renderer = pyrender.OffscreenRenderer(
            viewport_width=img_size[0],
            viewport_height=img_size[1],
            point_size=1.0
        )
        
        # Create scene with white background
        scene = pyrender.Scene(bg_color=[1, 1, 1, 0.0], ambient_light=(0.3, 0.3, 0.3))
        
        # Add meshes
        for verts, cam_t, is_right in zip(all_verts, all_cam_t, all_is_right):
            mesh_trimesh = vertices_to_trimesh(verts, cam_t, faces, faces_left, LIGHT_PURPLE, is_right)
            mesh_pyrender = pyrender.Mesh.from_trimesh(mesh_trimesh)
            scene.add(mesh_pyrender)
        
        # Add camera at origin (key: camera pose is identity, vertices already have cam_t applied)
        camera_pose = np.eye(4)
        camera_center = [img_size[0] / 2., img_size[1] / 2.]
        camera = pyrender.IntrinsicsCamera(
            fx=focal_length, fy=focal_length,
            cx=camera_center[0], cy=camera_center[1], zfar=1e12
        )
        camera_node = pyrender.Node(camera=camera, matrix=camera_pose)
        scene.add_node(camera_node)
        
        # Add lighting
        light_poses = get_light_poses()
        light_poses.append(np.eye(4))
        for pose in light_poses:
            light = pyrender.DirectionalLight(color=np.ones(3), intensity=1.0)
            node = pyrender.Node(light=light, matrix=pose)
            scene.add_node(node)
        
        # Add raymond lights
        for node in create_raymond_lights():
            scene.add_node(node)
        
        # Render
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        renderer.delete()
        
        # Overlay on original image
        input_img = image_rgb.astype(np.float32) / 255.0
        valid_mask = color[:, :, 3:4]
        output_img = input_img * (1 - valid_mask) + color[:, :, :3] * valid_mask
        output_img = (output_img * 255).astype(np.uint8)
        
        # Convert back to BGR
        output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
        
        # Encode result
        _, buffer = cv2.imencode('.jpg', output_bgr)
        
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg"
        )
        
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/detect-base64", response_model=DetectionResult)
async def detect_hands_base64(image_base64: str = Form(...)):
    """
    Detect hands from base64 encoded image
    
    Args:
        image_base64: Base64 encoded image string
        
    Returns:
        Detection results with 3D keypoints
    """
    try:
        # Decode base64
        image_data = base64.b64decode(image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid base64 image")
        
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
                "bbox": result.get("hand_bbox", [])
            }
            
            if "wilor_preds" in result:
                preds = result["wilor_preds"]
                hand_info["keypoints_3d"] = preds.get("pred_keypoints_3d", []).tolist() if preds.get("pred_keypoints_3d") is not None else None
                hand_info["keypoints_2d"] = preds.get("pred_keypoints_2d", []).tolist() if preds.get("pred_keypoints_2d") is not None else None
                hand_info["vertices"] = preds.get("pred_vertices", []).tolist() if preds.get("pred_vertices") is not None else None
                hand_info["cam_t"] = preds.get("pred_cam_t_full", []).tolist() if preds.get("pred_cam_t_full") is not None else None
                hand_info["focal_length"] = float(preds.get("scaled_focal_length", 5000))
            
            hands.append(hand_info)
        
        return DetectionResult(
            num_hands=len(hands),
            hands=hands
        )
        
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
