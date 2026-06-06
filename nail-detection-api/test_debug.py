import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import cv2
import numpy as np
import torch
import pyrender
import trimesh

from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
from wilor_mini.models.wilor import WiLor

# Load model
model = WiLorHandPose3dEstimationPipeline(
    device=torch.device('cpu'),
    dtype=torch.float32,
    wilor_pretrained_dir='/app'
)

# Load test image
image = cv2.imread('/app/test_img.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
img_size = np.array([image.shape[1], image.shape[0]])

print(f"Image size: {img_size}")

# Predict
results = model.predict(image_rgb)

print(f"Detected {len(results)} hands")

for i, result in enumerate(results):
    print(f"\n=== Hand {i} ===")
    print(f"is_right: {result.get('is_right')}")
    print(f"bbox: {result.get('hand_bbox')}")
    
    if 'wilor_preds' in result:
        preds = result['wilor_preds']
        print(f"pred_vertices shape: {preds['pred_vertices'].shape}")
        print(f"pred_cam_t_full: {preds['pred_cam_t_full']}")
        print(f"scaled_focal_length: {preds['scaled_focal_length']}")
        print(f"pred_keypoints_3d shape: {preds['pred_keypoints_3d'].shape}")
        print(f"pred_keypoints_2d shape: {preds['pred_keypoints_2d'].shape}")
        
        # Check vertices range
        verts = preds['pred_vertices'][0]
        print(f"vertices range: min={verts.min():.4f}, max={verts.max():.4f}")
        
        # Check 2D keypoints
        kpts_2d = preds['pred_keypoints_2d'][0]
        print(f"2D keypoints range: x=[{kpts_2d[:,0].min():.1f}, {kpts_2d[:,0].max():.1f}], y=[{kpts_2d[:,1].min():.1f}, {kpts_2d[:,1].max():.1f}]")

# Get MANO faces
tmp = WiLor(
    mano_model_path='/app/pretrained_models/MANO_RIGHT.pkl',
    mano_mean_path='/app/pretrained_models/mano_mean_params.npz'
)
faces = tmp.mano.faces
print(f"\nMANO faces shape: {faces.shape}")
