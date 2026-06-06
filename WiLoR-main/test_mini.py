# -*- coding: utf-8 -*-
import os
import cv2
import torch
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline

# Initialize pipeline
print("Initializing WiLoR pipeline...")
pipeline = WiLorHandPose3dEstimationPipeline(
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    dtype=torch.float32
)

# Test with demo images
img_folder = "demo_img"
output_folder = "demo_out_mini"
os.makedirs(output_folder, exist_ok=True)

import glob
img_paths = glob.glob(os.path.join(img_folder, "*.jpg")) + glob.glob(os.path.join(img_folder, "*.png"))

print(f"Found {len(img_paths)} images")

for img_path in img_paths:
    print(f"Processing {img_path}...")
    img = cv2.imread(img_path)
    
    # Run inference
    result = pipeline(img)
    
    # Save result
    output_path = os.path.join(output_folder, os.path.basename(img_path))
    cv2.imwrite(output_path, result)
    print(f"Saved to {output_path}")

print("Done!")
