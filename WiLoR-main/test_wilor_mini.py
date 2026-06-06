import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("Testing WiLoR-mini with HuggingFace mirror...")
print(f"HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")

try:
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    print("Importing WiLoR-mini pipeline...")
    
    import torch
    
    # Set the pretrained directory to current directory
    wilor_pretrained_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"Using pretrained dir: {wilor_pretrained_dir}")
    
    # Check if models exist
    detector_path = os.path.join(wilor_pretrained_dir, "pretrained_models", "detector.pt")
    wilor_path = os.path.join(wilor_pretrained_dir, "pretrained_models", "wilor_final.ckpt")
    mano_path = os.path.join(wilor_pretrained_dir, "mano_data", "MANO_RIGHT.pkl")
    
    print(f"detector.pt exists: {os.path.exists(detector_path)}")
    print(f"wilor_final.ckpt exists: {os.path.exists(wilor_path)}")
    print(f"MANO_RIGHT.pkl exists: {os.path.exists(mano_path)}")
    
    pipeline = WiLorHandPose3dEstimationPipeline(
        device=torch.device("cuda"),
        dtype=torch.float32,
        wilor_pretrained_dir=wilor_pretrained_dir
    )
    print("Pipeline initialized successfully!")
    
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
