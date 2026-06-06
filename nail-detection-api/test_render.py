import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import cv2
import numpy as np
import torch
import pyrender
import trimesh

from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
from wilor_mini.models.wilor import WiLor

print("Loading model...")
model = WiLorHandPose3dEstimationPipeline(
    device=torch.device('cpu'),
    dtype=torch.float32,
    wilor_pretrained_dir='/app'
)

print("Loading image...")
image = cv2.imread('/app/test_img.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
img_size = np.array([image.shape[1], image.shape[0]])

print(f"Image size: {img_size}")

print("Predicting...")
results = model.predict(image_rgb)
print(f"Detected {len(results)} hands")

# Get MANO faces
print("Loading MANO faces...")
tmp = WiLor(
    mano_model_path='/app/pretrained_models/MANO_RIGHT.pkl',
    mano_mean_path='/app/pretrained_models/mano_mean_params.npz'
)
faces = tmp.mano.faces

# Add watertight faces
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
faces = np.concatenate([faces, faces_new], axis=0)
faces_left = faces[:, [0, 2, 1]]

LIGHT_PURPLE = (0.25098039, 0.274117647, 0.65882353)

# Prepare data
all_verts = []
all_cam_t = []
all_is_right = []
focal_length = None

for result in results:
    preds = result['wilor_preds']
    verts = preds['pred_vertices'][0].copy()
    cam_t = preds['pred_cam_t_full'][0].copy()
    is_right = result['is_right']
    focal_length = preds['scaled_focal_length']
    
    # Flip x for left hand (matching official)
    verts[:, 0] = (2 * is_right - 1) * verts[:, 0]
    
    print(f"Hand: is_right={is_right}, cam_t={cam_t}")
    print(f"  verts range: x=[{verts[:,0].min():.4f}, {verts[:,0].max():.4f}]")
    
    all_verts.append(verts)
    all_cam_t.append(cam_t)
    all_is_right.append(is_right)

print(f"\nFocal length: {focal_length}")

# Create meshes (matching official vertices_to_trimesh)
print("\nCreating meshes...")
mesh_list = []
for verts, cam_t, is_right in zip(all_verts, all_cam_t, all_is_right):
    vertex_colors = np.array([(*LIGHT_PURPLE, 1.0)] * verts.shape[0])
    
    if is_right:
        mesh = trimesh.Trimesh(verts.copy() + cam_t, faces.copy(), vertex_colors=vertex_colors)
    else:
        mesh = trimesh.Trimesh(verts.copy() + cam_t, faces_left.copy(), vertex_colors=vertex_colors)
    
    # Apply 180 rotation around X
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    
    mesh_pyrender = pyrender.Mesh.from_trimesh(mesh)
    mesh_list.append(mesh_pyrender)
    print(f"  Mesh bounds: {mesh.bounds}")

# Create scene
print("\nCreating scene...")
scene = pyrender.Scene(bg_color=[1, 1, 1, 0.0], ambient_light=(0.3, 0.3, 0.3))

for i, mesh in enumerate(mesh_list):
    scene.add(mesh, f'mesh_{i}')

# Add camera at origin
camera_pose = np.eye(4)
camera_center = [img_size[0] / 2., img_size[1] / 2.]
camera = pyrender.IntrinsicsCamera(
    fx=focal_length, fy=focal_length,
    cx=camera_center[0], cy=camera_center[1], zfar=1e12
)
scene.add(camera, pose=camera_pose)

# Add lights
def create_raymond_lights():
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

for node in create_raymond_lights():
    scene.add_node(node)

# Render
print("Rendering...")
renderer = pyrender.OffscreenRenderer(viewport_width=img_size[0], viewport_height=img_size[1], point_size=1.0)
color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
renderer.delete()

color = color.astype(np.float32) / 255.0

# Overlay
input_img = image_rgb.astype(np.float32) / 255.0
valid_mask = color[:, :, 3:4]
output_img = input_img * (1 - valid_mask) + color[:, :, :3] * valid_mask
output_img = (output_img * 255).astype(np.uint8)

# Save
output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
cv2.imwrite('/app/output_3d.jpg', output_bgr)
print("Saved to /app/output_3d.jpg")
