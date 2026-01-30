import cv2
import torch
import numpy as np
import trimesh
import os
import glob
from pathlib import Path
from mdm.model.v2 import MDMModel as v2

# Configuration
INPUT_DIR = Path('doNow')
OUTPUT_DIR = INPUT_DIR / 'results'
CKPT_PATH = 'ckpt/model.pt'

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Device configuration (optimized for Apple Silicon)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

def preprocess_input_image(image_path, device):
    """Read image and convert to RGB format"""
    image_np = cv2.imread(str(image_path))
    if image_np is None:
        raise ValueError(f"Could not load image: {image_path}")
        
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    
    # Normalize
    image_tensor = torch.tensor(image_np, dtype=torch.float32, device=device) / 255.0
    image_tensor = (image_tensor - 0.5) / 0.5
    image_tensor = image_tensor.permute(2, 0, 1) # HWC -> CHW
    
    return image_np, image_tensor

def load_depth_map(depth_path):
    """Load depth map"""
    depth_np = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth_np is None:
        return None
        
    depth_np = depth_np.astype(np.float32) / 1000.0 # mm to m
    return depth_np

def depth_to_color_opencv(depth, vmin=None, vmax=None, colormap=cv2.COLORMAP_JET):
    """Visualize depth map"""
    valid_mask = depth > 0
    depth_clean = depth.copy()
    depth_clean[~valid_mask] = 0
    
    if vmin is None:
        vmin = depth_clean[valid_mask].min() if valid_mask.any() else 0
    if vmax is None:
        vmax = depth_clean[valid_mask].max() if valid_mask.any() else 1

    # Normalize to [0, 255]
    depth_normalized = np.clip((depth_clean - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255).astype(np.uint8)

    # Apply colormap
    depth_colored = cv2.applyColorMap(depth_normalized, colormap)

    # Handle invalid values
    depth_colored[~valid_mask] = [0, 0, 0]

    return depth_colored


def check_mps_fallback():
    if DEVICE.type == 'mps':
        fallback = os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')
        if fallback != '1':
            print("WARNING: You are using MPS but 'PYTORCH_ENABLE_MPS_FALLBACK' is not set to '1'.")
            print("         The script might crash on unsupported operations.")
            print("         Run with: PYTORCH_ENABLE_MPS_FALLBACK=1 python doNow.py")

import argparse

# ... (imports)

def main():
    parser = argparse.ArgumentParser(description="Batch inference for LingBot-Depth")
    parser.add_argument("--resolution", type=int, default=9, help="Resolution level (default: 9). Higher means more tokens.")
    parser.add_argument("--num_tokens", type=int, default=None, help="Explicit number of tokens (overrides resolution level).")
    parser.add_argument("--no-mask", action="store_true", help="Disable masking of output.")
    args = parser.parse_args()

    check_mps_fallback()
    
    # Load Model
    print(f"Loading model from {CKPT_PATH}...")
    try:
        model = v2.from_pretrained(CKPT_PATH).to(DEVICE)
        model.enable_pytorch_native_sdpa()
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Scan for jpg images
    image_files = list(INPUT_DIR.glob('*.jpg'))
    if not image_files:
        print(f"No .jpg files found in {INPUT_DIR}")
        return

    print(f"Found {len(image_files)} images to process.")
    print(f"Settings: Resolution={args.resolution}, Tokens={args.num_tokens}, Mask={not args.no_mask}")

    # Process each image
    for img_path in image_files:
        print(f"\nProcessing {img_path.name}...")
        
        try:
            # ... (loading code matches previous) ...
            # 1. Load RGB Image
            image_np, image_tensor = preprocess_input_image(img_path, DEVICE)
            h, w = image_np.shape[:2]

            # 2. Handle Depth Map
            # Try to find matching png
            depth_path = img_path.with_suffix('.png')
            depth_np = load_depth_map(depth_path)
            
            if depth_np is None:
                # Also try _depth.png convention if simple replace failed
                depth_path_alt = img_path.parent / (img_path.stem + '_depth.png')
                depth_np = load_depth_map(depth_path_alt)

            if depth_np is None:
                print(f"  > WARNING: No matching depth map found for {img_path.name}.")
                print(f"  > Creating zero-filled dummy depth map. Results may be suboptimal.")
                depth_np = np.zeros((h, w), dtype=np.float32)
            else:
                print(f"  > Found depth map: {depth_path.name}")
                if depth_np.shape != (h, w):
                     print(f"  > WARNING: Depth map shape {depth_np.shape} matches image {(h, w)}. Resizing depth.")
                     depth_np = cv2.resize(depth_np, (w, h), interpolation=cv2.INTER_NEAREST)

            depth_tensor = torch.tensor(depth_np, dtype=torch.float32, device=DEVICE)

            # 3. Dummy Intrinsics
            fx = max(w, h)
            fy = max(w, h)
            cx = w / 2.0
            cy = h / 2.0
            intrinsics = torch.tensor([[fx, 0, cx],
                                       [0, fy, cy],
                                       [0, 0, 1]], dtype=torch.float32, device=DEVICE)
            intrinsics[0] /= w
            intrinsics[1] /= h

            # 4. Inference
            with torch.no_grad():
                output = model.infer(
                    image_tensor, 
                    depth_in=depth_tensor, 
                    num_tokens=args.num_tokens,
                    resolution_level=args.resolution,
                    apply_mask=not args.no_mask,
                    intrinsics=intrinsics[None]
                )

            # ... (rest of saving code) ...

            depth_pred = output['depth'].squeeze().cpu().numpy()
            
            # 5. Save Results
            base_name = img_path.stem
            
            # Save visual comparison
            depth_raw_color = depth_to_color_opencv(depth_np)
            depth_pred_color = depth_to_color_opencv(depth_pred)
            depth_concat = np.concatenate([depth_raw_color, depth_pred_color], axis=1)
            
            res_img_path = OUTPUT_DIR / f"{base_name}_res.png"
            cv2.imwrite(str(res_img_path), depth_concat)
            print(f"  > Saved comparison: {res_img_path}")

            # Save Point Cloud
            if 'points' in output and output['points'] is not None:
                points_pred = output['points'].squeeze().cpu().numpy()
                # Simple subsampling for ply saving to keep it fast/smaller
                verts = points_pred.reshape(-1, 3)[::2]
                verts_color = image_np.reshape(-1, 3)[::2]
                
                # Filter out inf values (masked points)
                valid_verts_mask = np.all(np.isfinite(verts), axis=1)
                verts = verts[valid_verts_mask]
                verts_color = verts_color[valid_verts_mask]

                if len(verts) > 0:
                    point_cloud = trimesh.PointCloud(verts, verts_color)
                    res_ply_path = OUTPUT_DIR / f"{base_name}_pcd.ply"
                    point_cloud.export(str(res_ply_path))
                    print(f"  > Saved point cloud: {res_ply_path}")
                else:
                    print("  > WARNING: No valid points generated for point cloud.")

        except Exception as e:
            print(f"  > ERROR processing {img_path.name}: {e}")
            import traceback
            traceback.print_exc()

    print("\nBatch processing complete!")

if __name__ == "__main__":
    main()
