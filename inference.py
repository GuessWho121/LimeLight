import os
import argparse
import torch
import torch.nn as nn
from torchvision import transforms
from torch.amp import autocast
import cv2
import numpy as np
from tqdm import tqdm

from model import ResUNet
from utils import log_system_resources

def load_trained_model(weights_path, device):
    model = ResUNet().to(device)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"❌ Weights file '{weights_path}' not found! Did you retrain the model?")
        
    state_dict = torch.load(weights_path, map_location=device)
    clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict)
    
    if torch.cuda.device_count() > 1:
        print(f"🚀 Utilizing {torch.cuda.device_count()} GPUs for High-Speed Inference!")
        model = nn.DataParallel(model)
        
    model.eval()
    print(f"✅ Model Loaded Successfully from {weights_path}")
    return model

def enhance_video_fast(model, input_video_path, output_video_path, device, target_height=512, batch_size=8):
    if not os.path.exists(input_video_path):
        raise FileNotFoundError(f"❌ Input video '{input_video_path}' not found!")

    cap = cv2.VideoCapture(input_video_path)
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    aspect_ratio = orig_width / orig_height
    new_height = target_height
    new_width = int(new_height * aspect_ratio)
    new_width = new_width if new_width % 2 == 0 else new_width + 1
    new_height = new_height if new_height % 2 == 0 else new_height + 1

    print(f"📼 Processing Video: {orig_width}x{orig_height} @ {fps}fps")
    print(f"⚡ Batch Size: {batch_size} frames | Precision: FP16 (Autocast)")
    log_system_resources()
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (new_width, new_height))
    transform = transforms.ToTensor()
    
    frame_buffer = []
    
    with torch.no_grad():
        for _ in tqdm(range(total_frames), desc="Enhancing Batches"):
            ret, frame = cap.read()
            if not ret: break
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (new_width, new_height))
            frame_buffer.append(transform(frame_resized))
            
            if len(frame_buffer) == batch_size:
                batch_tensor = torch.stack(frame_buffer).to(device)
                
                with autocast('cuda'):
                    out_batch = model(batch_tensor)
                
                for i in range(batch_size):
                    out_img = out_batch[i].cpu().permute(1, 2, 0).float().numpy()
                    out_img = (np.clip(out_img, 0, 1) * 255.0).astype(np.uint8)
                    out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
                    out.write(out_bgr)
                    
                frame_buffer = []
                
        if len(frame_buffer) > 0:
            batch_tensor = torch.stack(frame_buffer).to(device)
            with autocast('cuda'):
                out_batch = model(batch_tensor)
            
            for i in range(len(frame_buffer)):
                out_img = out_batch[i].cpu().permute(1, 2, 0).float().numpy()
                out_img = (np.clip(out_img, 0, 1) * 255.0).astype(np.uint8)
                out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
                out.write(out_bgr)

    cap.release()
    out.release()
    print(f"🎉 Done! Enhanced video saved to: {output_video_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help="Path to dark input video")
    parser.add_argument('--output', type=str, default="results/enhanced_video.mp4")
    parser.add_argument('--weights', type=str, default="best_gan_model.pth")
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--height', type=int, default=512)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        limelight_model = load_trained_model(args.weights, DEVICE)
        enhance_video_fast(limelight_model, args.input, args.output, DEVICE, target_height=args.height, batch_size=args.batch_size)
    except Exception as e:
        print(f"Error: {e}")