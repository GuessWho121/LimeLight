import torch
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import psutil

class LimeLightXAI:
    def __init__(self, model, target_layers):
        self.model = model
        self.target_layers = target_layers
        self.activations = {id(layer): None for layer in target_layers}
        self.hook_layers()

    def hook_layers(self):
        def get_hook_fn(layer_id):
            def hook_fn(module, input, output): 
                self.activations[layer_id] = output
            return hook_fn
        for layer in self.target_layers:
            layer.register_forward_hook(get_hook_fn(id(layer)))

    def generate_heatmaps(self, input_tensor, target_img):
        with torch.no_grad():
            output = self.model(input_tensor)
        
        heatmaps = []
        for layer in self.target_layers:
            layer_id = id(layer)
            act = self.activations[layer_id].squeeze().cpu().numpy()
            cam = np.mean(np.abs(act), axis=0)
            if np.max(cam) != np.min(cam):
                cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
            else:
                cam = np.zeros_like(cam)
            cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
            heatmaps.append(cam)
        return heatmaps, output.squeeze().cpu().numpy().transpose(1, 2, 0)

class CriticXAI:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activation = None
        self.hook = self.target_layer.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.activation = output

    def get_heatmap(self, input_tensor, original_shape):
        with torch.no_grad():
            _ = self.model(input_tensor)
        act = self.activation.squeeze().cpu().numpy()
        cam = np.mean(np.abs(act), axis=0)
        if np.max(cam) != np.min(cam):
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
        else:
            cam = np.zeros_like(cam)
            
        cam = cv2.resize(cam, (original_shape[1], original_shape[0]))
        return cam

def log_cnn_results(xai_tool, low, high, epoch, psnr, ssim_val, stage_name="Stage1-CNN"):
    heatmaps, enhanced_np = xai_tool.generate_heatmaps(low, high)
    low_np = low.squeeze().cpu().permute(1, 2, 0).numpy()
    high_np = high.squeeze().cpu().permute(1, 2, 0).numpy()
    
    print("-" * 150)
    fig = plt.figure(figsize=(24, 4))
    plt.suptitle(f"{stage_name} - Epoch {epoch} | PSNR: {psnr:.2f}dB | SSIM: {ssim_val:.4f}", fontsize=12, fontweight='bold')
    plt.subplot(1, 6, 1); plt.imshow(np.clip(low_np, 0, 1)); plt.title(f"{stage_name} Ep{epoch}\nInput", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.subplot(1, 6, 2); plt.imshow(heatmaps[0], cmap='jet'); plt.title("res1\nAct", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.subplot(1, 6, 3); plt.imshow(heatmaps[1], cmap='jet'); plt.title("res2\nAct", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.subplot(1, 6, 4); plt.imshow(heatmaps[2], cmap='jet'); plt.title("res3\nAct", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.subplot(1, 6, 5); plt.imshow(np.clip(enhanced_np, 0, 1)); plt.title(f"Output\n{psnr:.2f}dB", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.subplot(1, 6, 6); plt.imshow(high_np); plt.title("Target", fontsize=9, fontweight='bold'); plt.axis('off')
    plt.tight_layout(); plt.subplots_adjust(top=0.85)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig(os.path.join("results", f"{stage_name}_Epoch_{epoch}.png"), bbox_inches='tight')
    plt.close()

def log_gan_results(critic_xai, low, high, fake, epoch, psnr, ssim_val, stage_name="Stage2-GAN"):
    low_np = low.squeeze().cpu().permute(1, 2, 0).numpy()
    high_np = high.squeeze().cpu().permute(1, 2, 0).numpy()
    fake_np = fake.squeeze().cpu().permute(1, 2, 0).numpy()
    
    orig_shape = (low.shape[2], low.shape[3])
    fake_heatmap = critic_xai.get_heatmap(fake, orig_shape)
    real_heatmap = critic_xai.get_heatmap(high, orig_shape)
    
    print("-" * 150)
    fig = plt.figure(figsize=(24, 4))
    plt.suptitle(f"{stage_name} - Epoch {epoch} | PSNR: {psnr:.2f}dB | SSIM: {ssim_val:.4f}", fontsize=12, fontweight='bold')
    plt.subplot(1, 5, 1); plt.imshow(np.clip(low_np, 0, 1)); plt.title(f"Ep{epoch} Input", fontweight='bold'); plt.axis('off')
    plt.subplot(1, 5, 2); plt.imshow(np.clip(fake_np, 0, 1)); plt.title(f"GAN Output (Fake)\n{psnr:.2f}dB", fontweight='bold'); plt.axis('off')
    plt.subplot(1, 5, 3); plt.imshow(fake_heatmap, cmap='jet'); plt.title("Critic on FAKE\n(Red=Suspicious)", color='red', fontweight='bold'); plt.axis('off')
    plt.subplot(1, 5, 4); plt.imshow(high_np); plt.title("Target (Real)", fontweight='bold'); plt.axis('off')
    plt.subplot(1, 5, 5); plt.imshow(real_heatmap, cmap='jet'); plt.title("Critic on REAL\n(Expectation)", color='green', fontweight='bold'); plt.axis('off')
    plt.tight_layout()
    
    os.makedirs("results", exist_ok=True)
    plt.savefig(os.path.join("results", f"{stage_name}_Epoch_{epoch}.png"), bbox_inches='tight')
    plt.close()

def log_system_resources():
    ram = psutil.virtual_memory()
    print("-" * 50)
    print(f"🖥️  CPU RAM: {ram.percent}% Used ({ram.used / 1024**3:.2f} GB / {ram.total / 1024**3:.2f} GB)")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            print(f"🎮 GPU {i} ({name}):")
            print(f"   ┣ VRAM Allocated: {allocated:.2f} GB")
            print(f"   ┗ VRAM Reserved:  {reserved:.2f} GB")
    print("-" * 50)