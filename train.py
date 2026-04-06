import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from pytorch_msssim import ms_ssim
import torch.nn.functional as F
from torchvision import models
import wandb

from dataset import LOLDataset
from model import ResUNet, Discriminator
from loss import RGBHybridLoss
from utils import LimeLightXAI, CriticXAI, log_cnn_results, log_gan_results, log_system_resources

def main(args):
    os.makedirs("results", exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize Weights & Biases
    wandb.init(project="Low-Light-Restoration", name=f"Stage_{args.stage}_Run")
    wandb.config.update(vars(args))
    
    train_loader = DataLoader(LOLDataset(root_dir=args.train_dir), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LOLDataset(root_dir=args.val_dir), batch_size=1, shuffle=False)

    model = ResUNet().to(DEVICE)
    if os.path.exists(args.weights): 
        state_dict = torch.load(args.weights)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
        print("✅ CNN Weights Resumed.")

    if torch.cuda.device_count() > 1:
        print(f"🚀 Utilizing {torch.cuda.device_count()} GPUs for DataParallel!")
        model = nn.DataParallel(model)

    best_psnr = 0.0

    # ----------------------------
    # STAGE 1: CNN PRE-TRAINING
    # ----------------------------
    if args.stage == 1:
        core_model = model.module if isinstance(model, nn.DataParallel) else model
        xai_tool = LimeLightXAI(model, [core_model.res1, core_model.res2, core_model.res3])
        
        optimizer = optim.AdamW(model.parameters(), lr=args.lr / 10, weight_decay=0.01)
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=(len(train_loader) // args.acc_steps) * args.epochs)
        criterion, scaler = RGBHybridLoss(DEVICE), GradScaler('cuda')

        print(f"🔥 Starting Stage 1 Continuous Training Log | Target: 20dB+")
        
        for epoch in range(args.epochs):
            model.train()
            for i, (low, high) in enumerate(train_loader):
                low, high = low.to(DEVICE), high.to(DEVICE)
                with autocast('cuda'):
                    out = model(low)
                    loss = criterion(out, high, epoch) / args.acc_steps
                scaler.scale(loss).backward()
                
                if (i + 1) % args.acc_steps == 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                    scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

            model.eval()
            test_psnr_total, test_ssim_total = 0.0, 0.0
            with torch.no_grad():
                for low_v, high_v in val_loader:
                    low_v, high_v = low_v.to(DEVICE), high_v.to(DEVICE)
                    out_v = model(low_v)
                    mse_v = F.mse_loss(out_v, high_v)
                    test_psnr_total += (20 * torch.log10(1.0 / torch.sqrt(mse_v))).item()
                    test_ssim_total += ms_ssim(out_v, high_v, data_range=1.0).item()
            
            avg_test_psnr = test_psnr_total / len(val_loader)
            avg_test_ssim = test_ssim_total / len(val_loader)
            
            wandb.log({"Epoch": epoch + 1, "Test PSNR": avg_test_psnr, "Test SSIM": avg_test_ssim})
            
            current_ep = epoch + 1
            if current_ep == 1 or current_ep % 5 == 0:
                sample_low, sample_high = next(iter(val_loader))
                log_cnn_results(xai_tool, sample_low.to(DEVICE), sample_high.to(DEVICE), current_ep, avg_test_psnr, avg_test_ssim, "Stage1-CNN")
                
            print(f" Epoch {current_ep} Report | Test PSNR: {avg_test_psnr:.2f}dB | Best: {max(avg_test_psnr, best_psnr):.2f}dB")
            log_system_resources()

            if avg_test_psnr > best_psnr:
                best_psnr = avg_test_psnr
                save_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(save_dict, "best_model_v2.pth")
                print(f" New SOTA: {best_psnr:.2f}dB weights saved.")

    # ----------------------------
    # STAGE 2: GAN REFINEMENT
    # ----------------------------
    elif args.stage == 2:
        netD = Discriminator().to(DEVICE)
        
        model.eval()
        base_psnr_total = 0.0
        with torch.no_grad():
            for low_v, high_v in val_loader:
                out_v = model(low_v.to(DEVICE))
                base_psnr_total += (20 * torch.log10(1.0 / torch.sqrt(F.mse_loss(out_v, high_v.to(DEVICE))))).item()
        baseline_psnr = base_psnr_total / len(val_loader)
        print(f"🔒 Baseline PSNR Locked at: {baseline_psnr:.2f}dB")
        best_psnr = baseline_psnr

        if torch.cuda.device_count() > 1:
            netD = nn.DataParallel(netD)

        core_D = netD.module if isinstance(netD, nn.DataParallel) else netD
        critic_xai = CriticXAI(netD, core_D.model[3])
        
        optimizerG = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        optimizerD = optim.AdamW(netD.parameters(), lr=args.lr / 4, weight_decay=0.01)
        
        l1_crit, gan_crit = nn.L1Loss(), nn.BCEWithLogitsLoss()
        vgg = models.vgg19(weights='DEFAULT').features[:12].to(DEVICE).eval()
        for p in vgg.parameters(): p.requires_grad = False

        print(f"⚔️ Starting Stage 2 GAN Continuous Log | Target: Sharp Textures")
        
        for epoch in range(args.epochs):
            model.train(); netD.train()
            epoch_d_loss, epoch_g_loss = 0.0, 0.0
            
            for i, (low, high) in enumerate(train_loader):
                low, high = low.to(DEVICE), high.to(DEVICE)
                
                optimizerD.zero_grad()
                fake = model(low).detach()
                real_labels = torch.ones_like(netD(high)) * 0.9 
                fake_labels = torch.zeros_like(netD(fake))
                
                loss_D = (gan_crit(netD(high), real_labels) + gan_crit(netD(fake), fake_labels)) / 2
                loss_D.backward()
                optimizerD.step()
                epoch_d_loss += loss_D.item()

                optimizerG.zero_grad()
                fake = model(low)
                loss_pix = l1_crit(fake, high) + 0.05 * (1 - ms_ssim(fake, high, data_range=1.0))
                loss_vgg = 0.01 * F.mse_loss(vgg(fake), vgg(high))
                loss_adv = 0.01 * gan_crit(netD(fake), torch.ones_like(netD(fake)))
                
                total_G_loss = (loss_pix + loss_vgg + loss_adv)
                (total_G_loss / args.acc_steps).backward()
                epoch_g_loss += total_G_loss.item()
                
                if (i + 1) % args.acc_steps == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                    optimizerG.step()
                    optimizerG.zero_grad()

            avg_d_loss = epoch_d_loss / len(train_loader)
            avg_g_loss = epoch_g_loss / len(train_loader)

            model.eval()
            test_psnr_total, test_ssim_total = 0.0, 0.0
            with torch.no_grad():
                for low_v, high_v in val_loader:
                    low_v, high_v = low_v.to(DEVICE), high_v.to(DEVICE)
                    out_v = model(low_v)
                    test_psnr_total += (20 * torch.log10(1.0 / torch.sqrt(F.mse_loss(out_v, high_v)))).item()
                    test_ssim_total += ms_ssim(out_v, high_v, data_range=1.0).item()
            
            avg_test_psnr = test_psnr_total / len(val_loader)
            avg_test_ssim = test_ssim_total / len(val_loader)
            psnr_gain = avg_test_psnr - baseline_psnr
            
            wandb.log({
                "Epoch": epoch + 1, 
                "Test PSNR": avg_test_psnr, 
                "Test SSIM": avg_test_ssim,
                "Gain": psnr_gain,
                "Loss_G": avg_g_loss,
                "Loss_D": avg_d_loss
            })
            
            current_ep = epoch + 1
            if current_ep == 1 or current_ep % 3 == 0:
                sample_low, sample_high = next(iter(val_loader))
                sample_low, sample_high = sample_low.to(DEVICE), sample_high.to(DEVICE)
                with torch.no_grad():
                    sample_fake = model(sample_low)
                log_gan_results(critic_xai, sample_low, sample_high, sample_fake, current_ep, avg_test_psnr, avg_test_ssim)
            
            print(f" GAN Epoch {current_ep} Report | PSNR: {avg_test_psnr:.2f}dB | Gain: {psnr_gain:+.2f}dB | Loss_G: {avg_g_loss:.4f} | Loss_D: {avg_d_loss:.4f}")
            log_system_resources()

            if avg_test_psnr > best_psnr:
                best_psnr = avg_test_psnr
                save_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                torch.save(save_dict, "best_gan_model.pth")
                print(f" New GAN Best: {best_psnr:.2f}dB weights saved.")
                
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=int, required=True, help="1 for CNN, 2 for GAN")
    parser.add_argument('--train_dir', type=str, default='/kaggle/input/dataset/data/lol_dataset/our485')
    parser.add_argument('--val_dir', type=str, default='/kaggle/input/dataset/data/lol_dataset/eval15')
    parser.add_argument('--weights', type=str, default='best_model_v2.pth')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--acc_steps', type=int, default=4)
    args = parser.parse_args()
    main(args)