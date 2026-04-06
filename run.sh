#!/bin/bash
set -e

echo "================================================================="
echo "🚀 Starting Low-Light Video Restoration Pipeline"
echo "================================================================="

# --- CONFIGURATION VARIABLES ---
TRAIN_DIR="dataset/lol_dataset/our485"
VAL_DIR="dataset/lol_dataset/eval15"
INPUT_VIDEO="dataset/5412064-hd_1920_1080_30fps.mp4"
OUTPUT_VIDEO="results/enhanced_video.mp4"
WEIGHTS_FILE="best_gan_model.pth"

CNN_EPOCHS=60
GAN_EPOCHS=40
CNN_BATCH=16
GAN_BATCH=8
LR=0.00005

# ---------------------------------------------------------
echo ""
echo "🛠️  [Phase 1/3] Starting Stage 1: CNN Pre-training..."
python3 train.py --stage 1 --train_dir "$TRAIN_DIR" --val_dir "$VAL_DIR" --epochs $CNN_EPOCHS --batch_size $CNN_BATCH --lr $LR

# ---------------------------------------------------------
echo ""
echo "⚔️  [Phase 2/3] Starting Stage 2: GAN Adversarial Refinement..."
python3 train.py --stage 2 --train_dir "$TRAIN_DIR" --val_dir "$VAL_DIR" --epochs $GAN_EPOCHS --batch_size $GAN_BATCH --lr $LR

# ---------------------------------------------------------
echo ""
echo "🎬 [Phase 3/3] Starting High-Speed Video Inference..."
python3 inference.py --input "$INPUT_VIDEO" --output "$OUTPUT_VIDEO" --weights "$WEIGHTS_FILE" --batch_size 16 --height 512

echo "================================================================="
echo "🎉 PIPELINE COMPLETE! Enhanced video saved to $OUTPUT_VIDEO"
echo "================================================================="