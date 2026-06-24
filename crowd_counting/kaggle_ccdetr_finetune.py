"""
Kaggle Notebook: CC-DETR Training from Scratch on Rushikonda Beach Dataset

Setup:
  1. Upload ccdetr_dataset/ as a Kaggle dataset
  2. Upload CC-DETR repo as another dataset
  3. Run this notebook with GPU T4 accelerator

Expected runtime: ~2-3 hours for 300 epochs on T4
"""

# ============================================================
# Cell 1: Setup
# ============================================================
import os
import sys
import subprocess

# Install missing deps
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy", "wandb"], check=True)

# Paths (adjust to your Kaggle dataset mount points)
CCDETR_REPO = "/kaggle/input/cc-detr-repo/CC-DETR"
DATASET_DIR = "/kaggle/input/rushikonda-gt-dataset/ccdetr_dataset"
OUTPUT_DIR = "/kaggle/working/ckpts"

# Copy CC-DETR repo to working dir (need write access)
WORK_REPO = "/kaggle/working/CC-DETR"
if not os.path.exists(WORK_REPO):
    import shutil
    shutil.copytree(CCDETR_REPO, WORK_REPO)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Cell 2: Patch and import
# ============================================================
import torch
sys.path.insert(0, WORK_REPO)

# Patch backbone path
_orig_load = torch.load
def _patched_load(p, *a, **kw):
    if isinstance(p, str) and p.endswith("alt_gvt_large.pth"):
        if not os.path.exists(p):
            return {}
    return _orig_load(p, *a, **kw)
torch.load = _patched_load

from Networks import ALTGVT1
torch.load = _orig_load

from train_net import Trainer

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ============================================================
# Cell 3: Configure training
# ============================================================
class Args:
    pass

args = Args()
args.data_dir = DATASET_DIR
args.dataset = "custom"
args.lr = 1e-5
args.weight_decay = 1e-4
args.resume = ""
args.max_epoch = 300
args.val_epoch = 5
args.val_start = 0
args.batch_size = 4  # T4 can handle 4 with crop_size=256
args.device = "0"
args.num_workers = 2
args.crop_size = 256
args.wot = 0.1
args.wtv = 0.01
args.reg = 10.0
args.num_of_iter_in_ot = 100
args.norm_cood = 0
args.run_name = "rushikonda_scratch"
args.wandb = 0

print(f"Dataset: {args.data_dir}")
print(f"Training from scratch (no pretrained checkpoint)")
print(f"LR: {args.lr}, Epochs: {args.max_epoch}, Batch: {args.batch_size}")

# Verify dataset
with open(os.path.join(DATASET_DIR, "train.list")) as f:
    train_count = sum(1 for line in f if line.strip())
with open(os.path.join(DATASET_DIR, "valid.list")) as f:
    valid_count = sum(1 for line in f if line.strip())
print(f"Train: {train_count} images, Valid: {valid_count} images")

# ============================================================
# Cell 4: Train
# ============================================================
trainer = Trainer(args)
trainer.setup()
trainer.train()

# ============================================================
# Cell 5: Copy best checkpoint
# ============================================================
import glob
ckpt_files = glob.glob(os.path.join(OUTPUT_DIR, "**", "best_model_*.pth"), recursive=True)
if ckpt_files:
    best = max(ckpt_files, key=os.path.getmtime)
    import shutil
    shutil.copy2(best, "/kaggle/working/cc_detr_rushikonda_best.pth")
    print(f"Best checkpoint: {best}")
    print(f"Copied to: /kaggle/working/cc_detr_rushikonda_best.pth")
else:
    print("No checkpoint found — check training logs")
