"""
Fine-tune CC-DETR on Rushikonda beach ground-truth annotations.

Uses the pre-trained ShanghaiTech-A checkpoint (cc_detr_sha_best.pth)
and fine-tunes on our custom Rushikonda dataset.

Usage:
    source .venv_yolov12/bin/activate
    python train_ccdetr_rushikonda.py [--max-epoch 200] [--lr 5e-6]
"""

import os
import sys
import argparse

# Add CC-DETR to path
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "external", "CC-DETR")
sys.path.insert(0, REPO)

import torch

# Patch the hardcoded backbone path before importing
_orig_load = torch.load
def _patched_load(p, *a, **kw):
    if isinstance(p, str) and p.endswith("alt_gvt_large.pth"):
        if not os.path.exists(p):
            class _Empty(dict):
                def items(self): return []
            return _Empty()
    return _orig_load(p, *a, **kw)
torch.load = _patched_load

from train_net import Trainer


class Args:
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-epoch', type=int, default=300)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--resume', default='', help='Resume from checkpoint')
    parser.add_argument('--pretrained', default='ckpts/cc_detr_sha_best.pth',
                        help='Pretrained checkpoint to fine-tune from')
    cli = parser.parse_args()

    args = Args()
    args.data_dir = os.path.join(HERE, "ccdetr_dataset")
    args.dataset = "custom"
    args.lr = cli.lr
    args.weight_decay = 1e-4
    args.resume = cli.resume if cli.resume else cli.pretrained
    args.max_epoch = cli.max_epoch
    args.val_epoch = 5
    args.val_start = 0
    args.batch_size = cli.batch_size
    args.device = "0"  # Will be overridden by trainer for MPS
    args.num_workers = 0
    args.crop_size = cli.crop_size
    args.wot = 0.1
    args.wtv = 0.01
    args.reg = 10.0
    args.num_of_iter_in_ot = 100
    args.norm_cood = 0
    args.run_name = "rushikonda_finetune"
    args.wandb = 0

    print(f"Fine-tuning CC-DETR on Rushikonda dataset")
    print(f"  Data: {args.data_dir}")
    print(f"  Pretrained: {args.resume}")
    print(f"  LR: {args.lr}, Epochs: {args.max_epoch}, Batch: {args.batch_size}")

    trainer = Trainer(args)
    trainer.setup()
    trainer.train()


if __name__ == "__main__":
    main()
