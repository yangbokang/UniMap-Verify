"""Precompute frozen backbone features for validation or test pairs."""

import argparse
import os

import torch
from torchvision import models

from data import build_loader
from model import ProtoDiscNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    cache_dir = os.path.join(args.cache_root, args.split)
    if os.path.isfile(os.path.join(cache_dir, "metadata.json")) and not args.rebuild_cache:
        print(f"Feature cache already exists: {cache_dir}. Use --rebuild-cache to replace it.")
        return
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    model = ProtoDiscNet(device=device, backbone=backbone)
    loader = build_loader(args.data_root, args.split, args.batch_size, args.num_workers, shuffle=False)
    model.write_embedding_cache(loader, cache_dir, precompute_batch_size=args.batch_size)
    print(f"Wrote {args.split} feature cache to {cache_dir}")


if __name__ == "__main__":
    main()
