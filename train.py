import argparse
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import models

from data import build_train_val_loaders
from model import ProtoDiscNet


DEFAULT_SAVE_ROOT = "runs/unimap_verify"


def parse_args():
    parser = argparse.ArgumentParser(description="Train the conditional map-key/image-value ProtoDiscNet.")
    parser.add_argument("--data-root", required=True, help="MapCheck-Bench subset root")
    parser.add_argument(
        "--jsonl-path",
        default=None,
        help="Corrected Qwen3-VL-8B descriptors in JSONL format (omit for random negative sampling / w/o MLLM)",
    )
    parser.add_argument("--save-root", default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--feature-cache-root", help="Defaults to SAVE_ROOT/feature_cache")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precompute-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--no-curriculum", dest="use_curriculum", action="store_false",
                        help="Disable curriculum learning and use --hard-mining-prob for every epoch.")
    parser.add_argument("--hard-mining-prob", type=float, default=0.9,
                        help="Hard-negative probability used when curriculum learning is disabled.")
    parser.add_argument("--curriculum-start", type=float, default=0.2,
                        help="Hard-negative probability at the start of curriculum learning.")
    parser.add_argument("--curriculum-end", type=float, default=0.9,
                        help="Maximum hard-negative probability during curriculum learning.")
    parser.add_argument("--limit-records", type=int, help="Debug/smoke limit for train and val records.")
    parser.set_defaults(use_curriculum=True)
    return parser.parse_args()


def limited_loader(loader, limit, split):
    if limit is None:
        return loader
    dataset = loader.dataset
    if split == "train":
        indices = list(range(min(int(limit), len(dataset))))
    else:
        if hasattr(dataset, "records"):
            labels = [int(record["label"]) for record in dataset.records]
        else:
            labels = [int(dataset.labels[idx]) for idx in range(len(dataset))]
        per_class = max(1, int(limit) // 2)
        zeros = [idx for idx, label in enumerate(labels) if label == 0][:per_class]
        ones = [idx for idx, label in enumerate(labels) if label == 1][: int(limit) - len(zeros)]
        indices = sorted(zeros + ones)
    return DataLoader(
        Subset(dataset, indices),
        batch_size=loader.batch_size,
        shuffle=split == "train",
        num_workers=loader.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main():
    args = parse_args()
    if args.feature_cache_root is None:
        args.feature_cache_root = os.path.join(args.save_root, "feature_cache")
    if args.jsonl_path is not None and not os.path.isfile(args.jsonl_path):
        raise FileNotFoundError(args.jsonl_path)
    if args.jsonl_path is None:
        print("No --jsonl-path provided; using uniform random negative sampling (w/o MLLM).")
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.save_root, exist_ok=True)

    train_cache_dir = os.path.join(args.feature_cache_root, "train")
    val_cache_dir = os.path.join(args.feature_cache_root, "val")
    backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    model = ProtoDiscNet(
        device=device,
        backbone=backbone,
        epochs=args.epochs,
        use_curriculum=args.use_curriculum,
        hard_mining_prob=args.hard_mining_prob,
        curriculum_start=args.curriculum_start,
        curriculum_end=args.curriculum_end,
    )

    train_raw, val_raw = build_train_val_loaders(
        root_dir=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        jsonl_path=args.jsonl_path,
    )
    train_raw = limited_loader(train_raw, args.limit_records, "train")
    val_raw = limited_loader(val_raw, args.limit_records, "val")

    train_loader = model.precompute_embeddings(
        train_raw,
        cache_dir=train_cache_dir,
        precompute_batch_size=args.precompute_batch_size,
        rebuild=args.rebuild_cache,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = model.precompute_embeddings(
        val_raw,
        cache_dir=val_cache_dir,
        precompute_batch_size=args.precompute_batch_size,
        rebuild=args.rebuild_cache,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    model.train_model(train_loader, val_loader, save_root=args.save_root)


if __name__ == "__main__":
    main()
