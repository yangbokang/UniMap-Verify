import argparse
import csv
import json
import math
import os
import re

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score, roc_curve
from tqdm import tqdm

from model import FUSION_ALPHA, Discriminator, Projection, PrototypeBank, fuse_patch_scores


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained map-key/image-value conditional Prototype Bank."
    )
    parser.add_argument("--dataset", choices=("inria", "whu", "openmapcd"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--eval-split", choices=("val", "test"), default="val")
    parser.add_argument("--output-csv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit-records", type=int)
    parser.add_argument("--visualize-results", action="store_true", help="Save test-only Map/Aerial/GT/Result heatmaps.")
    parser.add_argument("--visual-save-dir", default="visual_results_test", help="Directory for result visualizations.")
    parser.add_argument("--visual-limit", type=int, help="Optional maximum number of test samples to visualize.")
    parser.add_argument("--visual-dpi", type=int, default=160)
    return parser.parse_args()


def open_cache(split_dir):
    with open(os.path.join(split_dir, "metadata.json"), "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    shape = (int(metadata["num_records"]), int(metadata["num_patches"]), int(metadata["embed_dim"]))
    dtype = np.dtype(metadata.get("dtype", "float32"))
    paths_path = os.path.join(split_dir, "paths.json")
    if os.path.exists(paths_path):
        with open(paths_path, "r", encoding="utf-8") as handle:
            paths = json.load(handle)
    else:
        paths = {"osm_path": [""] * shape[0], "sat_path": [""] * shape[0]}
    return {
        "features_map": np.memmap(os.path.join(split_dir, "features_map.dat"), dtype=dtype, mode="r", shape=shape),
        "features_sat": np.memmap(os.path.join(split_dir, "features_sat.dat"), dtype=dtype, mode="r", shape=shape),
        "labels": np.load(os.path.join(split_dir, "labels.npy"), mmap_mode="r"),
        "paths": paths,
        "shape": shape,
    }


def close_cache(cache):
    for key in ("features_map", "features_sat", "labels"):
        array = cache.get(key)
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()


def limited_indices(labels, limit, balanced):
    labels = np.asarray(labels, dtype=np.int64)
    if limit is None or limit >= labels.shape[0]:
        return np.arange(labels.shape[0], dtype=np.int64)
    if not balanced:
        return np.arange(limit, dtype=np.int64)
    per_class = max(1, limit // 2)
    zeros = np.flatnonzero(labels == 0)[:per_class]
    ones = np.flatnonzero(labels == 1)[: limit - zeros.shape[0]]
    indices = np.concatenate([zeros, ones])
    if indices.shape[0] < min(limit, labels.shape[0]):
        used = np.zeros(labels.shape[0], dtype=bool)
        used[indices] = True
        extra = np.flatnonzero(~used)[: min(limit, labels.shape[0]) - indices.shape[0]]
        indices = np.concatenate([indices, extra])
    return np.sort(indices.astype(np.int64))


def select_youden_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    youden = tpr - fpr
    youden[~np.isfinite(thresholds)] = -np.inf
    return float(thresholds[np.argmax(youden)])


def load_modules(checkpoint_path, device, return_checkpoint=False):
    prototype_bank = PrototypeBank(256, 128).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)

    def extract(prefix):
        return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}

    prototype_bank.load_state_dict(extract("prototype_bank."))
    if int(prototype_bank.format_version.item()) != 2 or not bool(prototype_bank.initialized.item()):
        raise RuntimeError("Checkpoint does not contain an initialized conditional Prototype Bank")
    prototype_bank.eval()
    projection = Projection(512, 256, 3).to(device)
    discriminator = Discriminator(256, 512).to(device)
    projection.load_state_dict(extract("pre_projection_fused."))
    discriminator.load_state_dict(extract("discriminator."))
    projection.eval()
    discriminator.eval()
    if return_checkpoint:
        return projection, discriminator, prototype_bank, checkpoint
    return projection, discriminator, prototype_bank


def iter_patch_scores(cache, indices, projection, discriminator, prototype_bank, batch_size, device, desc):
    features_map = cache["features_map"]
    features_sat = cache["features_sat"]
    with torch.no_grad():
        for start in tqdm(range(0, len(indices), batch_size), desc=desc):
            batch_indices = indices[start : start + batch_size]
            map_batch = torch.from_numpy(np.asarray(features_map[batch_indices])).to(
                device=device,
                dtype=torch.float32,
            )
            image_batch = torch.from_numpy(np.asarray(features_sat[batch_indices])).to(
                device=device,
                dtype=torch.float32,
            )
            pair = torch.cat([map_batch, image_batch], dim=-1)
            projected = projection(pair.reshape(-1, pair.shape[-1]))
            disc_patch = (1.0 - torch.sigmoid(discriminator(projected))).view(
                map_batch.shape[0],
                map_batch.shape[1],
            )
            prototype_patch = prototype_bank.anomaly_score(
                map_batch.reshape(-1, map_batch.shape[-1]),
                image_batch.reshape(-1, image_batch.shape[-1]),
            ).view(map_batch.shape[0], map_batch.shape[1])
            labels = np.asarray(cache["labels"][batch_indices], dtype=np.int64)
            yield disc_patch, prototype_patch, labels


def collect_scores(cache, indices, projection, discriminator, prototype_bank, batch_size, device, desc):
    labels_all = []
    discriminator_scores = []
    prototype_scores = []
    discriminator_patch_scores = []
    prototype_patch_scores = []
    for disc_patch, prototype_patch, labels in iter_patch_scores(
        cache,
        indices,
        projection,
        discriminator,
        prototype_bank,
        batch_size,
        device,
        desc,
    ):
        labels_all.extend(labels.tolist())
        discriminator_scores.extend(disc_patch.max(dim=1).values.detach().cpu().tolist())
        prototype_scores.extend(prototype_patch.max(dim=1).values.detach().cpu().tolist())
        discriminator_patch_scores.append(disc_patch.detach().cpu())
        prototype_patch_scores.append(prototype_patch.detach().cpu())
    return {
        "labels": np.asarray(labels_all, dtype=np.int64),
        "disc_scores": np.asarray(discriminator_scores, dtype=np.float64),
        "prototype_scores": np.asarray(prototype_scores, dtype=np.float64),
        "disc_patch_scores": torch.cat(discriminator_patch_scores, dim=0),
        "prototype_patch_scores": torch.cat(prototype_patch_scores, dim=0),
    }


def safe_stem(path):
    stem = os.path.splitext(os.path.basename(str(path)))[0] or "sample"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def infer_mask_path(sat_path, osm_path):
    candidates = []
    for source in (sat_path, osm_path):
        if not source:
            continue
        parts = re.split(r"[/\\]", str(source))
        for folder in ("image", "osm"):
            if folder in parts:
                replaced = list(parts)
                replaced[replaced.index(folder)] = "mask"
                candidates.append(os.sep.join(replaced))
    expanded = []
    for candidate in candidates:
        expanded.append(candidate)
        base, _ext = os.path.splitext(candidate)
        expanded.extend(base + ext for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    for candidate in expanded:
        if os.path.exists(candidate):
            return candidate
    return None


def load_rgb(path, size=None):
    from PIL import Image

    if path and os.path.exists(path):
        image = Image.open(path).convert("RGB")
    else:
        image = Image.new("RGB", size or (256, 256), color=(0, 0, 0))
    return np.asarray(image)


def load_gt(mask_path, label, size):
    from PIL import Image

    if mask_path and os.path.exists(mask_path):
        return np.asarray(Image.open(mask_path).convert("L"))
    fill = 255 if int(label) == 1 else 0
    return np.full((size[1], size[0]), fill, dtype=np.uint8)


def patch_scores_to_grid(scores):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    side = int(math.sqrt(scores.shape[0]))
    if side * side == scores.shape[0]:
        return scores.reshape(side, side)
    return scores.reshape(1, -1)


def save_visual_pair(sat_path, map_path, mask_path, label, result_grid, output_dir, filename_prefix, dpi):
    import matplotlib
    from PIL import Image, ImageDraw

    quad_dir = os.path.join(output_dir, "quad")
    result_dir = os.path.join(output_dir, "result")
    os.makedirs(quad_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    aerial_img = load_rgb(sat_path)
    map_img = load_rgb(map_path, size=(aerial_img.shape[1], aerial_img.shape[0]))
    gt_img = load_gt(mask_path, label, (aerial_img.shape[1], aerial_img.shape[0]))
    match_flag = "change" if int(label) == 1 else "no_change"
    out_base = f"{filename_prefix}_{match_flag}"

    height, width = aerial_img.shape[:2]
    cmap = matplotlib.colormaps.get_cmap("jet")
    result = np.asarray(result_grid, dtype=np.float32)
    result = (result - np.nanmin(result)) / (np.nanmax(result) - np.nanmin(result) + 1e-8)
    result_img = Image.fromarray((cmap(result)[..., :3] * 255.0).astype(np.uint8)).resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    gradient = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
    bar_rgb = (cmap(gradient)[..., :3] * 255.0).astype(np.uint8)
    colorbar = Image.fromarray(np.repeat(bar_rgb, 18, axis=1))

    def titled_panel(array_or_image, title):
        image = array_or_image if isinstance(array_or_image, Image.Image) else Image.fromarray(array_or_image)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (width, height + 34), color=(255, 255, 255))
        canvas.paste(image.convert("RGB"), (0, 34))
        draw = ImageDraw.Draw(canvas)
        text_x = max(4, (width - int(draw.textlength(title))) // 2)
        draw.text((text_x, 9), title, fill=(0, 0, 0))
        return canvas

    panels = (
        titled_panel(aerial_img, "Aerial image"),
        titled_panel(map_img, "Map"),
        titled_panel(np.stack([gt_img] * 3, axis=-1), "GT"),
        titled_panel(result_img, "Result"),
    )
    gap = 10
    quad = Image.new("RGB", (4 * width + 4 * gap + colorbar.width, height + 34), color=(255, 255, 255))
    x = 0
    for panel in panels:
        quad.paste(panel, (x, 0))
        x += width + gap
    quad.paste(colorbar, (x, 34))
    quad.save(os.path.join(quad_dir, f"{out_base}_quad.png"), dpi=(dpi, dpi))

    single = Image.new("RGB", (width + gap + colorbar.width, height + 34), color=(255, 255, 255))
    single.paste(panels[-1], (0, 0))
    single.paste(colorbar, (width + gap, 34))
    single.save(os.path.join(result_dir, f"{out_base}_result.png"), dpi=(dpi, dpi))


def export_visual_results(
    cache,
    eval_indices,
    projection,
    discriminator,
    prototype_bank,
    batch_size,
    device,
    save_dir,
    visual_limit,
    dpi,
    normalization_stats,
):
    if visual_limit is not None:
        eval_indices = eval_indices[: int(visual_limit)]
    if len(eval_indices) == 0:
        print("No test samples selected for visualization.")
        return

    paths = cache.get("paths", {})
    osm_paths = paths.get("osm_path", [""] * cache["shape"][0])
    sat_paths = paths.get("sat_path", [""] * cache["shape"][0])
    exported = 0
    score_batches = iter_patch_scores(
        cache,
        eval_indices,
        projection,
        discriminator,
        prototype_bank,
        batch_size,
        device,
        "Saving test visualizations",
    )
    offset = 0
    for disc_patch, prototype_patch, labels in score_batches:
        result_patch = fuse_patch_scores(disc_patch, prototype_patch, normalization_stats).detach().cpu().numpy()
        batch_indices = eval_indices[offset : offset + result_patch.shape[0]]
        offset += result_patch.shape[0]
        for local_idx, cache_idx in enumerate(batch_indices):
            sat_path = sat_paths[int(cache_idx)] if int(cache_idx) < len(sat_paths) else ""
            map_path = osm_paths[int(cache_idx)] if int(cache_idx) < len(osm_paths) else ""
            save_visual_pair(
                sat_path=sat_path,
                map_path=map_path,
                mask_path=infer_mask_path(sat_path, map_path),
                label=labels[local_idx],
                result_grid=patch_scores_to_grid(result_patch[local_idx]),
                output_dir=save_dir,
                filename_prefix=f"{safe_stem(sat_path)}_idx{int(cache_idx):06d}",
                dpi=dpi,
            )
            exported += 1
    print(f"Wrote {exported} test visualizations to {save_dir}")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    projection, discriminator, prototype_bank, checkpoint = load_modules(args.checkpoint, device, return_checkpoint=True)
    normalization_stats = checkpoint.get("normalization_stats")
    if normalization_stats is None:
        raise RuntimeError("Checkpoint lacks validation-set normalization statistics; retrain with the paper protocol")
    val_cache = open_cache(os.path.join(args.cache_root, "val"))
    eval_cache = None
    try:
        val_indices = np.arange(val_cache["shape"][0], dtype=np.int64)
        val_pack = collect_scores(
            val_cache, val_indices, projection, discriminator, prototype_bank,
            args.batch_size, device, "Scoring validation set for threshold",
        )
        val_fused = fuse_patch_scores(
            val_pack["disc_patch_scores"], val_pack["prototype_patch_scores"], normalization_stats
        ).max(dim=1).values.numpy().astype(np.float64, copy=False)
        threshold = select_youden_threshold(val_pack["labels"], val_fused)
        eval_cache = open_cache(os.path.join(args.cache_root, args.eval_split))
        eval_indices = limited_indices(eval_cache["labels"], args.limit_records, balanced=True)
        pack = collect_scores(
            eval_cache,
            eval_indices,
            projection,
            discriminator,
            prototype_bank,
            args.batch_size,
            device,
            "Scoring conditional prototypes",
        )
        disc_auroc = roc_auc_score(pack["labels"], pack["disc_scores"])
        disc_aupr = average_precision_score(pack["labels"], pack["disc_scores"])
        prototype_auroc = roc_auc_score(pack["labels"], pack["prototype_scores"])
        prototype_aupr = average_precision_score(pack["labels"], pack["prototype_scores"])
        fused_patch = fuse_patch_scores(
            pack["disc_patch_scores"],
            pack["prototype_patch_scores"],
            normalization_stats,
        )
        fused = fused_patch.max(dim=1).values.numpy().astype(np.float64, copy=False)
        precision, recall, f1, _ = precision_recall_fscore_support(
            pack["labels"], (fused >= threshold).astype(np.int64), average="binary", zero_division=0
        )
        result = {
            "dataset": args.dataset,
            "eval_split": args.eval_split,
            "alpha": FUSION_ALPHA,
            "auroc": roc_auc_score(pack["labels"], fused),
            "aupr": average_precision_score(pack["labels"], fused),
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "disc_auroc": disc_auroc,
            "disc_aupr": disc_aupr,
            "conditional_prototype_auroc": prototype_auroc,
            "conditional_prototype_aupr": prototype_aupr,
            "records": int(pack["labels"].shape[0]),
        }
        print(
            f"{result['dataset']} {result['eval_split']}: AUROC={result['auroc']:.6f}, "
            f"AUPR={result['aupr']:.6f}, alpha={result['alpha']:.3f}, "
            f"F1={result['f1']:.6f}, threshold={threshold:.6f}, "
            f"prototype={result['conditional_prototype_auroc']:.6f}, disc={result['disc_auroc']:.6f}"
        )
        if args.output_csv:
            output_parent = os.path.dirname(args.output_csv)
            if output_parent:
                os.makedirs(output_parent, exist_ok=True)
            with open(args.output_csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(result.keys()))
                writer.writeheader()
                writer.writerow(result)
            print(f"Wrote {args.output_csv}")
        if args.visualize_results:
            if args.eval_split != "test":
                print("Skipping visualization because --visualize-results is test-only; set --eval-split test.")
            else:
                export_visual_results(
                    cache=eval_cache,
                    eval_indices=eval_indices,
                    projection=projection,
                    discriminator=discriminator,
                    prototype_bank=prototype_bank,
                    batch_size=args.batch_size,
                    device=device,
                    save_dir=os.path.join(args.visual_save_dir, args.dataset, args.eval_split),
                    visual_limit=args.visual_limit,
                    dpi=args.visual_dpi,
                    normalization_stats=normalization_stats,
                )
    finally:
        close_cache(val_cache)
        if eval_cache is not None:
            close_cache(eval_cache)


if __name__ == "__main__":
    main()
