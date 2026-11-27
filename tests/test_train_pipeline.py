import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import ChangeMatchDataset, build_loader, build_train_val_loaders
from model import ProtoDiscNet


class _TinyBackbone(torch.nn.Module):
    """Lightweight ResNet-like backbone exposing layer2 and layer3 for offline CPU smoke tests."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.layer2 = torch.nn.Sequential(
            torch.nn.Conv2d(8, 16, kernel_size=4, stride=4),
            torch.nn.ReLU(inplace=True),
        )
        self.layer3 = torch.nn.Sequential(
            torch.nn.Conv2d(16, 32, kernel_size=2, stride=2),
            torch.nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class TrainPipelineTest(unittest.TestCase):
    def _create_synthetic_dataset(self, root: Path):
        rng = np.random.default_rng(13)
        for split, per_class in (("train", 4), ("val", 2), ("test", 2)):
            for label in ("no_change", "change"):
                for kind in ("image", "osm"):
                    folder = root / split / label / kind
                    folder.mkdir(parents=True, exist_ok=True)
                for idx in range(per_class):
                    img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                    osm = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                    Image.fromarray(img).save(root / split / label / "image" / f"{split}_{label}_{idx}.png")
                    Image.fromarray(osm).save(root / split / label / "osm" / f"{split}_{label}_{idx}.png")

        jsonl = root / "descriptors.jsonl"
        entries = []
        for idx in range(4):
            density = "medium_density" if idx < 2 else "sparse_rural"
            entries.append(
                {
                    "id": f"train_no_change_{idx}",
                    "result": json.dumps(
                        {
                            "density_class": density,
                            "urban_style": "regular_grid",
                            "geographic_context": "inland_urban",
                            "description": f"synthetic sample {idx}",
                        }
                    ),
                }
            )
        jsonl.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        return jsonl

    def test_dataset_loader_one_class_protocol_and_semantic_grouping(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "subset"
            jsonl = self._create_synthetic_dataset(root)

            train_ds = ChangeMatchDataset(str(root), split="train", jsonl_path=str(jsonl))
            self.assertEqual(len(train_ds), 4)
            self.assertTrue(all(int(train_ds[i]["label"]) == 0 for i in range(len(train_ds))))
            self.assertEqual(int(train_ds[0]["semantic_label"]), int(train_ds[1]["semantic_label"]))
            self.assertEqual(int(train_ds[2]["semantic_label"]), int(train_ds[3]["semantic_label"]))
            self.assertNotEqual(int(train_ds[0]["semantic_label"]), int(train_ds[2]["semantic_label"]))

            train_no_mllm = ChangeMatchDataset(str(root), split="train", jsonl_path=None)
            self.assertEqual(int(train_no_mllm[0]["semantic_label"]), -1)

            val_ds = ChangeMatchDataset(str(root), split="val")
            self.assertEqual(len(val_ds), 4)
            self.assertEqual(sorted(int(val_ds[i]["label"]) for i in range(len(val_ds))), [0, 0, 1, 1])

    def test_end_to_end_cache_train_and_evaluate(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "inria"
            jsonl = self._create_synthetic_dataset(data_root)
            save_root = root / "run"
            cache_root = save_root / "feature_cache"

            torch.manual_seed(13)
            model = ProtoDiscNet(device="cpu", backbone=_TinyBackbone(), epochs=2)
            train_raw, val_raw = build_train_val_loaders(str(data_root), batch_size=2, num_workers=0, jsonl_path=str(jsonl))
            test_raw = build_loader(str(data_root), "test", batch_size=2, num_workers=0, shuffle=False)

            train_loader = model.precompute_embeddings(
                train_raw, str(cache_root / "train"), precompute_batch_size=2, rebuild=True, batch_size=2, shuffle=True, num_workers=0
            )
            val_loader = model.precompute_embeddings(
                val_raw, str(cache_root / "val"), precompute_batch_size=2, rebuild=True, batch_size=2, shuffle=False, num_workers=0
            )
            model.write_embedding_cache(test_raw, str(cache_root / "test"), precompute_batch_size=2)

            model.train_model(train_loader, val_loader, save_root=str(save_root))
            checkpoint = save_root / "best_model.pth"
            self.assertTrue(checkpoint.is_file())

            # Close DiskCachedEmbeddingDataset memmaps before temp dir cleanup on Windows
            for loader in (train_loader, val_loader):
                ds = loader.dataset
                for attr in ("_features_map", "_features_sat", "labels", "semantic_labels"):
                    arr = getattr(ds, attr, None)
                    mm = getattr(arr, "_mmap", None)
                    if mm is not None:
                        mm.close()

            metrics_csv = save_root / "test_metrics.csv"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "main.py"),
                    "--val",
                    "--dataset",
                    "inria",
                    "--checkpoint",
                    str(checkpoint),
                    "--cache-root",
                    str(cache_root),
                    "--eval-split",
                    "test",
                    "--output-csv",
                    str(metrics_csv),
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with metrics_csv.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(int(row["records"]), 4)
            self.assertTrue(np.isfinite(float(row["auroc"])))
            self.assertTrue(np.isfinite(float(row["aupr"])))


if __name__ == "__main__":
    unittest.main()
