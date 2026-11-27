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

from evaluate import close_cache, collect_scores, open_cache
from model import Discriminator, Projection, PrototypeBank


class EvaluateSmokeTest(unittest.TestCase):
    def test_validation_calibration_test_scoring_and_visualization(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache_root = root / "cache"
            generator = np.random.default_rng(13)
            names = [f"sample_{idx}" for idx in range(6)]
            for split in ("val", "test"):
                folder = cache_root / split
                folder.mkdir(parents=True)
                shape = (6, 4, 256)
                for filename in ("features_map.dat", "features_sat.dat"):
                    values = generator.normal(size=shape).astype(np.float32)
                    mm = np.memmap(folder / filename, mode="w+", dtype=np.float32, shape=shape)
                    mm[:] = values
                    mm.flush()
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()
                    del mm
                np.save(folder / "labels.npy", np.array([0, 1, 0, 1, 0, 1], dtype=np.int64))
                (folder / "metadata.json").write_text(
                    json.dumps({"num_records": 6, "num_patches": 4, "embed_dim": 256, "dtype": "float32"}),
                    encoding="utf-8",
                )
                sat_paths = []
                osm_paths = []
                for idx, name in enumerate(names):
                    cls = "change" if idx % 2 else "no_change"
                    for kind, target in (("image", sat_paths), ("osm", osm_paths)):
                        img_dir = root / "data" / split / cls / kind
                        img_dir.mkdir(parents=True, exist_ok=True)
                        img_path = img_dir / f"{name}.png"
                        Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(img_path)
                        target.append(str(img_path))
                (folder / "paths.json").write_text(
                    json.dumps({"sat_path": sat_paths, "osm_path": osm_paths}),
                    encoding="utf-8",
                )

            projection = Projection().eval()
            discriminator = Discriminator().eval()
            bank = PrototypeBank()
            with torch.no_grad():
                bank.initialized.fill_(True)
                bank.active.fill_(True)
            bank.eval()
            val_cache = open_cache(cache_root / "val")
            try:
                pack = collect_scores(
                    val_cache, np.arange(6), projection, discriminator, bank, 6, torch.device("cpu"), "test"
                )
            finally:
                close_cache(val_cache)
            stats = {
                "disc_min": float(pack["disc_patch_scores"].min()),
                "disc_max": float(pack["disc_patch_scores"].max()),
                "prototype_min": float(pack["prototype_patch_scores"].min()),
                "prototype_max": float(pack["prototype_patch_scores"].max()),
            }
            state = {}
            for prefix, module in (
                ("pre_projection_fused.", projection),
                ("discriminator.", discriminator),
                ("prototype_bank.", bank),
            ):
                state.update({prefix + name: value for name, value in module.state_dict().items()})
            checkpoint = root / "model.pth"
            torch.save({"model_state_dict": state, "normalization_stats": stats}, checkpoint)
            output = root / "metrics.csv"
            visual_dir = root / "vis"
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
                    str(output),
                    "--visualize-results",
                    "--visual-save-dir",
                    str(visual_dir),
                    "--visual-limit",
                    "2",
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            result = rows[0]
            self.assertEqual(int(result["records"]), 6)
            self.assertNotIn("region", result)
            self.assertTrue(0.0 <= float(result["f1"]) <= 1.0)
            self.assertTrue(np.isfinite(float(result["threshold"])))
            self.assertEqual(len(list((visual_dir / "inria" / "test" / "quad").glob("*.png"))), 2)
            self.assertEqual(len(list((visual_dir / "inria" / "test" / "result").glob("*.png"))), 2)

            rejected = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "evaluate.py"),
                    "--dataset",
                    "openmapcd-split",
                    "--checkpoint",
                    str(checkpoint),
                    "--cache-root",
                    str(cache_root),
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
