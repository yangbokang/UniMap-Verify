import json
import os
import re
from typing import Dict

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class ChangeMatchDataset(Dataset):
    """Paired OSM/aerial patches in the MapCheck-Bench directory layout."""

    def __init__(self, root_dir, split="train", image_transform=None, jsonl_path=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.root_dir = root_dir
        self.split = split
        self.transform = image_transform
        self.semantic_labels = self._load_semantic_labels(jsonl_path) if jsonl_path else {}
        self.records = self._load_records()

    def _load_records(self):
        if self.split == "train":
            records = self._find_pairs("train", "no_change", 0)
            print(f"Loaded {len(records)} train/no_change pairs.")
            return records

        no_change = self._find_pairs(self.split, "no_change", 0)
        change = self._find_pairs(self.split, "change", 1)
        print(
            f"Loaded {len(no_change)} {self.split}/no_change and "
            f"{len(change)} {self.split}/change pairs."
        )
        return no_change + change

    def _find_pairs(self, split, class_name, label):
        sat_dir = os.path.join(self.root_dir, split, class_name, "image")
        osm_dir = os.path.join(self.root_dir, split, class_name, "osm")
        if not os.path.isdir(sat_dir) or not os.path.isdir(osm_dir):
            raise FileNotFoundError(f"Missing pair folders: {sat_dir} or {osm_dir}")

        sat_files = {
            os.path.splitext(name)[0]: name
            for name in os.listdir(sat_dir)
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        osm_files = {
            os.path.splitext(name)[0]: name
            for name in os.listdir(osm_dir)
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        records = []
        for stem in sorted(set(sat_files) & set(osm_files)):
            records.append(
                {
                    "osm_path": os.path.join(osm_dir, osm_files[stem]),
                    "sat_path": os.path.join(sat_dir, sat_files[stem]),
                    "label": int(label),
                }
            )
        if not records:
            raise ValueError(f"No paired images in {sat_dir} and {osm_dir}")
        if len(records) != len(sat_files) or len(records) != len(osm_files):
            raise ValueError(f"Unpaired image/OSM files in {sat_dir} and {osm_dir}")
        return records

    def _load_semantic_labels(self, path: str) -> Dict[str, int]:
        label_map: Dict[str, int] = {}
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Semantic label file not found: {path}")

        cluster_ids: Dict[str, int] = {}

        def parse_result(raw_result):
            if isinstance(raw_result, dict):
                return raw_result
            if not isinstance(raw_result, str):
                return {}
            cleaned = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw_result.strip(),
                flags=re.IGNORECASE,
            ).strip()
            try:
                return json.loads(cleaned)
            except Exception:
                return {}

        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except Exception:
                    continue

                if "semantic_label" in entry:
                    key = str(entry["semantic_label"])
                    cluster_ids.setdefault(key, len(cluster_ids))
                    image_path = entry.get("image_path", "")
                    if image_path:
                        base = os.path.basename(image_path)
                        label_map[base] = cluster_ids[key]
                        label_map[os.path.splitext(base)[0]] = cluster_ids[key]
                    continue

                result = parse_result(entry.get("result", "{}"))
                density = str(result.get("density_class", "unknown")).strip().lower() or "unknown"
                style = str(result.get("urban_style", "unknown")).strip().lower() or "unknown"
                geo = str(result.get("geographic_context", "unknown")).strip().lower() or "unknown"
                key = f"{density}_{style}_{geo}"
                cluster_ids.setdefault(key, len(cluster_ids))

                candidates = set()
                for field in ("image", "osm", "id"):
                    if entry.get(field):
                        base = os.path.basename(str(entry[field]))
                        candidates.add(base)
                        candidates.add(os.path.splitext(base)[0])
                for candidate in candidates:
                    label_map[candidate] = cluster_ids[key]

        return label_map

    def _semantic_label_for(self, osm_path, sat_path):
        for path in (sat_path, osm_path):
            base = os.path.basename(path)
            stem = os.path.splitext(base)[0]
            if base in self.semantic_labels:
                return self.semantic_labels[base]
            if stem in self.semantic_labels:
                return self.semantic_labels[stem]
        return -1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        osm_path = record["osm_path"]
        sat_path = record["sat_path"]
        try:
            image_map = Image.open(osm_path).convert("RGB")
            image_sat = Image.open(sat_path).convert("RGB")
        except Exception as exc:
            raise OSError(f"Error loading pair {idx}: OSM={osm_path}, SAT={sat_path}") from exc

        if self.transform:
            image_map = self.transform(image_map)
            image_sat = self.transform(image_sat)

        return {
            "image_map": image_map,
            "image_sat": image_sat,
            "label": torch.tensor(record["label"], dtype=torch.long),
            "semantic_label": torch.tensor(
                self._semantic_label_for(osm_path, sat_path),
                dtype=torch.long,
            ),
            "osm_path": osm_path,
            "sat_path": sat_path,
        }


def build_loader(root_dir, split, batch_size, num_workers, jsonl_path=None, shuffle=None):
    dataset = ChangeMatchDataset(
        root_dir=root_dir,
        split=split,
        image_transform=transform,
        jsonl_path=jsonl_path,
    )
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_train_val_loaders(root_dir, batch_size, num_workers, jsonl_path):
    train_loader = build_loader(root_dir, "train", batch_size, num_workers, jsonl_path, shuffle=True)
    val_loader = build_loader(root_dir, "val", 1, num_workers, jsonl_path, shuffle=False)
    return train_loader, val_loader
