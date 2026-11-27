import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm


FUSION_ALPHA = 0.7


def init_weight(module):
    if isinstance(module, torch.nn.Linear):
        torch.nn.init.xavier_normal_(module.weight)
    elif isinstance(module, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(module.weight)


def normalize_patch_scores(scores, score_min, score_max, eps=1e-8):
    """Normalize patch scores with fixed validation-set extrema."""
    if scores.ndim != 2:
        raise ValueError("patch scores must have shape [batch_size, num_patches]")
    return (scores - score_min) / (score_max - score_min + eps)


def fuse_patch_scores(discriminator_scores, prototype_scores, normalization_stats):
    """Fuse patch maps using validation statistics, then allow spatial max pooling."""
    if discriminator_scores.shape != prototype_scores.shape:
        raise ValueError("discriminator and prototype patch scores must have the same shape")
    disc_normalized = normalize_patch_scores(
        discriminator_scores, normalization_stats["disc_min"], normalization_stats["disc_max"]
    )
    prototype_normalized = normalize_patch_scores(
        prototype_scores, normalization_stats["prototype_min"], normalization_stats["prototype_max"]
    )
    return FUSION_ALPHA * disc_normalized + (1.0 - FUSION_ALPHA) * prototype_normalized


class Discriminator(torch.nn.Module):
    def __init__(self, in_planes=256, hidden=512):
        super().__init__()
        self.body = torch.nn.Sequential()
        self.body.add_module(
            "block1",
            torch.nn.Sequential(
                torch.nn.Linear(in_planes, hidden),
                torch.nn.BatchNorm1d(hidden),
                torch.nn.LeakyReLU(0.2),
            ),
        )
        self.tail = torch.nn.Linear(hidden, 1, bias=False)
        self.apply(init_weight)

    def forward(self, x):
        return self.tail(self.body(x))


class Projection(torch.nn.Module):
    """Three-layer projection used by the pair discriminator."""

    def __init__(self, in_planes=512, out_planes=256, n_layers=3):
        super().__init__()
        current = in_planes
        layers = []
        for layer_index in range(n_layers):
            layers.append(torch.nn.Linear(current, out_planes))
            if layer_index < n_layers - 1:
                layers.append(torch.nn.ReLU())
            current = out_planes
        self.layers = torch.nn.Sequential(*layers)
        self.apply(init_weight)

    def forward(self, x):
        return self.layers(x)


class PrototypeBank(torch.nn.Module):
    """Map-conditioned normal prototypes stored as paired key/value slots.

    A map patch selects a slot using ``key_prototypes``.  The image patch is
    then compared only with the normal ``value_prototypes`` entry from that
    slot, so the image being evaluated cannot influence prototype retrieval.
    """

    def __init__(self, embed_dim=256, num_prototypes=128):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_prototypes = int(num_prototypes)
        self.key_prototypes = torch.nn.Parameter(
            torch.zeros(self.num_prototypes, self.embed_dim),
            requires_grad=False,
        )
        self.value_prototypes = torch.nn.Parameter(
            torch.zeros(self.num_prototypes, self.embed_dim),
            requires_grad=False,
        )
        torch.nn.init.xavier_normal_(self.key_prototypes)
        torch.nn.init.xavier_normal_(self.value_prototypes)
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("format_version", torch.tensor(2, dtype=torch.int64))
        self.register_buffer("active", torch.zeros(self.num_prototypes, dtype=torch.bool))

    def _validate_pairs(self, map_features, image_features):
        if map_features.ndim != 2 or image_features.ndim != 2:
            raise ValueError("map_features and image_features must both have shape [N, D]")
        if map_features.shape[0] != image_features.shape[0]:
            raise ValueError("map_features and image_features must contain the same number of patches")
        if map_features.shape[1] != self.embed_dim or image_features.shape[1] != self.embed_dim:
            raise ValueError(
                f"expected map/image feature dimension {self.embed_dim}, got "
                f"{map_features.shape[1]} and {image_features.shape[1]}"
            )

    def retrieve(self, map_features):
        """Retrieve normal image values using only map patch keys."""
        prototype_indices, retrieved_key_similarity = self.assign_keys(map_features)
        normal_values = self.value_prototypes[prototype_indices]
        return normal_values, prototype_indices, retrieved_key_similarity

    def assign_keys(self, map_features):
        """Assign map patches to prototype slots without consulting image features."""
        if map_features.ndim != 2 or map_features.shape[1] != self.embed_dim:
            raise ValueError(f"map_features must have shape [N, {self.embed_dim}]")
        if not bool(self.initialized.item()):
            raise RuntimeError("PrototypeBank is not initialized with normal map/image pairs")
        key_similarities = F.normalize(map_features, dim=-1) @ F.normalize(
            self.key_prototypes,
            dim=-1,
        ).t()
        if self.active.any():
            key_similarities[:, ~self.active] = -torch.inf
        prototype_indices = key_similarities.argmax(dim=-1)
        retrieved_key_similarity = key_similarities.gather(1, prototype_indices.unsqueeze(1)).squeeze(1)
        return prototype_indices, retrieved_key_similarity

    def forward(self, map_features, image_features):
        """Return current-image similarity to the map-retrieved normal value."""
        self._validate_pairs(map_features, image_features)
        normal_values, _prototype_indices, _key_similarity = self.retrieve(map_features)
        return F.cosine_similarity(image_features, normal_values, dim=-1)

    def anomaly_score(self, map_features, image_features):
        """Return conditional patch anomaly scores in the [0, 1] range."""
        return 0.5 * (1.0 - self.forward(map_features, image_features))

    @torch.no_grad()
    def initialize_from_features(self, map_features, image_features):
        self._validate_pairs(map_features, image_features)
        if map_features.shape[0] == 0:
            return
        map_features = F.normalize(map_features.detach(), dim=-1)
        image_features = F.normalize(image_features.detach(), dim=-1)
        if map_features.shape[0] >= self.num_prototypes:
            indices = torch.randperm(map_features.shape[0], device=map_features.device)[: self.num_prototypes]
        else:
            repeats = math.ceil(self.num_prototypes / map_features.shape[0])
            indices = torch.arange(map_features.shape[0], device=map_features.device).repeat(repeats)[
                : self.num_prototypes
            ]
        self.key_prototypes.copy_(map_features[indices])
        self.value_prototypes.copy_(image_features[indices])
        self.initialized.fill_(True)

    @torch.no_grad()
    def update_key_centers(self, map_features, key_sums, key_counts):
        """Update one-pass map clusters using cumulative sufficient statistics."""
        if map_features.ndim != 2 or map_features.shape[1] != self.embed_dim:
            raise ValueError(f"map_features must have shape [N, {self.embed_dim}]")
        if key_sums.shape != self.key_prototypes.shape or key_counts.shape != (self.num_prototypes, 1):
            raise ValueError("key statistics have incompatible shapes")
        if map_features.shape[0] == 0:
            return
        map_features = F.normalize(map_features.detach(), dim=-1)
        if not bool(self.initialized.item()):
            raise RuntimeError("PrototypeBank keys must be initialized before clustering")

        assignments, _similarity = self.assign_keys(map_features)
        key_sums.index_add_(0, assignments, map_features)
        key_counts.index_add_(
            0,
            assignments,
            torch.ones(map_features.shape[0], 1, device=map_features.device, dtype=map_features.dtype),
        )
        active = key_counts.squeeze(1) > 0
        key_centers = F.normalize(key_sums[active] / key_counts[active], dim=-1)
        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        self.key_prototypes.index_copy_(0, active_indices, key_centers)

    @torch.no_grad()
    def set_value_centers(self, value_sums, value_counts):
        """Finalize normal image values for the already-fixed map key slots."""
        if value_sums.shape != self.value_prototypes.shape or value_counts.shape != (self.num_prototypes, 1):
            raise ValueError("value statistics have incompatible shapes")
        active = value_counts.squeeze(1) > 0
        if not active.any():
            raise RuntimeError("No normal image patches were assigned to the PrototypeBank")
        value_centers = F.normalize(value_sums[active] / value_counts[active], dim=-1)
        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        self.value_prototypes.index_copy_(0, active_indices, value_centers)
        self.active.copy_(active)
        self.initialized.fill_(True)


class Preprocessing(torch.nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, features):
        pooled = [
            F.adaptive_avg_pool1d(feat.reshape(len(feat), 1, -1), self.output_dim).squeeze(1)
            for feat in features
        ]
        return torch.stack(pooled, dim=1)


class Aggregator(torch.nn.Module):
    def __init__(self, target_dim=256):
        super().__init__()
        self.target_dim = target_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features, self.target_dim).reshape(len(features), -1)


class FeatureExtractor(torch.nn.Module):
    def __init__(self, backbone, layers, device):
        super().__init__()
        self.layers = layers
        self.extractor = create_feature_extractor(backbone, return_nodes={layer: layer for layer in layers})
        self.to(device)

    def forward(self, images):
        with torch.no_grad():
            outputs = self.extractor(images)
        return {layer: outputs[layer] for layer in self.layers}


class PatchMaker:
    def __init__(self, patchsize=3, stride=1):
        self.patchsize = patchsize
        self.stride = stride

    def patchify(self, features, return_spatial_info=False):
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(kernel_size=self.patchsize, stride=self.stride, padding=padding)
        unfolded = unfolder(features)
        patch_shape = [
            int((size + 2 * padding - (self.patchsize - 1) - 1) / self.stride + 1)
            for size in features.shape[-2:]
        ]
        unfolded = unfolded.reshape(*features.shape[:2], self.patchsize, self.patchsize, -1)
        unfolded = unfolded.permute(0, 4, 1, 2, 3)
        if return_spatial_info:
            return unfolded, patch_shape
        return unfolded


class DiskCachedEmbeddingDataset(Dataset):
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "metadata.json"), "r", encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        self.num_records = int(self.metadata["num_records"])
        self.num_patches = int(self.metadata["num_patches"])
        self.embed_dim = int(self.metadata["embed_dim"])
        self.dtype = np.dtype(self.metadata.get("dtype", "float32"))
        self.labels = np.load(os.path.join(cache_dir, "labels.npy"), mmap_mode="r")
        self.semantic_labels = np.load(os.path.join(cache_dir, "semantic_labels.npy"), mmap_mode="r")
        paths_path = os.path.join(cache_dir, "paths.json")
        if os.path.exists(paths_path):
            with open(paths_path, "r", encoding="utf-8") as handle:
                self.paths = json.load(handle)
        else:
            self.paths = {"osm_path": [""] * self.num_records, "sat_path": [""] * self.num_records}
        self._features_map = None
        self._features_sat = None

    def _ensure_open(self):
        if self._features_map is not None:
            return
        shape = (self.num_records, self.num_patches, self.embed_dim)
        self._features_map = np.memmap(
            os.path.join(self.cache_dir, "features_map.dat"),
            dtype=self.dtype,
            mode="r",
            shape=shape,
        )
        self._features_sat = np.memmap(
            os.path.join(self.cache_dir, "features_sat.dat"),
            dtype=self.dtype,
            mode="r",
            shape=shape,
        )

    def __len__(self):
        return self.num_records

    def __getitem__(self, idx):
        self._ensure_open()
        return {
            "features_map": torch.from_numpy(np.array(self._features_map[idx], copy=True)),
            "features_sat": torch.from_numpy(np.array(self._features_sat[idx], copy=True)),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "semantic_label": torch.tensor(int(self.semantic_labels[idx]), dtype=torch.long),
            "osm_path": self.paths.get("osm_path", [""] * self.num_records)[idx],
            "sat_path": self.paths.get("sat_path", [""] * self.num_records)[idx],
        }


class ProtoDiscNet(torch.nn.Module):
    """Frozen backbone, pair discriminator, and conditional map-to-image prototype bank."""

    def __init__(
        self,
        device,
        backbone,
        epochs=50,
        use_curriculum=True,
        hard_mining_prob=0.9,
        curriculum_start=0.2,
        curriculum_end=0.9,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.epochs = int(epochs)
        self.use_curriculum = bool(use_curriculum)
        self.hard_mining_prob = float(hard_mining_prob)
        self.curriculum_start = float(curriculum_start)
        self.curriculum_end = float(curriculum_end)
        for name, value in (
            ("hard_mining_prob", self.hard_mining_prob),
            ("curriculum_start", self.curriculum_start),
            ("curriculum_end", self.curriculum_end),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.curriculum_start > self.curriculum_end:
            raise ValueError("curriculum_start must not exceed curriculum_end")
        self.gan_epochs = 1
        self.target_embed_dimension = 256
        self.backbone = backbone.to(self.device)
        self.feature_extractor = FeatureExtractor(self.backbone, ["layer2", "layer3"], self.device)
        self.patch_maker = PatchMaker(patchsize=3, stride=1)
        self.preprocessing = Preprocessing().to(self.device)
        self.aggregator = Aggregator().to(self.device)
        self.pre_projection_fused = Projection(512, 256, 3).to(self.device)
        self.discriminator = Discriminator(256, 512).to(self.device)
        self.prototype_bank = PrototypeBank(256, 128).to(self.device)
        self.normalization_stats = None
        self.proj_opt = torch.optim.AdamW(self.pre_projection_fused.parameters(), lr=1e-4, weight_decay=1e-2)
        self.dsc_opt = torch.optim.AdamW(self.discriminator.parameters(), lr=1e-4, weight_decay=1e-2)

    def _embed_single(self, images):
        self.feature_extractor.eval()
        with torch.no_grad():
            outputs = self.feature_extractor(images)
        features = [outputs[layer] for layer in self.feature_extractor.layers]
        features = [self.patch_maker.patchify(feature, return_spatial_info=True) for feature in features]
        patch_shapes = [item[1] for item in features]
        features = [item[0] for item in features]
        ref_shape = patch_shapes[0]
        for idx in range(1, len(features)):
            current = features[idx]
            patch_shape = patch_shapes[idx]
            current = current.reshape(current.shape[0], patch_shape[0], patch_shape[1], *current.shape[2:])
            current = current.permute(0, -3, -2, -1, 1, 2)
            base_shape = current.shape
            current = current.reshape(-1, *current.shape[-2:])
            current = F.interpolate(
                current.unsqueeze(1),
                size=(ref_shape[0], ref_shape[1]),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            current = current.reshape(*base_shape[:-2], ref_shape[0], ref_shape[1])
            current = current.permute(0, -2, -1, 1, 2, 3)
            features[idx] = current.reshape(len(current), -1, *current.shape[-3:])
        features = [feature.reshape(-1, *feature.shape[-3:]) for feature in features]
        return self.aggregator(self.preprocessing(features))

    def _batch_embeddings(self, batch):
        if "features_map" in batch and "features_sat" in batch:
            feats_map = batch["features_map"].to(self.device, dtype=torch.float32, non_blocking=True)
            feats_sat = batch["features_sat"].to(self.device, dtype=torch.float32, non_blocking=True)
            batch_size = feats_map.shape[0]
            return feats_map.reshape(-1, feats_map.shape[-1]), feats_sat.reshape(-1, feats_sat.shape[-1]), batch_size
        image_map = batch["image_map"].to(self.device, dtype=torch.float32, non_blocking=True)
        image_sat = batch["image_sat"].to(self.device, dtype=torch.float32, non_blocking=True)
        batch_size = image_map.shape[0]
        with torch.no_grad():
            return self._embed_single(image_map), self._embed_single(image_sat), batch_size

    def project_pair_features(self, feats_map, feats_sat):
        return self.pre_projection_fused(torch.cat([feats_map, feats_sat], dim=-1))

    def _normal_patch_features(self, batch):
        feats_map, feats_sat, batch_size = self._batch_embeddings(batch)
        if feats_map.shape != feats_sat.shape:
            raise ValueError("map/image patch features must have identical shapes")
        if batch_size <= 0 or feats_sat.shape[0] % batch_size != 0:
            raise ValueError("flattened patch features must divide evenly by batch size")
        num_patches = feats_sat.shape[0] // batch_size
        labels = batch.get("label")
        if labels is None:
            normal_patch_mask = torch.ones(feats_map.shape[0], device=feats_map.device, dtype=torch.bool)
        else:
            normal_images = labels.to(feats_map.device).view(-1) == 0
            if normal_images.numel() != batch_size:
                raise ValueError("batch labels must contain one label per map/image pair")
            normal_patch_mask = normal_images.repeat_interleave(num_patches)
        return feats_map[normal_patch_mask], feats_sat[normal_patch_mask]

    @torch.no_grad()
    def build_prototype_bank(self, train_loader, chunk_size=8192):
        """Construct the conditional bank once from normal cached training patches."""
        if bool(self.prototype_bank.initialized.item()):
            raise RuntimeError("PrototypeBank has already been constructed")

        key_sums = torch.zeros_like(self.prototype_bank.key_prototypes)
        key_counts = torch.zeros(
            self.prototype_bank.num_prototypes,
            1,
            device=self.device,
            dtype=self.prototype_bank.key_prototypes.dtype,
        )
        initialized = False
        for batch in tqdm(train_loader, desc="Building PT map keys"):
            feats_map, feats_sat = self._normal_patch_features(batch)
            for start in range(0, feats_map.shape[0], chunk_size):
                map_chunk = feats_map[start : start + chunk_size]
                image_chunk = feats_sat[start : start + chunk_size]
                if map_chunk.shape[0] == 0:
                    continue
                if not initialized:
                    self.prototype_bank.initialize_from_features(map_chunk, image_chunk)
                    initialized = True
                self.prototype_bank.update_key_centers(map_chunk, key_sums, key_counts)
        if not initialized:
            raise RuntimeError("Cannot construct PrototypeBank without normal training patches")

        value_sums = torch.zeros_like(self.prototype_bank.value_prototypes)
        value_counts = torch.zeros_like(key_counts)
        for batch in tqdm(train_loader, desc="Building PT image values"):
            feats_map, feats_sat = self._normal_patch_features(batch)
            for start in range(0, feats_map.shape[0], chunk_size):
                map_chunk = feats_map[start : start + chunk_size]
                image_chunk = feats_sat[start : start + chunk_size]
                if map_chunk.shape[0] == 0:
                    continue
                assignments, _similarity = self.prototype_bank.assign_keys(map_chunk)
                image_chunk = F.normalize(image_chunk, dim=-1)
                value_sums.index_add_(0, assignments, image_chunk)
                value_counts.index_add_(
                    0,
                    assignments,
                    torch.ones(
                        image_chunk.shape[0],
                        1,
                        device=image_chunk.device,
                        dtype=image_chunk.dtype,
                    ),
                )
        self.prototype_bank.set_value_centers(value_sums, value_counts)
        active_keys = int((key_counts.squeeze(1) > 0).sum().item())
        active_values = int((value_counts.squeeze(1) > 0).sum().item())
        print(
            f"Built conditional PrototypeBank once: "
            f"active_keys={active_keys}/{self.prototype_bank.num_prototypes}, "
            f"active_values={active_values}/{self.prototype_bank.num_prototypes}"
        )

    def _semantic_roll_indices(self, semantic_labels, batch_size):
        return self._negative_indices(semantic_labels, batch_size, 1.0)

    def _hard_mining_probability(self, epoch):
        if not self.use_curriculum:
            return self.hard_mining_prob
        progress = float(epoch) / max(self.epochs - 1, 1)
        return self.curriculum_start + progress * (self.curriculum_end - self.curriculum_start)

    def _negative_indices(self, semantic_labels, batch_size, hard_mining_prob):
        if batch_size <= 1:
            raise ValueError("negative sampling requires at least two pairs")
        labels = semantic_labels.to(self.device).view(-1)
        if labels.numel() != batch_size:
            raise ValueError("semantic_labels must contain one label per pair")
        indices = torch.empty(batch_size, device=self.device, dtype=torch.long)
        for i in range(batch_size):
            candidates = torch.arange(batch_size, device=self.device)
            candidates = candidates[candidates != i]
            same_group = candidates[labels[candidates] == labels[i]]
            if same_group.numel() and torch.rand((), device=self.device) < hard_mining_prob:
                candidates = same_group
            indices[i] = candidates[torch.randint(candidates.numel(), (), device=self.device)]
        return indices

    def train_model(self, train_loader, val_loader=None, save_root="./model"):
        os.makedirs(save_root, exist_ok=True)
        self.build_prototype_bank(train_loader)
        prototype_auc = self.predict_prototype_auc(val_loader) if val_loader is not None else float("nan")
        if val_loader is not None:
            print(f"Validation prototype: {prototype_auc:.6f}")
        best_auc = 0.0
        for epoch in tqdm(range(self.epochs), desc="Training"):
            hard_mining_prob = self._hard_mining_probability(epoch)
            self.pre_projection_fused.train()
            self.discriminator.train()
            self.prototype_bank.train()
            for _ in range(self.gan_epochs):
                for batch in train_loader:
                    feats_map, feats_sat, batch_size = self._batch_embeddings(batch)
                    num_patches = feats_sat.shape[0] // batch_size
                    if batch_size <= 1:
                        continue
                    semantic_labels = batch.get("semantic_label")
                    true_feats = self.project_pair_features(feats_map, feats_sat)
                    sat_by_image = feats_sat.view(batch_size, num_patches, -1)
                    neg_indices = self._negative_indices(semantic_labels, batch_size, hard_mining_prob)
                    fake_feats = self.project_pair_features(feats_map, sat_by_image[neg_indices].reshape_as(feats_sat))

                    self.dsc_opt.zero_grad(set_to_none=True)
                    self.proj_opt.zero_grad(set_to_none=True)
                    scores = self.discriminator(torch.cat([true_feats, fake_feats], dim=0))
                    true_scores = scores[: true_feats.shape[0]]
                    fake_scores = scores[true_feats.shape[0] :]
                    loss = torch.clamp(-true_scores + 0.5, min=0).mean() + torch.clamp(fake_scores + 0.5, min=0).mean()
                    loss.backward()
                    self.proj_opt.step()
                    self.dsc_opt.step()

            metrics = self.predict_auc(val_loader) if val_loader is not None else {"fusion": 0.0}
            for key, value in metrics.items():
                print(f"epoch({epoch + 1}) Validation {key}: {value:.6f}")
            if metrics.get("fusion", 0.0) >= best_auc:
                best_auc = metrics["fusion"]
                self.save_checkpoint(
                    os.path.join(save_root, "best_model.pth"),
                    epoch + 1,
                    best_auc,
                )
            if (epoch + 1) % 50 == 0:
                self.save_checkpoint(
                    os.path.join(save_root, f"epoch_{epoch + 1}.pth"),
                    epoch + 1,
                    best_auc,
                )

    def predict_auc(self, loader):
        self.pre_projection_fused.eval()
        self.discriminator.eval()
        self.prototype_bank.eval()
        labels_all = []
        disc_scores = []
        proto_scores = []
        disc_patch_maps = []
        proto_patch_maps = []
        with torch.no_grad():
            for batch in loader:
                feats_map, feats_sat, batch_size = self._batch_embeddings(batch)
                projected = self.project_pair_features(feats_map, feats_sat)
                labels = batch["label"].view(-1).detach().cpu().numpy()
                labels_all.extend(labels.tolist())
                disc = torch.sigmoid(self.discriminator(projected)).view(batch_size, -1)
                proto = self.prototype_bank.anomaly_score(feats_map, feats_sat).view(batch_size, -1)
                disc = 1.0 - disc
                disc_scores.extend(disc.max(dim=1).values.cpu().tolist())
                proto_scores.extend(proto.max(dim=1).values.cpu().tolist())
                disc_patch_maps.append(disc.cpu())
                proto_patch_maps.append(proto.cpu())
        labels_np = np.asarray(labels_all, dtype=np.int64)
        disc_np = np.asarray(disc_scores, dtype=np.float64)
        proto_np = np.asarray(proto_scores, dtype=np.float64)
        results = {
            "discriminator": roc_auc_score(labels_np, disc_np),
            "prototype": roc_auc_score(labels_np, proto_np),
        }
        disc_patches = torch.cat(disc_patch_maps)
        proto_patches = torch.cat(proto_patch_maps)
        self.normalization_stats = {
            "disc_min": float(disc_patches.min()),
            "disc_max": float(disc_patches.max()),
            "prototype_min": float(proto_patches.min()),
            "prototype_max": float(proto_patches.max()),
        }
        fused_np = fuse_patch_scores(disc_patches, proto_patches, self.normalization_stats).max(dim=1).values.numpy()
        results["fusion"] = roc_auc_score(labels_np, fused_np)
        return results

    def predict_prototype_auc(self, loader):
        self.prototype_bank.eval()
        labels_all = []
        prototype_scores = []
        with torch.no_grad():
            for batch in loader:
                feats_map, feats_sat, batch_size = self._batch_embeddings(batch)
                labels_all.extend(batch["label"].view(-1).detach().cpu().tolist())
                patch_scores = self.prototype_bank.anomaly_score(feats_map, feats_sat).view(batch_size, -1)
                prototype_scores.extend(patch_scores.max(dim=1).values.cpu().tolist())
        return roc_auc_score(
            np.asarray(labels_all, dtype=np.int64),
            np.asarray(prototype_scores, dtype=np.float64),
        )

    def save_checkpoint(self, path, epoch, best_auc):
        if self.normalization_stats is None:
            raise RuntimeError("Validation normalization statistics are required for a checkpoint")
        state = {
            "epoch": int(epoch),
            "best_auc": float(best_auc),
            "fusion_alpha": FUSION_ALPHA,
            "best_alpha": FUSION_ALPHA,
            "prototype_bank_format": "map_key_image_value",
            "normalization_stats": self.normalization_stats,
            "negative_curriculum": {
                "enabled": self.use_curriculum,
                "hard_mining_prob": self.hard_mining_prob,
                "start": self.curriculum_start,
                "end": self.curriculum_end,
            },
            "model_state_dict": self.state_dict(),
            "projection_optimizer_state_dict": self.proj_opt.state_dict(),
            "optimizer_state_dict": self.dsc_opt.state_dict(),
        }
        torch.save(state, path)
        print(f"Saved checkpoint to {path}")

    def precompute_embeddings(
        self,
        data_loader,
        cache_dir,
        precompute_batch_size=128,
        rebuild=False,
        batch_size=None,
        shuffle=False,
        num_workers=0,
    ):
        metadata_path = os.path.join(cache_dir, "metadata.json")
        if rebuild or not os.path.exists(metadata_path):
            self.write_embedding_cache(data_loader, cache_dir, precompute_batch_size)
        return self.load_embedding_cache(cache_dir, batch_size or getattr(data_loader, "batch_size", 1), shuffle, num_workers)

    def write_embedding_cache(self, data_loader, cache_dir, precompute_batch_size=128):
        os.makedirs(cache_dir, exist_ok=True)
        source = DataLoader(
            data_loader.dataset,
            batch_size=precompute_batch_size,
            shuffle=False,
            num_workers=getattr(data_loader, "num_workers", 0),
            pin_memory=self.device.type == "cuda",
        )
        count = len(data_loader.dataset)
        features_map_mm = None
        features_sat_mm = None
        labels = np.empty(count, dtype=np.int64)
        semantic_labels = np.empty(count, dtype=np.int64)
        paths = {"osm_path": [""] * count, "sat_path": [""] * count}
        offset = 0
        self.feature_extractor.eval()
        with torch.no_grad():
            for batch in tqdm(source, desc=f"Writing cache {cache_dir}"):
                image_map = batch["image_map"].to(self.device, dtype=torch.float32, non_blocking=True)
                image_sat = batch["image_sat"].to(self.device, dtype=torch.float32, non_blocking=True)
                bsz = image_map.shape[0]
                feats_map = self._embed_single(image_map).detach().cpu().reshape(bsz, -1, 256).numpy()
                feats_sat = self._embed_single(image_sat).detach().cpu().reshape(bsz, -1, 256).numpy()
                if features_map_mm is None:
                    shape = (count, feats_map.shape[1], feats_map.shape[2])
                    features_map_mm = np.memmap(os.path.join(cache_dir, "features_map.dat"), dtype=np.float32, mode="w+", shape=shape)
                    features_sat_mm = np.memmap(os.path.join(cache_dir, "features_sat.dat"), dtype=np.float32, mode="w+", shape=shape)
                end = offset + bsz
                features_map_mm[offset:end] = feats_map
                features_sat_mm[offset:end] = feats_sat
                labels[offset:end] = batch["label"].view(-1).cpu().numpy().astype(np.int64)
                semantic_labels[offset:end] = batch["semantic_label"].view(-1).cpu().numpy().astype(np.int64)
                osm_paths = list(batch.get("osm_path", [""] * bsz))
                sat_paths = list(batch.get("sat_path", [""] * bsz))
                for idx in range(bsz):
                    paths["osm_path"][offset + idx] = osm_paths[idx]
                    paths["sat_path"][offset + idx] = sat_paths[idx]
                offset = end
        features_map_mm.flush()
        features_sat_mm.flush()
        num_patches = int(features_map_mm.shape[1])
        if getattr(features_map_mm, "_mmap", None) is not None:
            features_map_mm._mmap.close()
        if getattr(features_sat_mm, "_mmap", None) is not None:
            features_sat_mm._mmap.close()
        np.save(os.path.join(cache_dir, "labels.npy"), labels)
        np.save(os.path.join(cache_dir, "semantic_labels.npy"), semantic_labels)
        with open(os.path.join(cache_dir, "paths.json"), "w", encoding="utf-8") as handle:
            json.dump(paths, handle)
        with open(os.path.join(cache_dir, "metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "num_records": int(count),
                    "num_patches": num_patches,
                    "embed_dim": 256,
                    "dtype": "float32",
                },
                handle,
            )

    def load_embedding_cache(self, cache_dir, batch_size, shuffle=False, num_workers=0):
        return DataLoader(
            DiskCachedEmbeddingDataset(cache_dir),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
        )
