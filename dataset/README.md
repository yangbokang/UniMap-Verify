# MapCheck-Bench

Dataset layout and metadata for the three subsets (`inria`, `whu`, `openmapcd`) used by this repository.

Download `MapCheck-Bench.tar.gz` from [Google Drive](https://drive.google.com/file/d/1tFYZjsWru7xA5_p7p1AZ3Sdd3h9hpATq/view?usp=sharing) and extract with `tar -xzf MapCheck-Bench.tar.gz`.

## Subsets

All patches are `256 x 256` RGB (`image/`, `osm/`) and binary change masks (`mask/`).

| Subset | Train | Val | Test | Total | Descriptors |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `inria` | 17,066 | 2,438 | 4,876 | 24,380 | `inria/jsonl/Inria_qwen3-8b.jsonl` |
| `whu` | 1,680 | 240 | 480 | 2,400 | `whu/jsonl/WHU_qwen3-8b.jsonl` |
| `openmapcd` | 14,249 | 2,031 | 4,032 | 20,312 | `openmapcd/jsonl/OpenMapCD_qwen3-8b.jsonl` |
| **Total** | **32,995** | **4,709** | **9,388** | **47,092** | — |

## Directory Structure

```text
datasets/
├── inria/
│   ├── jsonl/Inria_qwen3-8b.jsonl
│   └── {train,val,test}/{no_change,change}/{image,osm,mask}/
├── whu/
│   ├── jsonl/WHU_qwen3-8b.jsonl
│   └── {train,val,test}/{no_change,change}/{image,osm,mask}/
└── openmapcd/
    ├── jsonl/OpenMapCD_qwen3-8b.jsonl
    ├── padding_manifest.jsonl
    └── {train,val,test}/{no_change,change}/{image,osm,mask}/
```

- `train/no_change/`: aligned positive pairs used for one-class training (`train/change/` is unused during training).
- `val/`, `test/`: balanced `no_change` (`0`) and `change` (`1`) pairs.
- `openmapcd/padding_manifest.jsonl`: logs boundary patches padded on the right/bottom edges to `256 x 256` (edge padding for `image`/`osm`, zero padding for `mask`).

## Semantic Descriptor Format (`*.jsonl`)

Each line maps a patch filename stem (`id`) to a JSON `result` containing `density_class`, `urban_style`, `geographic_context`, and `description`:

```json
{"model": "qwen3-vl-8b", "id": "austin10_110", "result": "{\"density_class\": \"low_density_suburban\", \"urban_style\": \"organic_irregular\", \"geographic_context\": \"coastal_riparian\", \"description\": \"...\"}"}
```

## Upstream Sources & Licenses

Users must comply with the license terms of each upstream source:

- **Inria**: Inria Aerial Image Labeling Benchmark
- **WHU**: WHU Building Dataset
- **OpenMapCD / OpenEarthMap**: OpenMapCD & OpenEarthMap datasets
- **Map tiles**: OpenStreetMap contributors (ODbL)
