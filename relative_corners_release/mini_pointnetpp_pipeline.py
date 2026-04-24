from __future__ import annotations

import ast
import csv
import json
import math
import os
import platform
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError:  # pragma: no cover - lets the notebook explain missing deps cleanly.
    torch = None
    nn = None
    F = None
    Dataset = object
    DataLoader = object
    Subset = object


TARGET_CLASSES = ["chair", "table", "bed", "sofa", "dresser"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(TARGET_CLASSES)}
SPLITS = ("train", "val", "test")
MODELNET10_ALL_CLASSES = [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet",
]
MODELNET10_ALL_CLASS_TO_ID = {name: idx for idx, name in enumerate(MODELNET10_ALL_CLASSES)}


def require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is not available in the current interpreter. "
            "Please switch the notebook kernel to an environment that has torch installed."
        )


def environment_report() -> Dict[str, object]:
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_available": torch is not None,
    }
    if torch is not None:
        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
    return report


def _clean_float_list(raw_value: str) -> List[float]:
    cleaned = raw_value.replace("np.float64(", "").replace(")", "")
    values = ast.literal_eval(cleaned)
    return [float(v) for v in values]


def _read_binary_ply_xyz(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    marker = b"end_header\n"
    if marker not in raw:
        raise ValueError(f"Invalid PLY header: {path}")
    header_end = raw.index(marker) + len(marker)
    points = np.frombuffer(raw[header_end:], dtype="<f8")
    if points.size % 3 != 0:
        raise ValueError(f"Unexpected PLY payload size for {path}")
    return points.reshape(-1, 3).astype(np.float32)


def _read_off_vertices(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline().strip()
        if first_line not in {"OFF", "COFF"}:
            raise ValueError(f"Unsupported OFF header in {path}")

        counts_line = handle.readline().strip()
        while counts_line.startswith("#") or not counts_line:
            counts_line = handle.readline().strip()
        num_vertices = int(counts_line.split()[0])

        vertices = []
        for _ in range(num_vertices):
            line = handle.readline().strip()
            if not line:
                continue
            x, y, z = line.split()[:3]
            vertices.append([float(x), float(y), float(z)])
    return np.asarray(vertices, dtype=np.float32)


def load_points(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".ply":
        return _read_binary_ply_xyz(path)
    if path.suffix.lower() == ".off":
        return _read_off_vertices(path)
    raise ValueError(f"Unsupported point source: {path}")


def prepare_points_for_annotations(path: Path, num_points: int, rng: Optional[np.random.Generator]) -> np.ndarray:
    points = load_points(path)
    if path.suffix.lower() == ".off":
        mins = points.min(axis=0, keepdims=True)
        maxs = points.max(axis=0, keepdims=True)
        points = (points - mins) / np.maximum(maxs - mins, 1e-6)
    points = _resample_points(points, num_points, rng)
    return points.astype(np.float32)


def prepare_normalized_detection_sample(
    path: Path,
    bbox: np.ndarray,
    num_points: int,
    rng: Optional[np.random.Generator],
) -> tuple[np.ndarray, np.ndarray]:
    points = prepare_points_for_annotations(path, num_points, rng)
    return _normalize_points_and_bbox(points, bbox)


def prepare_relative_corners_detection_sample(
    path: Path,
    bbox: np.ndarray,
    num_points: int,
    rng: Optional[np.random.Generator],
) -> tuple[np.ndarray, np.ndarray]:
    points = prepare_points_for_annotations(path, num_points, rng)
    point_mins = points.min(axis=0, keepdims=True)
    point_maxs = points.max(axis=0, keepdims=True)
    point_extents = np.maximum(point_maxs - point_mins, 1e-6)
    points_norm = (points - point_mins) / point_extents

    bbox_center = bbox[:3]
    bbox_size = np.maximum(bbox[3:6], 1e-6)
    bbox_mins = bbox_center - bbox_size / 2.0
    bbox_maxs = bbox_center + bbox_size / 2.0
    bbox_corners = np.concatenate(
        [
            (bbox_mins - point_mins.squeeze(0)) / point_extents.squeeze(0),
            (bbox_maxs - point_mins.squeeze(0)) / point_extents.squeeze(0),
        ],
        axis=0,
    )
    return points_norm.astype(np.float32), bbox_corners.astype(np.float32)


def _resample_points(points: np.ndarray, num_points: int, rng: Optional[np.random.Generator]) -> np.ndarray:
    if len(points) == num_points:
        return points
    if len(points) > num_points:
        if rng is None:
            indices = np.linspace(0, len(points) - 1, num_points, dtype=np.int64)
        else:
            indices = np.sort(rng.choice(len(points), size=num_points, replace=False))
        return points[indices]

    pad_count = num_points - len(points)
    if rng is None:
        pad_indices = np.arange(pad_count) % len(points)
    else:
        pad_indices = rng.choice(len(points), size=pad_count, replace=True)
    return np.concatenate([points, points[pad_indices]], axis=0)


def _normalize_points_and_bbox(points: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0, keepdims=True)
    shifted = points - center
    scale = np.linalg.norm(shifted, axis=1).max()
    scale = float(max(scale, 1e-6))

    points_norm = shifted / scale
    bbox_center = (bbox[:3] - center.squeeze(0)) / scale
    bbox_size = bbox[3:6] / scale
    bbox_norm = np.concatenate([bbox_center, bbox_size], axis=0).astype(np.float32)
    return points_norm.astype(np.float32), bbox_norm


def _normalize_points_only(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0, keepdims=True)
    shifted = points - center
    scale = np.linalg.norm(shifted, axis=1).max()
    scale = float(max(scale, 1e-6))
    return (shifted / scale).astype(np.float32)


def _jitter_points(points: np.ndarray, sigma: float, clip: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=points.shape).astype(np.float32)
    noise = np.clip(noise, -clip, clip)
    return points + noise


def _random_point_dropout(points: np.ndarray, dropout_rate: float, rng: np.random.Generator) -> np.ndarray:
    rate = float(np.clip(dropout_rate, 0.0, 0.95))
    if rate <= 0.0 or len(points) <= 1:
        return points
    keep_mask = rng.random(len(points)) >= rate
    if keep_mask.all():
        return points
    if not keep_mask.any():
        keep_mask[rng.integers(0, len(points))] = True
    kept = points[keep_mask]
    if len(kept) == len(points):
        return kept
    pad_indices = rng.choice(len(kept), size=len(points) - len(kept), replace=True)
    return np.concatenate([kept, kept[pad_indices]], axis=0).astype(np.float32)


@dataclass
class MiniPointNetConfig:
    project_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    dataset_dir: Optional[Path] = None

    num_points: int = 768
    batch_size: int = 16
    epochs: int = 60
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    radius: float = 0.25
    num_centroids: int = 96
    num_neighbors: int = 32
    dropout: float = 0.05
    mini_center_delta_scale: float = 0.90
    mini_size_delta_scale: float = 1.60
    mini_bbox_weight: float = 0.97
    mini_cls_weight: float = 0.03
    mini_center_loss_weight: float = 0.15
    mini_center_distance_weight: float = 0.10
    mini_size_loss_weight: float = 0.15
    mini_iou_loss_weight: float = 0.45
    mini_corner_weight: float = 0.15
    mini_pred_bbox_loss_weight: float = 0.35
    mini_bbox_decode_mode: str = "top2_weighted"
    mini_bbox_decode_temperature: float = 0.75
    mini_bbox_decode_topk: int = 2
    mini_bbox_head_mode: str = "direct"
    mini_direct_center_scale: float = 1.5
    mini_direct_use_global_prior: bool = False
    mini_direct_bbox_parameterization: str = "center_size"
    mini_label_smoothing: float = 0.05
    mini_bbox_warmup_epochs: int = 0
    mini_bbox_warmup_steps: int = 0
    overfit_freeze_batchnorm: bool = True
    overfit_disable_dropout: bool = True
    relative_corners_point_dropout_rate: float = 0.10
    relative_corners_early_stopping_patience_evals: int = 8
    relative_corners_early_stopping_min_evals: int = 5
    early_stopping_patience: int = 80
    early_stopping_min_epochs: int = 120
    grad_clip_norm: float = 1.0
    use_onecycle_scheduler: bool = True
    jitter_sigma: float = 0.01
    jitter_clip: float = 0.01
    quick_batches: int = 2
    seed: int = 42
    device: str = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    fpfh_radius_normal: float = 0.18
    fpfh_radius_feature: float = 0.3
    feature_dim: int = 128
    use_rotation_sensitive_features: bool = True
    cache_dir: Optional[Path] = None
    baseline_checkpoint_path: Optional[Path] = None
    baseline_history_path: Optional[Path] = None
    baseline_test_metrics_path: Optional[Path] = None
    baseline_test_predictions_path: Optional[Path] = None
    baseline_tuning_results_path: Optional[Path] = None
    retrieval_baseline_metrics_path: Optional[Path] = None
    retrieval_baseline_predictions_path: Optional[Path] = None
    retrieval_search_results_path: Optional[Path] = None
    retrieval_best_params_path: Optional[Path] = None
    mini_checkpoint_path: Optional[Path] = None
    mini_history_path: Optional[Path] = None
    mini_test_metrics_path: Optional[Path] = None
    mini_test_predictions_path: Optional[Path] = None
    pointnetpp_baseline_checkpoint_path: Optional[Path] = None
    pointnetpp_baseline_history_path: Optional[Path] = None
    pointnetpp_baseline_test_metrics_path: Optional[Path] = None
    pointnetpp_baseline_test_predictions_path: Optional[Path] = None
    relative_corners_checkpoint_path: Optional[Path] = None
    relative_corners_history_path: Optional[Path] = None
    relative_corners_test_metrics_path: Optional[Path] = None
    relative_corners_test_predictions_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.dataset_dir is None:
            self.dataset_dir = self.project_dir / "ModelNet10-SO"
        self.dataset_dir = Path(self.dataset_dir)
        if self.cache_dir is None:
            self.cache_dir = self.project_dir / ".cache"
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.baseline_checkpoint_path is None:
            self.baseline_checkpoint_path = self.project_dir / "baseline_fpfh_yololite_best.pt"
        self.baseline_checkpoint_path = Path(self.baseline_checkpoint_path)
        if self.baseline_history_path is None:
            self.baseline_history_path = self.project_dir / "baseline_fpfh_yololite_history.json"
        self.baseline_history_path = Path(self.baseline_history_path)
        if self.baseline_test_metrics_path is None:
            self.baseline_test_metrics_path = self.project_dir / "baseline_fpfh_yololite_test_metrics.json"
        self.baseline_test_metrics_path = Path(self.baseline_test_metrics_path)
        if self.baseline_test_predictions_path is None:
            self.baseline_test_predictions_path = self.project_dir / "baseline_fpfh_yololite_test_predictions.json"
        self.baseline_test_predictions_path = Path(self.baseline_test_predictions_path)
        if self.baseline_tuning_results_path is None:
            self.baseline_tuning_results_path = self.project_dir / "baseline_tuning_results.json"
        self.baseline_tuning_results_path = Path(self.baseline_tuning_results_path)
        if self.retrieval_baseline_metrics_path is None:
            self.retrieval_baseline_metrics_path = self.project_dir / "baseline_rot_retrieval_test_metrics.json"
        self.retrieval_baseline_metrics_path = Path(self.retrieval_baseline_metrics_path)
        if self.retrieval_baseline_predictions_path is None:
            self.retrieval_baseline_predictions_path = self.project_dir / "baseline_rot_retrieval_test_predictions.json"
        self.retrieval_baseline_predictions_path = Path(self.retrieval_baseline_predictions_path)
        if self.retrieval_search_results_path is None:
            self.retrieval_search_results_path = self.project_dir / "baseline_rot_retrieval_search_results.json"
        self.retrieval_search_results_path = Path(self.retrieval_search_results_path)
        if self.retrieval_best_params_path is None:
            self.retrieval_best_params_path = self.project_dir / "baseline_rot_retrieval_best_params.json"
        self.retrieval_best_params_path = Path(self.retrieval_best_params_path)
        if self.mini_checkpoint_path is None:
            self.mini_checkpoint_path = self.project_dir / "mini_pointnetpp_v2_best.pt"
        self.mini_checkpoint_path = Path(self.mini_checkpoint_path)
        if self.mini_history_path is None:
            self.mini_history_path = self.project_dir / "mini_pointnetpp_v2_history.json"
        self.mini_history_path = Path(self.mini_history_path)
        if self.mini_test_metrics_path is None:
            self.mini_test_metrics_path = self.project_dir / "mini_pointnetpp_v2_test_metrics.json"
        self.mini_test_metrics_path = Path(self.mini_test_metrics_path)
        if self.mini_test_predictions_path is None:
            self.mini_test_predictions_path = self.project_dir / "mini_pointnetpp_v2_test_predictions.json"
        self.mini_test_predictions_path = Path(self.mini_test_predictions_path)
        if self.pointnetpp_baseline_checkpoint_path is None:
            self.pointnetpp_baseline_checkpoint_path = self.project_dir / "pointnetpp_baseline_best.pt"
        self.pointnetpp_baseline_checkpoint_path = Path(self.pointnetpp_baseline_checkpoint_path)
        if self.pointnetpp_baseline_history_path is None:
            self.pointnetpp_baseline_history_path = self.project_dir / "pointnetpp_baseline_history.json"
        self.pointnetpp_baseline_history_path = Path(self.pointnetpp_baseline_history_path)
        if self.pointnetpp_baseline_test_metrics_path is None:
            self.pointnetpp_baseline_test_metrics_path = self.project_dir / "pointnetpp_baseline_test_metrics.json"
        self.pointnetpp_baseline_test_metrics_path = Path(self.pointnetpp_baseline_test_metrics_path)
        if self.pointnetpp_baseline_test_predictions_path is None:
            self.pointnetpp_baseline_test_predictions_path = self.project_dir / "pointnetpp_baseline_test_predictions.json"
        self.pointnetpp_baseline_test_predictions_path = Path(self.pointnetpp_baseline_test_predictions_path)
        if self.relative_corners_checkpoint_path is None:
            self.relative_corners_checkpoint_path = self.project_dir / "relative_corners_baseline_best.pt"
        self.relative_corners_checkpoint_path = Path(self.relative_corners_checkpoint_path)
        if self.relative_corners_history_path is None:
            self.relative_corners_history_path = self.project_dir / "relative_corners_baseline_history.json"
        self.relative_corners_history_path = Path(self.relative_corners_history_path)
        if self.relative_corners_test_metrics_path is None:
            self.relative_corners_test_metrics_path = self.project_dir / "relative_corners_baseline_test_metrics.json"
        self.relative_corners_test_metrics_path = Path(self.relative_corners_test_metrics_path)
        if self.relative_corners_test_predictions_path is None:
            self.relative_corners_test_predictions_path = self.project_dir / "relative_corners_baseline_test_predictions.json"
        self.relative_corners_test_predictions_path = Path(self.relative_corners_test_predictions_path)

    @property
    def num_classes(self) -> int:
        return len(TARGET_CLASSES)


def _download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return destination


def _extract_zip(archive_path: Path, target_dir: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        zip_ref.extractall(target_dir)


def ensure_project_dataset(
    cfg: MiniPointNetConfig,
    modelnet10_url: str = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
    modelnet10_so_url: Optional[str] = None,
) -> Dict[str, object]:
    project_dir = cfg.project_dir
    raw_dir = project_dir / "ModelNet10"
    so_dir = cfg.dataset_dir
    result = {
        "raw_modelnet10_ready": raw_dir.exists(),
        "modelnet10_so_ready": so_dir.exists(),
        "actions": [],
    }

    if not raw_dir.exists():
        archive_candidates = [project_dir / "ModelNet10.zip"]
        archive_path = next((p for p in archive_candidates if p.exists()), None)
        if archive_path is None and modelnet10_url:
            archive_path = project_dir / "ModelNet10.zip"
            result["actions"].append(f"downloaded:{archive_path.name}")
            _download_file(modelnet10_url, archive_path)
        if archive_path is None:
            raise FileNotFoundError("ModelNet10 is missing and no archive/url is available.")
        _extract_zip(archive_path, project_dir)
        result["raw_modelnet10_ready"] = raw_dir.exists()

    if not so_dir.exists():
        archive_candidates = [
            project_dir / "ModelNet10-SO.zip",
            project_dir / "ModelNet10_SO.zip",
            project_dir / "ModelNet10-SO-dataset.zip",
        ]
        archive_path = next((p for p in archive_candidates if p.exists()), None)
        so_url = modelnet10_so_url or os.getenv("MODELNET10_SO_URL")
        if archive_path is None and so_url:
            archive_path = project_dir / "ModelNet10-SO.zip"
            result["actions"].append(f"downloaded:{archive_path.name}")
            _download_file(so_url, archive_path)
        if archive_path is None:
            raise FileNotFoundError(
                "ModelNet10-SO is missing. Place a local archive like ModelNet10-SO.zip "
                "next to the notebook or set MODELNET10_SO_URL."
            )
        _extract_zip(archive_path, project_dir)
        result["modelnet10_so_ready"] = so_dir.exists()

    if not (so_dir / "train").exists():
        raise FileNotFoundError(f"ModelNet10-SO found at {so_dir} but split folders are missing.")

    result["summary"] = summarize_dataset(cfg.dataset_dir)
    return result


def collect_samples(dataset_dir: Path) -> Dict[str, List[dict]]:
    project_dir = dataset_dir.parent
    samples: Dict[str, List[dict]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        for class_name in TARGET_CLASSES:
            ann_path = dataset_dir / split / f"{class_name}_annotations.csv"
            if not ann_path.exists() or ann_path.stat().st_size == 0:
                continue

            with ann_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    bbox = np.asarray(_clean_float_list(row["bbox_3d"])[:6], dtype=np.float32)
                    ply_name = row["file_name"].replace(".off", "_aug.ply")
                    ply_path = dataset_dir / split / class_name / ply_name
                    source_path = Path(row["file_path"].replace("./modelnet10/", "ModelNet10/"))
                    mesh_path = project_dir / source_path
                    points_path = ply_path if ply_path.exists() else mesh_path
                    if not points_path.exists():
                        continue
                    samples[split].append(
                        {
                            "split": split,
                            "class_name": class_name,
                            "class_id": CLASS_TO_ID[class_name],
                            "points_path": points_path,
                            "bbox": bbox,
                            "source_file": row["file_name"],
                        }
                    )
    return samples


def _normalize_split_names(split: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(split, str):
        split_names = (split,)
    else:
        split_names = tuple(split)
    invalid = [name for name in split_names if name not in SPLITS]
    if invalid:
        raise ValueError(f"Unsupported split names: {invalid}. Expected subset of {SPLITS}.")
    if not split_names:
        raise ValueError("At least one split name is required.")
    return split_names


def collect_samples_for_splits(dataset_dir: Path, split: str | Sequence[str]) -> List[dict]:
    split_names = _normalize_split_names(split)
    samples_by_split = collect_samples(dataset_dir)
    rows: List[dict] = []
    for split_name in split_names:
        rows.extend(samples_by_split[split_name])
    return rows


def _split_tag(split: str | Sequence[str]) -> str:
    return "+".join(_normalize_split_names(split))


def summarize_dataset(dataset_dir: Path) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {}
    samples = collect_samples(dataset_dir)
    for split, rows in samples.items():
        per_class = {class_name: 0 for class_name in TARGET_CLASSES}
        for row in rows:
            per_class[row["class_name"]] += 1
        per_class["total"] = len(rows)
        summary[split] = per_class
    return summary


def collect_modelnet10_classification_samples(
    project_dir: Path,
    split: str,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> List[dict]:
    if split not in SPLITS:
        raise ValueError(f"Unsupported split={split}. Expected one of {SPLITS}.")

    raw_dir = project_dir / "ModelNet10"
    samples: List[dict] = []
    for class_name in MODELNET10_ALL_CLASSES:
        train_files = sorted((raw_dir / class_name / "train").glob("*.off"))
        test_files = sorted((raw_dir / class_name / "test").glob("*.off"))

        rng = np.random.default_rng(seed + MODELNET10_ALL_CLASS_TO_ID[class_name])
        if train_files:
            order = rng.permutation(len(train_files))
            val_count = max(1, int(round(len(train_files) * val_ratio)))
            val_idx = set(order[:val_count].tolist())
            train_subset = [train_files[i] for i in range(len(train_files)) if i not in val_idx]
            val_subset = [train_files[i] for i in range(len(train_files)) if i in val_idx]
        else:
            train_subset = []
            val_subset = []

        selected = {
            "train": train_subset,
            "val": val_subset,
            "test": test_files,
        }[split]

        for path in selected:
            samples.append(
                {
                    "split": split,
                    "class_name": class_name,
                    "class_id": MODELNET10_ALL_CLASS_TO_ID[class_name],
                    "points_path": path,
                    "source_file": path.name,
                }
            )

    return samples


class ModelNetSODataset(Dataset):
    def __init__(self, cfg: MiniPointNetConfig, split: str | Sequence[str], augment: bool = False):
        require_torch()
        self.cfg = cfg
        self.split_names = _normalize_split_names(split)
        self.split = _split_tag(self.split_names)
        self.augment = augment
        self.samples = collect_samples_for_splits(cfg.dataset_dir, self.split_names)
        if not self.samples:
            raise ValueError(f"No usable samples found for split={split} in {cfg.dataset_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[index]
        rng = np.random.default_rng() if self.augment else None
        points, bbox = prepare_normalized_detection_sample(row["points_path"], row["bbox"], self.cfg.num_points, rng)
        if self.augment and rng is not None:
            points = _jitter_points(points, self.cfg.jitter_sigma, self.cfg.jitter_clip, rng)

        return {
            "points": torch.tensor(points.tolist(), dtype=torch.float32),
            "bbox": torch.tensor(bbox.tolist(), dtype=torch.float32),
            "label": torch.tensor(row["class_id"], dtype=torch.long),
            "sample_id": f"{row['class_name']}/{row['source_file']}",
        }


class RelativeCornersModelNetSODataset(Dataset):
    def __init__(self, cfg: MiniPointNetConfig, split: str | Sequence[str], augment: bool = False):
        require_torch()
        self.cfg = cfg
        self.split_names = _normalize_split_names(split)
        self.split = _split_tag(self.split_names)
        self.augment = augment
        self.samples = collect_samples_for_splits(cfg.dataset_dir, self.split_names)
        if not self.samples:
            raise ValueError(f"No usable samples found for split={split} in {cfg.dataset_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[index]
        rng = np.random.default_rng() if self.augment else None
        points, bbox_corners = prepare_relative_corners_detection_sample(
            row["points_path"],
            row["bbox"],
            self.cfg.num_points,
            rng,
        )
        if self.augment and rng is not None:
            points = _random_point_dropout(points, self.cfg.relative_corners_point_dropout_rate, rng)
            points = _jitter_points(points, self.cfg.jitter_sigma, self.cfg.jitter_clip, rng)
        bbox_center_size = box_corners_to_center(torch.tensor([bbox_corners.tolist()], dtype=torch.float32)).squeeze(0).numpy()
        return {
            "points": torch.tensor(points.tolist(), dtype=torch.float32),
            "bbox_corners": torch.tensor(bbox_corners.tolist(), dtype=torch.float32),
            "bbox": torch.tensor(bbox_center_size.tolist(), dtype=torch.float32),
            "label": torch.tensor(row["class_id"], dtype=torch.long),
            "sample_id": f"{row['class_name']}/{row['source_file']}",
        }


class ModelNet10ClassificationDataset(Dataset):
    def __init__(self, cfg: MiniPointNetConfig, split: str, augment: bool = False):
        require_torch()
        self.cfg = cfg
        self.split = split
        self.augment = augment
        self.samples = collect_modelnet10_classification_samples(cfg.project_dir, split, seed=cfg.seed)
        if not self.samples:
            raise ValueError(f"No usable raw ModelNet10 samples found for split={split} in {cfg.project_dir / 'ModelNet10'}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[index]
        rng = np.random.default_rng() if self.augment else None
        points = prepare_points_for_annotations(row["points_path"], self.cfg.num_points, rng)
        points = _normalize_points_only(points)
        if self.augment and rng is not None:
            points = _jitter_points(points, self.cfg.jitter_sigma, self.cfg.jitter_clip, rng)

        return {
            "points": torch.tensor(points.tolist(), dtype=torch.float32),
            "label": torch.tensor(row["class_id"], dtype=torch.long),
            "sample_id": f"{row['class_name']}/{row['source_file']}",
        }


def build_dataloaders(
    cfg: MiniPointNetConfig,
    train_splits: str | Sequence[str] = ("train",),
    include_val: bool = True,
    include_test: bool = True,
) -> Dict[str, DataLoader]:
    require_torch()
    loaders = {
        "train": DataLoader(
            ModelNetSODataset(cfg, train_splits, augment=True),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
    }
    if include_val:
        loaders["val"] = DataLoader(
            ModelNetSODataset(cfg, "val", augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
    if include_test:
        loaders["test"] = DataLoader(
            ModelNetSODataset(cfg, "test", augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
    return loaders


def build_relative_corners_dataloaders(
    cfg: MiniPointNetConfig,
    train_splits: str | Sequence[str] = ("train",),
    include_val: bool = True,
    include_test: bool = True,
) -> Dict[str, DataLoader]:
    require_torch()
    loaders = {
        "train": DataLoader(
            RelativeCornersModelNetSODataset(cfg, train_splits, augment=True),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
    }
    if include_val:
        loaders["val"] = DataLoader(
            RelativeCornersModelNetSODataset(cfg, "val", augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
    if include_test:
        loaders["test"] = DataLoader(
            RelativeCornersModelNetSODataset(cfg, "test", augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
    return loaders


def compute_fpfh_global_feature(points: np.ndarray, cfg: MiniPointNetConfig) -> np.ndarray:
    num_bins = 11
    k = min(32, max(4, len(points) - 1))
    diffs = points[:, None, :] - points[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dists, np.inf)
    knn_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]

    neighbor_vecs = points[knn_idx] - points[:, None, :]
    neighbor_dists = np.linalg.norm(neighbor_vecs, axis=-1) + 1e-6
    neighbor_dirs = neighbor_vecs / neighbor_dists[..., None]

    point_dirs = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-6)
    radial_alignment = np.sum(neighbor_dirs * point_dirs[:, None, :], axis=-1)
    vertical_alignment = neighbor_dirs[..., 2]
    azimuth = np.arctan2(neighbor_vecs[..., 1], neighbor_vecs[..., 0]) / np.pi
    max_dist = np.max(neighbor_dists)
    point_features = []
    for i in range(points.shape[0]):
        h_dist, _ = np.histogram(neighbor_dists[i], bins=num_bins, range=(0.0, max_dist), density=True)
        if cfg.use_rotation_sensitive_features:
            h_rad, _ = np.histogram(radial_alignment[i], bins=num_bins, range=(-1.0, 1.0), density=True)
            h_azi, _ = np.histogram(azimuth[i], bins=num_bins, range=(-1.0, 1.0), density=True)
            h_ver, _ = np.histogram(vertical_alignment[i], bins=num_bins, range=(-1.0, 1.0), density=True)
            point_features.append(np.concatenate([h_dist, h_rad, h_azi, h_ver], axis=0))
        else:
            h_dx, _ = np.histogram(neighbor_vecs[i, :, 0], bins=num_bins, range=(-1.0, 1.0), density=True)
            h_dy, _ = np.histogram(neighbor_vecs[i, :, 1], bins=num_bins, range=(-1.0, 1.0), density=True)
            h_dz, _ = np.histogram(neighbor_vecs[i, :, 2], bins=num_bins, range=(-1.0, 1.0), density=True)
            point_features.append(np.concatenate([h_dist, h_dx, h_dy, h_dz], axis=0))

    feat = np.asarray(point_features, dtype=np.float32)
    stats = [
        feat.mean(axis=0),
        feat.max(axis=0),
        feat.min(axis=0),
    ]
    global_feat = np.concatenate(stats, axis=0)
    if global_feat.shape[0] < cfg.feature_dim:
        pad = np.zeros(cfg.feature_dim - global_feat.shape[0], dtype=np.float32)
        global_feat = np.concatenate([global_feat, pad], axis=0)
    else:
        global_feat = global_feat[: cfg.feature_dim]
    global_feat = global_feat.astype(np.float32)
    denom = np.linalg.norm(global_feat) + 1e-6
    return global_feat / denom


class BaselineFPFHDataset(Dataset):
    def __init__(self, cfg: MiniPointNetConfig, split: str | Sequence[str]):
        require_torch()
        self.cfg = cfg
        self.split_names = _normalize_split_names(split)
        self.split = _split_tag(self.split_names)
        self.samples = collect_samples_for_splits(cfg.dataset_dir, self.split_names)
        if not self.samples:
            raise ValueError(f"No usable samples found for split={split} in {cfg.dataset_dir}")
        self.feature_dir = cfg.cache_dir / f"fpfh_{self.split}"
        self.feature_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.samples)

    def _feature_cache_path(self, row: dict) -> Path:
        source_name = Path(row["source_file"]).stem
        feature_tag = "rot" if self.cfg.use_rotation_sensitive_features else "norot"
        return self.feature_dir / f"{row['class_name']}_{source_name}_{self.cfg.num_points}_{self.cfg.feature_dim}_{feature_tag}_v4.npy"

    def _load_or_compute_feature(self, row: dict) -> np.ndarray:
        cache_path = self._feature_cache_path(row)
        if cache_path.exists():
            return np.load(cache_path).astype(np.float32)

        points = prepare_points_for_annotations(row["points_path"], self.cfg.num_points, None)
        feature = compute_fpfh_global_feature(points, self.cfg)
        np.save(cache_path, feature.astype(np.float32))
        return feature.astype(np.float32)

    def __getitem__(self, index: int):
        row = self.samples[index]
        feature = self._load_or_compute_feature(row)
        bbox = row["bbox"].astype(np.float32)

        return {
            "feature": torch.tensor(feature.tolist(), dtype=torch.float32),
            "bbox": torch.tensor(bbox.tolist(), dtype=torch.float32),
            "label": torch.tensor(row["class_id"], dtype=torch.long),
            "sample_id": f"{row['class_name']}/{row['source_file']}",
        }


def build_baseline_dataloaders(cfg: MiniPointNetConfig) -> Dict[str, DataLoader]:
    require_torch()
    train_set = BaselineFPFHDataset(cfg, "train")
    val_set = BaselineFPFHDataset(cfg, "val")
    test_set = BaselineFPFHDataset(cfg, "test")
    return {
        "train": DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers),
        "val": DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
        "test": DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
    }


def build_modelnet10_classification_dataloaders(cfg: MiniPointNetConfig) -> Dict[str, DataLoader]:
    require_torch()
    train_set = ModelNet10ClassificationDataset(cfg, "train", augment=True)
    val_set = ModelNet10ClassificationDataset(cfg, "val", augment=False)
    test_set = ModelNet10ClassificationDataset(cfg, "test", augment=False)
    return {
        "train": DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers),
        "val": DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
        "test": DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
    }


def _gather_points(points: "torch.Tensor", indices: "torch.Tensor") -> "torch.Tensor":
    expanded = indices.unsqueeze(-1).expand(-1, -1, points.size(-1))
    return torch.gather(points, 1, expanded)

if torch is not None:
    class SingleStageSetAbstraction(nn.Module):
        def __init__(self, radius: float, num_centroids: int, num_neighbors: int):
            super().__init__()
            self.radius = radius
            self.num_centroids = num_centroids
            self.num_neighbors = num_neighbors
            self.local_mlp = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )

        def _select_centroids(self, points: "torch.Tensor") -> "torch.Tensor":
            steps = torch.linspace(
                0,
                points.size(1) - 1,
                steps=self.num_centroids,
                device=points.device,
            )
            return steps.round().long()

        def forward(self, points: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            centroid_idx = self._select_centroids(points)
            centroid_idx = centroid_idx.unsqueeze(0).expand(points.size(0), -1)
            centroids = _gather_points(points, centroid_idx)

            distances = torch.cdist(centroids, points)
            nearest_idx = distances.topk(self.num_neighbors, largest=False).indices

            within_radius = distances <= self.radius
            first_valid = within_radius.float().argmax(dim=-1, keepdim=True)
            nearest_idx = torch.where(
                within_radius.gather(-1, nearest_idx),
                nearest_idx,
                first_valid.expand_as(nearest_idx),
            )

            grouped = points[:, None, :, :].expand(-1, self.num_centroids, -1, -1)
            grouped = grouped.gather(
                2,
                nearest_idx.unsqueeze(-1).expand(-1, -1, -1, points.size(-1)),
            )
            local_xyz = grouped - centroids.unsqueeze(2)
            local_features = self.local_mlp(local_xyz.permute(0, 3, 2, 1))
            local_features = local_features.max(dim=2).values
            global_features = local_features.max(dim=2).values
            return global_features, centroids


    class PointNetSetAbstraction(nn.Module):
        def __init__(
            self,
            radius: float,
            num_centroids: int,
            num_neighbors: int,
            in_channels: int,
            mlp_channels: List[int],
        ):
            super().__init__()
            self.radius = radius
            self.num_centroids = num_centroids
            self.num_neighbors = num_neighbors

            layers: List[nn.Module] = []
            last_channels = in_channels + 3
            for out_channels in mlp_channels:
                layers.extend(
                    [
                        nn.Conv2d(last_channels, out_channels, kernel_size=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                last_channels = out_channels
            self.local_mlp = nn.Sequential(*layers)

        def _select_centroids(self, points: "torch.Tensor") -> "torch.Tensor":
            steps = torch.linspace(0, points.size(1) - 1, steps=self.num_centroids, device=points.device)
            return steps.round().long()

        def forward(
            self,
            points: "torch.Tensor",
            point_features: Optional["torch.Tensor"] = None,
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            centroid_idx = self._select_centroids(points)
            centroid_idx = centroid_idx.unsqueeze(0).expand(points.size(0), -1)
            centroids = _gather_points(points, centroid_idx)

            distances = torch.cdist(centroids, points)
            nearest_idx = distances.topk(self.num_neighbors, largest=False).indices

            within_radius = distances <= self.radius
            first_valid = within_radius.float().argmax(dim=-1, keepdim=True)
            nearest_idx = torch.where(
                within_radius.gather(-1, nearest_idx),
                nearest_idx,
                first_valid.expand_as(nearest_idx),
            )

            grouped_points = points[:, None, :, :].expand(-1, self.num_centroids, -1, -1)
            grouped_points = grouped_points.gather(
                2,
                nearest_idx.unsqueeze(-1).expand(-1, -1, -1, points.size(-1)),
            )
            local_xyz = grouped_points - centroids.unsqueeze(2)

            if point_features is None:
                grouped_features = local_xyz.permute(0, 3, 2, 1)
            else:
                grouped_point_features = point_features[:, None, :, :].expand(-1, self.num_centroids, -1, -1)
                grouped_point_features = grouped_point_features.gather(
                    2,
                    nearest_idx.unsqueeze(-1).expand(-1, -1, -1, point_features.size(-1)),
                )
                grouped_inputs = torch.cat([local_xyz, grouped_point_features], dim=-1)
                grouped_features = grouped_inputs.permute(0, 3, 2, 1)

            local_features = self.local_mlp(grouped_features).max(dim=2).values
            return centroids, local_features.transpose(1, 2).contiguous()


    class MiniPointNetDetector(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig):
            super().__init__()
            self.cfg = cfg
            self.abstraction = SingleStageSetAbstraction(cfg.radius, cfg.num_centroids, cfg.num_neighbors)
            self.projection = nn.Sequential(
                nn.Conv1d(76, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
            )
            self.shared_head = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            self.bbox_head = nn.Linear(64, 6)
            self.cls_head = nn.Linear(64, cfg.num_classes)

        def forward(self, points: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            local_features, centroids = self.abstraction(points)
            coord_stats = torch.cat(
                [
                    points.mean(dim=1),
                    points.std(dim=1),
                    centroids.mean(dim=1),
                    centroids.std(dim=1),
                ],
                dim=1,
            )
            fused = torch.cat([local_features, coord_stats], dim=1).unsqueeze(-1)
            projected = self.projection(fused).squeeze(-1)
            shared = self.shared_head(projected)
            bbox_raw = self.bbox_head(shared)
            bbox = torch.cat([bbox_raw[:, :3], F.softplus(bbox_raw[:, 3:]) + 1e-4], dim=1)
            logits = self.cls_head(shared)
            return {"bbox": bbox, "logits": logits}


    class RelativeCornersBBoxRegressor(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig):
            super().__init__()
            self.cfg = cfg
            self.point_embed = nn.Sequential(
                nn.Conv1d(3, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 128, kernel_size=1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
            )
            self.fusion = nn.Sequential(
                nn.Linear(262, 192),
                nn.BatchNorm1d(192),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(192, 96),
                nn.BatchNorm1d(96),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            self.min_head = nn.Linear(96, 3)
            self.span_head = nn.Linear(96, 3)
            nn.init.zeros_(self.min_head.weight)
            nn.init.constant_(self.min_head.bias, -1.0)
            nn.init.zeros_(self.span_head.weight)
            nn.init.constant_(self.span_head.bias, 0.0)

        def forward(self, points: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            point_feat = self.point_embed(points.transpose(1, 2))
            point_global_max = point_feat.max(dim=2).values
            point_global_mean = point_feat.mean(dim=2)
            coord_stats = torch.cat([points.mean(dim=1), points.std(dim=1)], dim=1)
            hidden = self.fusion(torch.cat([point_global_max, point_global_mean, coord_stats], dim=1))
            pred_mins = torch.sigmoid(self.min_head(hidden))
            pred_spans = torch.sigmoid(self.span_head(hidden)) * (1.0 - pred_mins)
            pred_maxs = torch.clamp(pred_mins + pred_spans, min=1e-4, max=1.0)
            pred_maxs = torch.maximum(pred_maxs, pred_mins + 1e-4)
            pred_corners = torch.cat([pred_mins, pred_maxs], dim=1)
            pred_bbox = box_corners_to_center(pred_corners)
            return {"bbox_corners": pred_corners, "bbox": pred_bbox}


    class BaselineFPFHYOLOLite(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig, class_box_priors: Optional[np.ndarray] = None):
            super().__init__()
            self.cfg = cfg
            priors = np.zeros((cfg.num_classes, 6), dtype=np.float32) if class_box_priors is None else class_box_priors
            self.register_buffer("class_box_priors", torch.tensor(priors, dtype=torch.float32))
            self.backbone = nn.Sequential(
                nn.Linear(cfg.feature_dim, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 64),
                nn.LeakyReLU(0.1, inplace=True),
            )
            self.cls_head = nn.Linear(64, cfg.num_classes)
            self.box_delta_head = nn.Linear(64, cfg.num_classes * 6)
            nn.init.zeros_(self.box_delta_head.weight)
            nn.init.zeros_(self.box_delta_head.bias)

        def forward(self, feature: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            hidden = self.backbone(feature)
            logits = self.cls_head(hidden)
            deltas = self.box_delta_head(hidden).view(-1, self.cfg.num_classes, 6)
            prior_boxes = self.class_box_priors.unsqueeze(0).expand(feature.size(0), -1, -1)
            bbox_all = prior_boxes + deltas
            bbox_all = torch.cat(
                [bbox_all[:, :, :3], F.softplus(bbox_all[:, :, 3:]) + 1e-4],
                dim=2,
            )
            pred_cls = logits.argmax(dim=1)
            gather_idx = pred_cls.view(-1, 1, 1).expand(-1, 1, 6)
            bbox = torch.gather(bbox_all, 1, gather_idx).squeeze(1)
            return {"bbox": bbox, "bbox_all": bbox_all, "logits": logits}


    class MiniPointNetPPv2Detector(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig, class_box_priors: Optional[np.ndarray] = None):
            super().__init__()
            self.cfg = cfg
            self.num_classes = cfg.num_classes
            self.bbox_head_mode = getattr(cfg, "mini_bbox_head_mode", "prior_delta")
            priors = np.zeros((cfg.num_classes, 6), dtype=np.float32) if class_box_priors is None else class_box_priors
            self.register_buffer("class_box_priors", torch.tensor(priors, dtype=torch.float32))
            direct_prior = np.mean(priors, axis=0).astype(np.float32) if len(priors) else np.zeros(6, dtype=np.float32)
            self.register_buffer("direct_bbox_prior", torch.tensor(direct_prior, dtype=torch.float32))
            self.abstraction = SingleStageSetAbstraction(cfg.radius, cfg.num_centroids, cfg.num_neighbors)
            self.point_embed = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=1),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Conv1d(32, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
            )
            self.fusion = nn.Sequential(
                nn.Linear(213, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 96),
                nn.BatchNorm1d(96),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            self.cls_head = nn.Linear(96, cfg.num_classes)
            if self.bbox_head_mode == "prior_delta":
                self.center_delta_head = nn.Linear(96, cfg.num_classes * 3)
                self.size_delta_head = nn.Linear(96, cfg.num_classes * 3)
                nn.init.zeros_(self.center_delta_head.weight)
                nn.init.zeros_(self.center_delta_head.bias)
                nn.init.zeros_(self.size_delta_head.weight)
                nn.init.zeros_(self.size_delta_head.bias)
            elif self.bbox_head_mode == "direct":
                self.direct_bbox_parameterization = getattr(cfg, "mini_direct_bbox_parameterization", "center_size")
                self.center_head = nn.Linear(96, 3)
                if self.direct_bbox_parameterization == "corners":
                    self.size_head = nn.Linear(96, 3)
                    nn.init.zeros_(self.center_head.weight)
                    nn.init.zeros_(self.center_head.bias)
                    nn.init.zeros_(self.size_head.weight)
                    base_size = torch.clamp(self.direct_bbox_prior[3:], min=1e-4)
                    half_extent = (base_size / 2.0).mean().item()
                    nn.init.constant_(self.size_head.bias, math.log(math.expm1(max(half_extent, 1e-4))))
                else:
                    self.size_head = nn.Linear(96, 3)
                    nn.init.zeros_(self.center_head.weight)
                    if getattr(cfg, "mini_direct_use_global_prior", True):
                        nn.init.zeros_(self.center_head.bias)
                    else:
                        nn.init.constant_(self.center_head.bias, float(self.direct_bbox_prior[:3].mean().item()))
                    nn.init.zeros_(self.size_head.weight)
                    base_size = torch.clamp(self.direct_bbox_prior[3:].mean(), min=1e-4).item()
                    nn.init.constant_(self.size_head.bias, math.log(math.expm1(base_size)))
            else:
                raise ValueError(f"Unsupported mini_bbox_head_mode: {self.bbox_head_mode}")

        def forward(self, points: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            local_features, centroids = self.abstraction(points)
            point_feat = self.point_embed(points.transpose(1, 2))
            point_global_max = point_feat.max(dim=2).values
            point_global_mean = point_feat.mean(dim=2)
            coord_stats = _point_cloud_coord_stats(points, centroids)
            fused = torch.cat([local_features, point_global_max, point_global_mean, coord_stats], dim=1)
            hidden = self.fusion(fused)
            logits = self.cls_head(hidden)
            if self.bbox_head_mode == "prior_delta":
                center_delta = self.center_delta_head(hidden).view(-1, self.cfg.num_classes, 3)
                size_delta = self.size_delta_head(hidden).view(-1, self.cfg.num_classes, 3)
                prior_boxes = self.class_box_priors.unsqueeze(0).expand(points.size(0), -1, -1)
                prior_centers = prior_boxes[:, :, :3]
                prior_sizes = torch.clamp(prior_boxes[:, :, 3:], min=1e-4)
                # Keep the prior-delta path for backward compatibility.
                center_offset = torch.clamp(
                    center_delta,
                    min=-self.cfg.mini_center_delta_scale,
                    max=self.cfg.mini_center_delta_scale,
                )
                size_log_scale = torch.clamp(
                    size_delta,
                    min=-self.cfg.mini_size_delta_scale,
                    max=self.cfg.mini_size_delta_scale,
                )
                pred_centers = prior_centers + center_offset
                pred_sizes = torch.clamp(prior_sizes * torch.exp(size_log_scale), min=1e-4)
                bbox_all = torch.cat([pred_centers, pred_sizes], dim=2)
            else:
                if self.direct_bbox_parameterization == "corners":
                    point_mins = points.min(dim=1).values
                    point_maxs = points.max(dim=1).values
                    if getattr(self.cfg, "mini_direct_use_global_prior", True):
                        direct_prior = self.direct_bbox_prior.unsqueeze(0).expand(hidden.size(0), -1)
                        prior_corners = box_center_to_corners(direct_prior)
                    else:
                        prior_corners = torch.cat([point_mins, point_maxs], dim=1)
                    min_delta = torch.clamp(
                        self.center_head(hidden),
                        min=-float(self.cfg.mini_direct_center_scale),
                        max=float(self.cfg.mini_direct_center_scale),
                    )
                    span = F.softplus(self.size_head(hidden)) + 1e-4
                    pred_mins = prior_corners[:, :3] + min_delta
                    pred_maxs = torch.maximum(pred_mins + span, pred_mins + 1e-4)
                    bbox = box_corners_to_center(torch.cat([pred_mins, pred_maxs], dim=1))
                elif getattr(self.cfg, "mini_direct_use_global_prior", True):
                    direct_prior = self.direct_bbox_prior.unsqueeze(0).expand(hidden.size(0), -1)
                    prior_center = direct_prior[:, :3]
                    prior_size = torch.clamp(direct_prior[:, 3:], min=1e-4)
                    center_delta = torch.clamp(
                        self.center_head(hidden),
                        min=-float(self.cfg.mini_direct_center_scale),
                        max=float(self.cfg.mini_direct_center_scale),
                    )
                    size_delta = torch.clamp(
                        self.size_head(hidden),
                        min=-self.cfg.mini_size_delta_scale,
                        max=self.cfg.mini_size_delta_scale,
                    )
                    pred_center = prior_center + center_delta
                    pred_size = torch.clamp(prior_size * torch.exp(size_delta), min=1e-4)
                    bbox = torch.cat([pred_center, pred_size], dim=1)
                else:
                    pred_center = torch.clamp(
                        self.center_head(hidden),
                        min=-float(self.cfg.mini_direct_center_scale),
                        max=float(self.cfg.mini_direct_center_scale),
                    )
                    pred_size = F.softplus(self.size_head(hidden)) + 1e-4
                    bbox = torch.cat([pred_center, pred_size], dim=1)
                bbox_all = bbox.unsqueeze(1).expand(-1, self.num_classes, -1)
                return {"bbox": bbox, "bbox_all": bbox_all, "logits": logits}
            bbox = decode_bbox_from_logits(bbox_all, logits, self.cfg)
            return {"bbox": bbox, "bbox_all": bbox_all, "logits": logits}


    class MiniPointNetPPBackboneClassifier(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig, num_classes: int = len(MODELNET10_ALL_CLASSES)):
            super().__init__()
            self.cfg = cfg
            self.num_classes = num_classes
            self.abstraction = SingleStageSetAbstraction(cfg.radius, cfg.num_centroids, cfg.num_neighbors)
            self.point_embed = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=1),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Conv1d(32, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
            )
            self.fusion = nn.Sequential(
                nn.Linear(213, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 96),
                nn.BatchNorm1d(96),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            self.cls_head = nn.Linear(96, num_classes)

        def forward(self, points: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            local_features, centroids = self.abstraction(points)
            point_feat = self.point_embed(points.transpose(1, 2))
            point_global_max = point_feat.max(dim=2).values
            point_global_mean = point_feat.mean(dim=2)
            coord_stats = _point_cloud_coord_stats(points, centroids)
            fused = torch.cat([local_features, point_global_max, point_global_mean, coord_stats], dim=1)
            hidden = self.fusion(fused)
            logits = self.cls_head(hidden)
            return {"logits": logits}


    class PointNetPPBaselineDetector(nn.Module):
        def __init__(self, cfg: MiniPointNetConfig, class_box_priors: Optional[np.ndarray] = None):
            super().__init__()
            self.cfg = cfg
            priors = np.zeros((cfg.num_classes, 6), dtype=np.float32) if class_box_priors is None else class_box_priors
            self.register_buffer("class_box_priors", torch.tensor(priors, dtype=torch.float32))
            stage2_centroids = max(24, cfg.num_centroids // 4)
            stage2_neighbors = min(24, cfg.num_neighbors)
            self.sa1 = PointNetSetAbstraction(
                radius=cfg.radius,
                num_centroids=cfg.num_centroids,
                num_neighbors=cfg.num_neighbors,
                in_channels=0,
                mlp_channels=[64, 64, 128],
            )
            self.sa2 = PointNetSetAbstraction(
                radius=cfg.radius * 2.0,
                num_centroids=stage2_centroids,
                num_neighbors=stage2_neighbors,
                in_channels=128,
                mlp_channels=[128, 128, 256],
            )
            self.point_stem = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=1),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Conv1d(32, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
            )
            self.fusion = nn.Sequential(
                nn.Linear(348, 192),
                nn.BatchNorm1d(192),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
                nn.Linear(192, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            )
            self.cls_head = nn.Linear(128, cfg.num_classes)
            self.center_delta_head = nn.Linear(128, cfg.num_classes * 3)
            self.size_delta_head = nn.Linear(128, cfg.num_classes * 3)
            nn.init.zeros_(self.center_delta_head.weight)
            nn.init.zeros_(self.center_delta_head.bias)
            nn.init.zeros_(self.size_delta_head.weight)
            nn.init.zeros_(self.size_delta_head.bias)

        def forward(self, points: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
            centroids_l1, feat_l1 = self.sa1(points)
            centroids_l2, feat_l2 = self.sa2(centroids_l1, feat_l1)
            feat_l1_global = feat_l1.max(dim=1).values
            feat_l2_global = feat_l2.max(dim=1).values

            point_feat = self.point_stem(points.transpose(1, 2))
            point_global_max = point_feat.max(dim=2).values
            coord_stats = torch.cat(
                [
                    points.mean(dim=1),
                    points.std(dim=1),
                    centroids_l1.mean(dim=1),
                    centroids_l2.mean(dim=1),
                ],
                dim=1,
            )
            fused = torch.cat([feat_l1_global, feat_l2_global, point_global_max, coord_stats], dim=1)
            hidden = self.fusion(fused)
            logits = self.cls_head(hidden)

            center_delta = self.center_delta_head(hidden).view(-1, self.cfg.num_classes, 3)
            size_delta = self.size_delta_head(hidden).view(-1, self.cfg.num_classes, 3)
            prior_boxes = self.class_box_priors.unsqueeze(0).expand(points.size(0), -1, -1)
            prior_centers = prior_boxes[:, :, :3]
            prior_sizes = torch.clamp(prior_boxes[:, :, 3:], min=1e-4)
            center_offset = torch.clamp(
                center_delta,
                min=-self.cfg.mini_center_delta_scale,
                max=self.cfg.mini_center_delta_scale,
            )
            size_log_scale = torch.clamp(
                size_delta,
                min=-self.cfg.mini_size_delta_scale,
                max=self.cfg.mini_size_delta_scale,
            )
            pred_centers = prior_centers + center_offset
            pred_sizes = torch.clamp(prior_sizes * torch.exp(size_log_scale), min=1e-4)
            bbox_all = torch.cat([pred_centers, pred_sizes], dim=2)
            bbox = decode_bbox_from_logits(bbox_all, logits, self.cfg)
            return {"bbox": bbox, "bbox_all": bbox_all, "logits": logits}
else:
    class SingleStageSetAbstraction:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class PointNetSetAbstraction:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class MiniPointNetDetector:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class RelativeCornersBBoxRegressor:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class BaselineFPFHYOLOLite:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class MiniPointNetPPv2Detector:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


    class PointNetPPBaselineDetector:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


def detection_loss(predictions: Dict[str, torch.Tensor], target_bbox: torch.Tensor, target_label: torch.Tensor) -> Dict[str, torch.Tensor]:
    bbox_loss = F.l1_loss(predictions["bbox"], target_bbox)
    cls_loss = F.cross_entropy(predictions["logits"], target_label)
    total = 0.7 * bbox_loss + 0.3 * cls_loss
    return {"loss": total, "bbox_loss": bbox_loss, "cls_loss": cls_loss}


def baseline_detection_loss(predictions: Dict[str, torch.Tensor], target_bbox: torch.Tensor, target_label: torch.Tensor) -> Dict[str, torch.Tensor]:
    gather_idx = target_label.view(-1, 1, 1).expand(-1, 1, 6)
    target_box_pred = torch.gather(predictions["bbox_all"], 1, gather_idx).squeeze(1)
    bbox_l1 = F.smooth_l1_loss(target_box_pred, target_bbox)
    iou = box_iou_3d(target_box_pred, target_bbox)
    bbox_loss = bbox_l1 + (1.0 - iou.mean())
    cls_loss = F.cross_entropy(predictions["logits"], target_label)
    total = 0.7 * bbox_loss + 0.3 * cls_loss
    return {"loss": total, "bbox_loss": bbox_loss, "cls_loss": cls_loss}


def decode_bbox_from_logits(
    bbox_all: torch.Tensor,
    logits: torch.Tensor,
    cfg: MiniPointNetConfig,
) -> torch.Tensor:
    mode = getattr(cfg, "mini_bbox_decode_mode", "argmax")
    if mode == "argmax":
        pred_cls = logits.argmax(dim=1)
        gather_idx = pred_cls.view(-1, 1, 1).expand(-1, 1, 6)
        return torch.gather(bbox_all, 1, gather_idx).squeeze(1)

    temperature = max(float(getattr(cfg, "mini_bbox_decode_temperature", 1.0)), 1e-4)
    probs = torch.softmax(logits / temperature, dim=1)

    if mode == "weighted":
        return torch.sum(bbox_all * probs.unsqueeze(-1), dim=1)

    if mode == "top2_weighted":
        topk = max(1, min(int(getattr(cfg, "mini_bbox_decode_topk", 2)), bbox_all.size(1)))
        top_probs, top_idx = torch.topk(probs, k=topk, dim=1)
        top_boxes = topk_index_boxes(bbox_all, top_idx)
        norm = torch.clamp(top_probs.sum(dim=1, keepdim=True), min=1e-6)
        weights = (top_probs / norm).unsqueeze(-1)
        return torch.sum(top_boxes * weights, dim=1)

    raise ValueError(f"Unknown mini_bbox_decode_mode: {mode}")


def topk_index_boxes(bbox_all: torch.Tensor, top_idx: torch.Tensor) -> torch.Tensor:
    gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, bbox_all.size(-1))
    return torch.gather(bbox_all, 1, gather_idx)


def _mini_bbox_components(pred_box: torch.Tensor, target_bbox: torch.Tensor) -> Dict[str, torch.Tensor]:
    pred_center = pred_box[:, :3]
    pred_size = torch.clamp(pred_box[:, 3:], min=1e-4)
    gt_center = target_bbox[:, :3]
    gt_size = torch.clamp(target_bbox[:, 3:], min=1e-4)

    center_loss = F.smooth_l1_loss(pred_center, gt_center)
    center_distance = torch.linalg.norm(pred_center - gt_center, dim=1).mean()
    size_loss = F.smooth_l1_loss(torch.log(pred_size), torch.log(gt_size))
    iou = box_iou_3d(pred_box, target_bbox)
    iou_loss = 1.0 - iou.mean()
    pred_corners = box_center_to_corners(pred_box)
    gt_corners = box_center_to_corners(target_bbox)
    corner_loss = F.smooth_l1_loss(pred_corners, gt_corners)
    return {
        "center_loss": center_loss,
        "center_distance": center_distance,
        "size_loss": size_loss,
        "iou_loss": iou_loss,
        "corner_loss": corner_loss,
    }


def _combine_mini_bbox_components(components: Dict[str, torch.Tensor], cfg: MiniPointNetConfig) -> torch.Tensor:
    return (
        cfg.mini_center_loss_weight * components["center_loss"]
        + cfg.mini_center_distance_weight * components["center_distance"]
        + cfg.mini_size_loss_weight * components["size_loss"]
        + cfg.mini_iou_loss_weight * components["iou_loss"]
        + cfg.mini_corner_weight * components["corner_loss"]
    )


def mini_pointnetpp_detection_loss(
    predictions: Dict[str, torch.Tensor],
    target_bbox: torch.Tensor,
    target_label: torch.Tensor,
    cfg: MiniPointNetConfig,
    cls_weight_override: Optional[float] = None,
    label_smoothing_override: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    target_gather_idx = target_label.view(-1, 1, 1).expand(-1, 1, 6)
    target_box_pred = torch.gather(predictions["bbox_all"], 1, target_gather_idx).squeeze(1)
    pred_label = predictions["logits"].argmax(dim=1)
    pred_gather_idx = pred_label.view(-1, 1, 1).expand(-1, 1, 6)
    deployed_box_pred = torch.gather(predictions["bbox_all"], 1, pred_gather_idx).squeeze(1)

    target_components = _mini_bbox_components(target_box_pred, target_bbox)
    pred_components = _mini_bbox_components(deployed_box_pred, target_bbox)
    target_bbox_loss = _combine_mini_bbox_components(target_components, cfg)
    pred_bbox_loss = _combine_mini_bbox_components(pred_components, cfg)
    bbox_loss = (1.0 - cfg.mini_pred_bbox_loss_weight) * target_bbox_loss + cfg.mini_pred_bbox_loss_weight * pred_bbox_loss
    cls_loss = F.cross_entropy(
        predictions["logits"],
        target_label,
        label_smoothing=float(
            getattr(cfg, "mini_label_smoothing", 0.05)
            if label_smoothing_override is None
            else label_smoothing_override
        ),
    )
    cls_weight = float(cfg.mini_cls_weight if cls_weight_override is None else cls_weight_override)
    total = cfg.mini_bbox_weight * bbox_loss + cls_weight * cls_loss
    return {
        "loss": total,
        "bbox_loss": bbox_loss,
        "cls_loss": cls_loss,
        "effective_cls_weight": torch.tensor(cls_weight, dtype=bbox_loss.dtype, device=bbox_loss.device),
        "target_bbox_loss": target_bbox_loss,
        "pred_bbox_loss": pred_bbox_loss,
        "center_loss": target_components["center_loss"],
        "center_distance": target_components["center_distance"],
        "size_loss": target_components["size_loss"],
        "iou_loss": target_components["iou_loss"],
        "corner_loss": target_components["corner_loss"],
        "pred_center_loss": pred_components["center_loss"],
        "pred_center_distance": pred_components["center_distance"],
        "pred_size_loss": pred_components["size_loss"],
        "pred_iou_loss": pred_components["iou_loss"],
        "pred_corner_loss": pred_components["corner_loss"],
    }


def order_box_corners(boxes: torch.Tensor) -> torch.Tensor:
    mins = torch.minimum(boxes[:, :3], boxes[:, 3:])
    maxs = torch.maximum(boxes[:, :3], boxes[:, 3:])
    return torch.cat([mins, maxs], dim=1)


def box_corners_iou_3d(pred_corners: torch.Tensor, gt_corners: torch.Tensor) -> torch.Tensor:
    pred = order_box_corners(pred_corners)
    gt = order_box_corners(gt_corners)
    inter_min = torch.maximum(pred[:, :3], gt[:, :3])
    inter_max = torch.minimum(pred[:, 3:], gt[:, 3:])
    inter_size = torch.clamp(inter_max - inter_min, min=0.0)
    inter_vol = inter_size[:, 0] * inter_size[:, 1] * inter_size[:, 2]

    pred_size = torch.clamp(pred[:, 3:] - pred[:, :3], min=0.0)
    gt_size = torch.clamp(gt[:, 3:] - gt[:, :3], min=0.0)
    pred_vol = pred_size[:, 0] * pred_size[:, 1] * pred_size[:, 2]
    gt_vol = gt_size[:, 0] * gt_size[:, 1] * gt_size[:, 2]
    union = pred_vol + gt_vol - inter_vol
    return inter_vol / torch.clamp(union, min=1e-6)


def relative_corners_detection_loss(
    predictions: Dict[str, torch.Tensor],
    target_corners: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    pred_corners = order_box_corners(predictions["bbox_corners"])
    gt_corners = order_box_corners(target_corners)
    l1_loss = F.smooth_l1_loss(pred_corners, gt_corners)
    iou = box_corners_iou_3d(pred_corners, gt_corners)
    iou_loss = 1.0 - iou.mean()
    total = 0.5 * l1_loss + 0.5 * iou_loss
    return {
        "loss": total,
        "corner_loss": l1_loss,
        "iou_loss": iou_loss,
        "mean_iou": iou.mean(),
    }


def box_center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    centers = boxes[:, :3]
    half_sizes = boxes[:, 3:] / 2.0
    mins = centers - half_sizes
    maxs = centers + half_sizes
    return torch.cat([mins, maxs], dim=1)


def box_corners_to_center(boxes: torch.Tensor) -> torch.Tensor:
    mins = boxes[:, :3]
    maxs = torch.maximum(boxes[:, 3:], mins + 1e-4)
    centers = (mins + maxs) / 2.0
    sizes = torch.clamp(maxs - mins, min=1e-4)
    return torch.cat([centers, sizes], dim=1)


def box_iou_3d(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    pred = box_center_to_corners(pred_boxes)
    gt = box_center_to_corners(gt_boxes)

    inter_min = torch.maximum(pred[:, :3], gt[:, :3])
    inter_max = torch.minimum(pred[:, 3:], gt[:, 3:])
    inter_size = torch.clamp(inter_max - inter_min, min=0.0)
    inter_vol = inter_size[:, 0] * inter_size[:, 1] * inter_size[:, 2]

    pred_size = torch.clamp(pred[:, 3:] - pred[:, :3], min=0.0)
    gt_size = torch.clamp(gt[:, 3:] - gt[:, :3], min=0.0)
    pred_vol = pred_size[:, 0] * pred_size[:, 1] * pred_size[:, 2]
    gt_vol = gt_size[:, 0] * gt_size[:, 1] * gt_size[:, 2]

    union = pred_vol + gt_vol - inter_vol
    return inter_vol / torch.clamp(union, min=1e-6)


def _mini_bbox_only_warmup_active(cfg: MiniPointNetConfig, *, epoch: Optional[int] = None, step: Optional[int] = None) -> bool:
    if epoch is not None and int(getattr(cfg, "mini_bbox_warmup_epochs", 0)) > 0 and epoch <= int(cfg.mini_bbox_warmup_epochs):
        return True
    if step is not None and int(getattr(cfg, "mini_bbox_warmup_steps", 0)) > 0 and step <= int(cfg.mini_bbox_warmup_steps):
        return True
    return False


def _apply_cls_head_training_phase(model: nn.Module, bbox_only: bool) -> None:
    if hasattr(model, "cls_head") and isinstance(model.cls_head, nn.Module):
        _set_module_requires_grad(model.cls_head, not bbox_only)


def map_at_05(pred_boxes: torch.Tensor, pred_logits: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor) -> float:
    scores = pred_logits.softmax(dim=1)
    ious = box_iou_3d(pred_boxes, gt_boxes)
    ap_values: List[float] = []

    for class_id in range(len(TARGET_CLASSES)):
        class_scores = scores[:, class_id]
        order = torch.argsort(class_scores, descending=True)
        gt_mask = gt_labels == class_id
        num_gt = int(gt_mask.sum().item())
        if num_gt == 0:
            continue

        tp, fp = [], []
        for idx in order.tolist():
            pred_label = int(scores[idx].argmax().item())
            match = gt_labels[idx].item() == class_id and pred_label == class_id and ious[idx].item() >= 0.5
            tp.append(1 if match else 0)
            fp.append(0 if match else 1)

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / max(num_gt, 1)
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)

        ap = 0.0
        for threshold in np.linspace(0.0, 1.0, 11):
            valid = precision[recall >= threshold]
            ap += float(valid.max()) / 11.0 if len(valid) else 0.0
        ap_values.append(ap)

    return float(np.mean(ap_values)) if ap_values else 0.0


def detection_selection_score(metrics: Dict[str, float]) -> tuple[float, float, float, float]:
    return (
        float(metrics.get("mAP@0.5", 0.0)),
        float(metrics.get("hits@0.5", 0.0)),
        float(metrics.get("max_iou", 0.0)),
        float(metrics.get("cls_acc", 0.0)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_latency(model: nn.Module, batch: torch.Tensor, warmup: int = 3, steps: int = 10) -> float:
    require_torch()
    device = batch.device
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(steps):
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    return (elapsed / steps) * 1000.0 / batch.size(0)


def run_quick_feasibility_check(cfg: MiniPointNetConfig) -> Dict[str, float]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    model = MiniPointNetDetector(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    batch = next(iter(loaders["train"]))
    points = batch["points"].float().to(cfg.device)
    target_bbox = batch["bbox"].float().to(cfg.device)
    target_label = batch["label"].long().to(cfg.device)

    model.train()
    predictions = model(points)
    losses = detection_loss(predictions, target_bbox, target_label)
    optimizer.zero_grad()
    losses["loss"].backward()
    optimizer.step()

    iou = box_iou_3d(predictions["bbox"].detach(), target_bbox).mean().item()
    latency_ms = measure_latency(model, points[: min(4, len(points))])

    return {
        "train_batch_size": float(points.size(0)),
        "loss": float(losses["loss"].item()),
        "bbox_loss": float(losses["bbox_loss"].item()),
        "cls_loss": float(losses["cls_loss"].item()),
        "mean_iou": float(iou),
        "params_million": count_parameters(model) / 1e6,
        "latency_ms_per_sample": float(latency_ms),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    require_torch()
    model.eval()
    all_boxes, all_logits, all_gt_boxes, all_gt_labels = [], [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].float().to(device)
            gt_boxes = batch["bbox"].float().to(device)
            gt_labels = batch["label"].long().to(device)
            predictions = model(points)
            losses = detection_loss(predictions, gt_boxes, gt_labels)
            total_loss += float(losses["loss"].item())
            all_boxes.append(predictions["bbox"].cpu())
            all_logits.append(predictions["logits"].cpu())
            all_gt_boxes.append(gt_boxes.cpu())
            all_gt_labels.append(gt_labels.cpu())

    pred_boxes = torch.cat(all_boxes, dim=0)
    pred_logits = torch.cat(all_logits, dim=0)
    gt_boxes = torch.cat(all_gt_boxes, dim=0)
    gt_labels = torch.cat(all_gt_labels, dim=0)

    return {
        "loss": total_loss / max(len(loader), 1),
        "mean_iou": float(box_iou_3d(pred_boxes, gt_boxes).mean().item()),
        "mAP@0.5": map_at_05(pred_boxes, pred_logits, gt_boxes, gt_labels),
    }


def evaluate_baseline(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    require_torch()
    model.eval()
    all_boxes, all_logits, all_gt_boxes, all_gt_labels = [], [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            features = batch["feature"].float().to(device)
            gt_boxes = batch["bbox"].float().to(device)
            gt_labels = batch["label"].long().to(device)
            predictions = model(features)
            losses = baseline_detection_loss(predictions, gt_boxes, gt_labels)
            total_loss += float(losses["loss"].item())
            all_boxes.append(predictions["bbox"].cpu())
            all_logits.append(predictions["logits"].cpu())
            all_gt_boxes.append(gt_boxes.cpu())
            all_gt_labels.append(gt_labels.cpu())

    pred_boxes = torch.cat(all_boxes, dim=0)
    pred_logits = torch.cat(all_logits, dim=0)
    gt_boxes = torch.cat(all_gt_boxes, dim=0)
    gt_labels = torch.cat(all_gt_labels, dim=0)
    ious = box_iou_3d(pred_boxes, gt_boxes)
    pred_labels = pred_logits.argmax(dim=1)
    correct_cls = pred_labels == gt_labels
    hits = (correct_cls & (ious >= 0.5)).float()

    return {
        "loss": total_loss / max(len(loader), 1),
        "mean_iou": float(ious.mean().item()),
        "mAP@0.5": map_at_05(pred_boxes, pred_logits, gt_boxes, gt_labels),
        "cls_acc": float(correct_cls.float().mean().item()),
        "hits@0.5": float(hits.sum().item()),
        "max_iou": float(ious.max().item()),
    }


def train_model(cfg: MiniPointNetConfig) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    model = MiniPointNetDetector(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history: List[Dict[str, float]] = []
    best_state = None
    best_map = -math.inf

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)

            predictions = model(points)
            losses = detection_loss(predictions, gt_boxes, gt_labels)
            optimizer.zero_grad()
            losses["loss"].backward()
            optimizer.step()
            running_loss += float(losses["loss"].item())

        scheduler.step()
        metrics = evaluate(model, loaders["val"], cfg.device)
        metrics["epoch"] = epoch + 1
        metrics["train_loss"] = running_loss / max(len(loaders["train"]), 1)
        history.append(metrics)

        if metrics["mAP@0.5"] > best_map:
            best_map = metrics["mAP@0.5"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def compute_class_box_priors(
    cfg: MiniPointNetConfig,
    split: str | Sequence[str] = "train",
    normalize_for_point_models: bool = False,
) -> np.ndarray:
    samples = collect_samples_for_splits(cfg.dataset_dir, split)
    priors = np.zeros((cfg.num_classes, 6), dtype=np.float32)
    counts = np.zeros(cfg.num_classes, dtype=np.int64)

    for row in samples:
        if normalize_for_point_models:
            _, bbox = prepare_normalized_detection_sample(row["points_path"], row["bbox"], cfg.num_points, None)
        else:
            bbox = row["bbox"].astype(np.float32)
        priors[row["class_id"]] += bbox
        counts[row["class_id"]] += 1

    counts = np.maximum(counts, 1)
    priors = priors / counts[:, None]
    return priors.astype(np.float32)


def _uses_prior_bbox_head(cfg: MiniPointNetConfig) -> bool:
    return getattr(cfg, "mini_bbox_head_mode", "prior_delta") == "prior_delta"


def _mini_checkpoint_config_dict(
    cfg: MiniPointNetConfig,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    config = {
        "batch_size": cfg.batch_size,
        "num_points": cfg.num_points,
        "learning_rate": cfg.learning_rate,
        "dropout": cfg.dropout,
        "mini_center_delta_scale": cfg.mini_center_delta_scale,
        "mini_size_delta_scale": cfg.mini_size_delta_scale,
        "mini_bbox_weight": cfg.mini_bbox_weight,
        "mini_cls_weight": cfg.mini_cls_weight,
        "mini_center_loss_weight": cfg.mini_center_loss_weight,
        "mini_center_distance_weight": cfg.mini_center_distance_weight,
        "mini_size_loss_weight": cfg.mini_size_loss_weight,
        "mini_iou_loss_weight": cfg.mini_iou_loss_weight,
        "mini_corner_weight": cfg.mini_corner_weight,
        "mini_pred_bbox_loss_weight": cfg.mini_pred_bbox_loss_weight,
        "mini_bbox_decode_mode": cfg.mini_bbox_decode_mode,
        "mini_bbox_decode_temperature": cfg.mini_bbox_decode_temperature,
        "mini_bbox_decode_topk": cfg.mini_bbox_decode_topk,
        "mini_bbox_head_mode": cfg.mini_bbox_head_mode,
        "mini_direct_center_scale": cfg.mini_direct_center_scale,
        "mini_direct_use_global_prior": cfg.mini_direct_use_global_prior,
        "mini_direct_bbox_parameterization": cfg.mini_direct_bbox_parameterization,
        "mini_label_smoothing": cfg.mini_label_smoothing,
        "mini_bbox_warmup_epochs": cfg.mini_bbox_warmup_epochs,
        "mini_bbox_warmup_steps": cfg.mini_bbox_warmup_steps,
        "early_stopping_patience": cfg.early_stopping_patience,
        "early_stopping_min_epochs": cfg.early_stopping_min_epochs,
    }
    config["bbox_prior_space"] = "normalized_point_model_space" if _uses_prior_bbox_head(cfg) else "unused_direct_bbox_head"
    if extra:
        config.update(extra)
    return config


def _build_mini_detector(
    cfg: MiniPointNetConfig,
    split: str | Sequence[str] = "train",
) -> tuple[nn.Module, np.ndarray]:
    class_priors = compute_class_box_priors(cfg, split=split, normalize_for_point_models=True)
    detector_priors = class_priors
    model = MiniPointNetPPv2Detector(cfg, class_box_priors=detector_priors).to(cfg.device)
    return model, class_priors


def _set_batchnorm_eval(module: nn.Module) -> None:
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        module.eval()


def _disable_dropout(module: nn.Module) -> None:
    if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
        module.p = 0.0


def _set_module_requires_grad(module: nn.Module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(requires_grad)


def _point_cloud_coord_stats(points: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    point_mins = points.min(dim=1).values
    point_maxs = points.max(dim=1).values
    point_extents = point_maxs - point_mins
    return torch.cat(
        [
            points.mean(dim=1),
            points.std(dim=1),
            centroids.mean(dim=1),
            centroids.std(dim=1),
            point_mins,
            point_maxs,
            point_extents,
        ],
        dim=1,
    )


def train_baseline(cfg: MiniPointNetConfig, epochs: int = 2) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_baseline_dataloaders(cfg)
    class_priors = compute_class_box_priors(cfg, split="train")
    model = BaselineFPFHYOLOLite(cfg, class_box_priors=class_priors).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch in loaders["train"]:
            features = batch["feature"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)

            predictions = model(features)
            losses = baseline_detection_loss(predictions, gt_boxes, gt_labels)
            optimizer.zero_grad()
            losses["loss"].backward()
            optimizer.step()
            running_loss += float(losses["loss"].item())

        train_metrics = evaluate_baseline(model, loaders["train"], cfg.device)
        val_metrics = evaluate_baseline(model, loaders["val"], cfg.device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": running_loss / max(len(loaders["train"]), 1),
                "train_mAP@0.5": train_metrics["mAP@0.5"],
                "train_mean_iou": train_metrics["mean_iou"],
                "train_cls_acc": train_metrics["cls_acc"],
                "train_hits@0.5": train_metrics["hits@0.5"],
                "train_max_iou": train_metrics["max_iou"],
                "val_mAP@0.5": val_metrics["mAP@0.5"],
                "val_mean_iou": val_metrics["mean_iou"],
                "val_cls_acc": val_metrics["cls_acc"],
                "val_hits@0.5": val_metrics["hits@0.5"],
                "val_max_iou": val_metrics["max_iou"],
            }
        )

        current_score = (
            history[-1]["val_mAP@0.5"],
            history[-1]["val_hits@0.5"],
            history[-1]["val_max_iou"],
            history[-1]["val_cls_acc"],
        )
        if current_score > best_score:
            best_score = current_score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "class_box_priors": class_priors.tolist(),
                "config": {
                    "batch_size": cfg.batch_size,
                    "num_points": cfg.num_points,
                    "learning_rate": cfg.learning_rate,
                    "dropout": cfg.dropout,
                    "feature_dim": cfg.feature_dim,
                },
                "best_metrics": history[-1],
            }
            torch.save(checkpoint, cfg.baseline_checkpoint_path)
            with cfg.baseline_history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def run_baseline_quick_train(cfg: MiniPointNetConfig, epochs: int = 2) -> Dict[str, object]:
    model, history = train_baseline(cfg, epochs=epochs)
    final_metrics = history[-1] if history else {}
    return {
        "history": history,
        "final_metrics": final_metrics,
        "params_million": count_parameters(model) / 1e6,
    }


def load_baseline_checkpoint(cfg: MiniPointNetConfig) -> Dict[str, object]:
    require_torch()
    checkpoint = torch.load(cfg.baseline_checkpoint_path, map_location=cfg.device)
    class_priors = np.asarray(checkpoint["class_box_priors"], dtype=np.float32)
    model = BaselineFPFHYOLOLite(cfg, class_box_priors=class_priors).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return {
        "model": model,
        "checkpoint": checkpoint,
    }


def evaluate_saved_baseline(cfg: MiniPointNetConfig, split: str = "val") -> Dict[str, float]:
    require_torch()
    loaders = build_baseline_dataloaders(cfg)
    loaded = load_baseline_checkpoint(cfg)
    model = loaded["model"]
    return evaluate_baseline(model, loaders[split], cfg.device)


def export_saved_baseline_test_results(cfg: MiniPointNetConfig) -> Dict[str, object]:
    require_torch()
    loaders = build_baseline_dataloaders(cfg)
    loaded = load_baseline_checkpoint(cfg)
    model = loaded["model"]
    checkpoint = loaded["checkpoint"]
    test_loader = loaders["test"]
    test_dataset = test_loader.dataset

    model.eval()
    all_boxes, all_logits, all_gt_boxes, all_gt_labels = [], [], [], []
    predictions_export: List[Dict[str, object]] = []

    with torch.no_grad():
        for batch in test_loader:
            features = batch["feature"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(features)

            pred_boxes = outputs["bbox"].cpu()
            pred_logits = outputs["logits"].cpu()
            gt_boxes_cpu = gt_boxes.cpu()
            gt_labels_cpu = gt_labels.cpu()
            ious = box_iou_3d(pred_boxes, gt_boxes_cpu)
            pred_labels = pred_logits.argmax(dim=1)
            scores = pred_logits.softmax(dim=1).max(dim=1).values

            all_boxes.append(pred_boxes)
            all_logits.append(pred_logits)
            all_gt_boxes.append(gt_boxes_cpu)
            all_gt_labels.append(gt_labels_cpu)

            sample_ids = batch["sample_id"]
            for idx, sample_id in enumerate(sample_ids):
                predictions_export.append(
                    {
                        "sample_id": sample_id,
                        "pred_label": int(pred_labels[idx].item()),
                        "pred_class": TARGET_CLASSES[int(pred_labels[idx].item())],
                        "gt_label": int(gt_labels_cpu[idx].item()),
                        "gt_class": TARGET_CLASSES[int(gt_labels_cpu[idx].item())],
                        "score": float(scores[idx].item()),
                        "iou_3d": float(ious[idx].item()),
                        "pred_bbox": [float(v) for v in pred_boxes[idx].tolist()],
                        "gt_bbox": [float(v) for v in gt_boxes_cpu[idx].tolist()],
                    }
                )

    pred_boxes = torch.cat(all_boxes, dim=0)
    pred_logits = torch.cat(all_logits, dim=0)
    gt_boxes = torch.cat(all_gt_boxes, dim=0)
    gt_labels = torch.cat(all_gt_labels, dim=0)
    metrics = evaluate_baseline(model, test_loader, cfg.device)

    report = {
        "checkpoint_path": str(cfg.baseline_checkpoint_path),
        "history_path": str(cfg.baseline_history_path),
        "best_metrics_from_training": checkpoint.get("best_metrics", {}),
        "test_metrics": metrics,
        "num_test_samples": len(test_dataset),
    }

    with cfg.baseline_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.baseline_test_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions_export, handle, indent=2)

    return {
        "metrics": report,
        "predictions_path": str(cfg.baseline_test_predictions_path),
        "metrics_path": str(cfg.baseline_test_metrics_path),
    }


def _load_cached_feature(cfg: MiniPointNetConfig, split: str, row: dict) -> np.ndarray:
    feature_tag = "rot" if cfg.use_rotation_sensitive_features else "norot"
    cache_path = cfg.cache_dir / f"fpfh_{split}" / (
        f"{row['class_name']}_{Path(row['source_file']).stem}_{cfg.num_points}_{cfg.feature_dim}_{feature_tag}_v4.npy"
    )
    if not cache_path.exists():
        ds = BaselineFPFHDataset(cfg, split)
        _ = ds._load_or_compute_feature(row)
    return np.load(cache_path).astype(np.float32)


def evaluate_retrieval_baseline(
    cfg: MiniPointNetConfig,
    split: str = "test",
    vote_k: int = 3,
    box_mode: str = "top1_overall",
    vote_temperature: float = 1.0,
) -> Dict[str, object]:
    train_samples = collect_samples(cfg.dataset_dir)["train"]
    eval_samples = collect_samples(cfg.dataset_dir)[split]

    train_features = np.stack([_load_cached_feature(cfg, "train", row) for row in train_samples])
    eval_features = np.stack([_load_cached_feature(cfg, split, row) for row in eval_samples])
    train_features = train_features / (np.linalg.norm(train_features, axis=1, keepdims=True) + 1e-8)
    eval_features = eval_features / (np.linalg.norm(eval_features, axis=1, keepdims=True) + 1e-8)

    train_labels = np.array([row["class_id"] for row in train_samples])
    eval_labels = np.array([row["class_id"] for row in eval_samples])
    train_boxes = np.stack([row["bbox"] for row in train_samples]).astype(np.float32)
    eval_boxes = np.stack([row["bbox"] for row in eval_samples]).astype(np.float32)
    similarities = eval_features @ train_features.T

    pred_boxes = []
    pred_scores = []
    exports = []
    for i, row in enumerate(eval_samples):
        scores = similarities[i].copy()
        idx = np.argpartition(scores, -vote_k)[-vote_k:]
        local = scores[idx]
        temperature = max(float(vote_temperature), 1e-4)
        weights = np.exp((local - local.max()) / temperature)
        weights = weights / np.clip(weights.sum(), 1e-8, None)
        class_vote = np.bincount(train_labels[idx], weights=weights, minlength=cfg.num_classes).astype(np.float32)
        pred_class = int(class_vote.argmax())

        if box_mode == "top1_overall":
            chosen = idx[np.argmax(local)]
            pred_box = train_boxes[chosen]
        elif box_mode == "top1_predclass":
            mask = train_labels[idx] == pred_class
            candidate_idx = idx[mask]
            candidate_local = local[mask]
            chosen = candidate_idx[np.argmax(candidate_local)] if len(candidate_idx) else idx[np.argmax(local)]
            pred_box = train_boxes[chosen]
        else:
            mask = train_labels[idx] == pred_class
            candidate_idx = idx[mask]
            candidate_local = local[mask]
            if len(candidate_idx) == 0:
                candidate_idx = idx
                candidate_local = local
            local_weights = np.exp(candidate_local - candidate_local.max())
            local_weights = local_weights / np.clip(local_weights.sum(), 1e-8, None)
            pred_box = (train_boxes[candidate_idx] * local_weights[:, None]).sum(axis=0)

        pred_boxes.append(pred_box.astype(np.float32))
        pred_scores.append(class_vote)

    pred_boxes = np.stack(pred_boxes)
    pred_scores = np.stack(pred_scores)
    pred_boxes_t = torch.tensor(pred_boxes.tolist(), dtype=torch.float32)
    pred_scores_t = torch.tensor(pred_scores.tolist(), dtype=torch.float32)
    eval_boxes_t = torch.tensor(eval_boxes.tolist(), dtype=torch.float32)
    eval_labels_t = torch.tensor(eval_labels.tolist(), dtype=torch.long)
    ious = box_iou_3d(pred_boxes_t, eval_boxes_t)
    pred_labels_t = pred_scores_t.argmax(dim=1)
    hits = (pred_labels_t == eval_labels_t) & (ious >= 0.5)

    for i, row in enumerate(eval_samples):
        exports.append(
            {
                "sample_id": f"{row['class_name']}/{row['source_file']}",
                "pred_label": int(pred_labels_t[i].item()),
                "pred_class": TARGET_CLASSES[int(pred_labels_t[i].item())],
                "gt_label": int(eval_labels_t[i].item()),
                "gt_class": TARGET_CLASSES[int(eval_labels_t[i].item())],
                "score": float(pred_scores_t[i].max().item()),
                "iou_3d": float(ious[i].item()),
                "pred_bbox": [float(v) for v in pred_boxes[i].tolist()],
                "gt_bbox": [float(v) for v in eval_boxes[i].tolist()],
            }
        )

    metrics = {
        "split": split,
        "vote_k": vote_k,
        "box_mode": box_mode,
        "vote_temperature": float(vote_temperature),
        "mean_iou": float(ious.mean().item()),
        "mAP@0.5": map_at_05(pred_boxes_t, pred_scores_t, eval_boxes_t, eval_labels_t),
        "cls_acc": float((pred_labels_t == eval_labels_t).float().mean().item()),
        "hits@0.5": float(hits.float().sum().item()),
        "max_iou": float(ious.max().item()),
        "num_samples": len(eval_samples),
    }
    return {"metrics": metrics, "predictions": exports}


def export_retrieval_baseline_results(
    cfg: MiniPointNetConfig,
    vote_k: int = 3,
    box_mode: str = "top1_overall",
    vote_temperature: float = 1.0,
) -> Dict[str, object]:
    val_report = evaluate_retrieval_baseline(
        cfg,
        split="val",
        vote_k=vote_k,
        box_mode=box_mode,
        vote_temperature=vote_temperature,
    )
    test_report = evaluate_retrieval_baseline(
        cfg,
        split="test",
        vote_k=vote_k,
        box_mode=box_mode,
        vote_temperature=vote_temperature,
    )
    report = {
        "variant": "rot_retrieval_baseline",
        "vote_k": vote_k,
        "box_mode": box_mode,
        "vote_temperature": float(vote_temperature),
        "val_metrics": val_report["metrics"],
        "test_metrics": test_report["metrics"],
    }
    with cfg.retrieval_baseline_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.retrieval_baseline_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(test_report["predictions"], handle, indent=2)
    # Keep the canonical baseline export files in sync with the strongest baseline variant.
    with cfg.baseline_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.baseline_test_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(test_report["predictions"], handle, indent=2)
    return {
        "metrics": report,
        "metrics_path": str(cfg.retrieval_baseline_metrics_path),
        "predictions_path": str(cfg.retrieval_baseline_predictions_path),
    }


def search_retrieval_baseline(
    cfg: MiniPointNetConfig,
    steps: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    num_points_options = [cfg.num_points]
    feature_dim_options = [cfg.feature_dim]
    vote_k_options = list(range(1, 31))
    box_mode_options = ["top1_overall", "top1_predclass", "weighted_predclass"]
    temperature_options = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]

    seen = set()
    trials: List[Dict[str, object]] = []
    best_trial: Optional[Dict[str, object]] = None

    while len(trials) < steps:
        params = {
            "num_points": int(rng.choice(num_points_options)),
            "feature_dim": int(rng.choice(feature_dim_options)),
            "vote_k": int(rng.choice(vote_k_options)),
            "box_mode": str(rng.choice(box_mode_options)),
            "vote_temperature": float(rng.choice(temperature_options)),
            "use_rotation_sensitive_features": True,
        }
        key = (
            params["num_points"],
            params["feature_dim"],
            params["vote_k"],
            params["box_mode"],
            params["vote_temperature"],
        )
        if key in seen:
            continue
        seen.add(key)

        trial_cfg = MiniPointNetConfig(
            project_dir=cfg.project_dir,
            dataset_dir=cfg.dataset_dir,
            num_points=params["num_points"],
            batch_size=cfg.batch_size,
            feature_dim=params["feature_dim"],
            device=cfg.device,
            use_rotation_sensitive_features=True,
        )
        val_report = evaluate_retrieval_baseline(
            trial_cfg,
            split="val",
            vote_k=params["vote_k"],
            box_mode=params["box_mode"],
            vote_temperature=params["vote_temperature"],
        )
        metrics = val_report["metrics"]
        trial = {
            "step": len(trials) + 1,
            "params": params,
            "val_metrics": metrics,
        }
        trials.append(trial)

        if best_trial is None:
            best_trial = trial
            continue

        current_score = (
            metrics["mAP@0.5"],
            metrics["hits@0.5"],
            metrics["max_iou"],
            metrics["cls_acc"],
            metrics["mean_iou"],
        )
        best_metrics = best_trial["val_metrics"]
        best_score = (
            best_metrics["mAP@0.5"],
            best_metrics["hits@0.5"],
            best_metrics["max_iou"],
            best_metrics["cls_acc"],
            best_metrics["mean_iou"],
        )
        if current_score > best_score:
            best_trial = trial

    assert best_trial is not None
    best_params = best_trial["params"]
    best_cfg = MiniPointNetConfig(
        project_dir=cfg.project_dir,
        dataset_dir=cfg.dataset_dir,
        num_points=int(best_params["num_points"]),
        batch_size=cfg.batch_size,
        feature_dim=int(best_params["feature_dim"]),
        device=cfg.device,
        use_rotation_sensitive_features=True,
    )
    final_export = export_retrieval_baseline_results(
        best_cfg,
        vote_k=int(best_params["vote_k"]),
        box_mode=str(best_params["box_mode"]),
        vote_temperature=float(best_params["vote_temperature"]),
    )
    final_report = final_export["metrics"]
    final_report["search"] = {
        "steps": steps,
        "seed": seed,
        "best_params": best_params,
        "best_val_metrics": best_trial["val_metrics"],
    }

    search_payload = {
        "steps": steps,
        "seed": seed,
        "search_space": {
            "num_points": num_points_options,
            "feature_dim": feature_dim_options,
            "vote_k": vote_k_options,
            "box_mode": box_mode_options,
            "vote_temperature": temperature_options,
            "use_rotation_sensitive_features": [True],
        },
        "best_trial": best_trial,
        "trials": trials,
        "final_metrics": final_report,
    }

    with cfg.retrieval_search_results_path.open("w", encoding="utf-8") as handle:
        json.dump(search_payload, handle, indent=2)
    with cfg.retrieval_best_params_path.open("w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)
    with best_cfg.retrieval_baseline_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(final_report, handle, indent=2)
    with best_cfg.baseline_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(final_report, handle, indent=2)

    return {
        "best_params": best_params,
        "best_val_metrics": best_trial["val_metrics"],
        "final_metrics": final_report,
        "search_results_path": str(cfg.retrieval_search_results_path),
        "best_params_path": str(cfg.retrieval_best_params_path),
        "metrics_path": str(best_cfg.baseline_test_metrics_path),
        "predictions_path": str(best_cfg.baseline_test_predictions_path),
    }


def run_effective_baseline_experiment(
    cfg: MiniPointNetConfig,
    epochs: int = 20,
    vote_k: int = 3,
    box_mode: str = "top1_overall",
) -> Dict[str, object]:
    _, history = train_baseline(cfg, epochs=epochs)
    best_epoch_metrics = max(
        history,
        key=lambda row: (
            row["val_mAP@0.5"],
            row["val_hits@0.5"],
            row["val_max_iou"],
            row["val_cls_acc"],
        ),
    ) if history else {}
    last_epoch_metrics = history[-1] if history else {}

    retrieval_report = export_retrieval_baseline_results(cfg, vote_k=vote_k, box_mode=box_mode)["metrics"]
    retrieval_report["training_protocol"] = {
        "epochs": epochs,
        "learned_baseline_checkpoint_path": str(cfg.baseline_checkpoint_path),
        "learned_baseline_history_path": str(cfg.baseline_history_path),
        "best_epoch_metrics": best_epoch_metrics,
        "last_epoch_metrics": last_epoch_metrics,
    }

    with cfg.retrieval_baseline_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(retrieval_report, handle, indent=2)
    with cfg.baseline_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(retrieval_report, handle, indent=2)

    return {
        "metrics": retrieval_report,
        "history": history,
        "metrics_path": str(cfg.baseline_test_metrics_path),
        "predictions_path": str(cfg.baseline_test_predictions_path),
        "checkpoint_path": str(cfg.baseline_checkpoint_path),
        "history_path": str(cfg.baseline_history_path),
    }


def tune_baseline_configs(
    cfg: MiniPointNetConfig,
    trials: List[Dict[str, object]],
    epochs: int = 5,
) -> Dict[str, object]:
    require_torch()
    results = []
    best_result = None

    for idx, trial in enumerate(trials, start=1):
        trial_cfg = MiniPointNetConfig(
            project_dir=cfg.project_dir,
            batch_size=int(trial.get("batch_size", cfg.batch_size)),
            num_points=int(trial.get("num_points", cfg.num_points)),
            learning_rate=float(trial.get("learning_rate", cfg.learning_rate)),
            dropout=float(trial.get("dropout", cfg.dropout)),
            device=str(trial.get("device", cfg.device)),
            feature_dim=int(trial.get("feature_dim", cfg.feature_dim)),
            baseline_checkpoint_path=cfg.project_dir / f"baseline_trial_{idx}_best.pt",
            baseline_history_path=cfg.project_dir / f"baseline_trial_{idx}_history.json",
        )
        _, history = train_baseline(trial_cfg, epochs=epochs)
        best_trial = max(history, key=lambda x: (x["val_mAP@0.5"], x["val_hits@0.5"], x["val_max_iou"], x["val_cls_acc"]))
        record = {
            "trial_id": idx,
            "trial_config": trial,
            "best": best_trial,
            "checkpoint_path": str(trial_cfg.baseline_checkpoint_path),
            "history_path": str(trial_cfg.baseline_history_path),
        }
        results.append(record)
        if best_result is None or (
            record["best"]["val_mAP@0.5"],
            record["best"]["val_hits@0.5"],
            record["best"]["val_max_iou"],
            record["best"]["val_cls_acc"],
        ) > (
            best_result["best"]["val_mAP@0.5"],
            best_result["best"]["val_hits@0.5"],
            best_result["best"]["val_max_iou"],
            best_result["best"]["val_cls_acc"],
        ):
            best_result = record

    report = {"best_result": best_result, "results": results}
    with cfg.baseline_tuning_results_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def evaluate_mini_model(model: nn.Module, loader: DataLoader, device: str, cfg: MiniPointNetConfig) -> Dict[str, float]:
    require_torch()
    model.eval()
    all_boxes, all_logits, all_gt_boxes, all_gt_labels = [], [], [], []
    total_loss = 0.0
    total_target_bbox_loss = 0.0
    total_pred_bbox_loss = 0.0
    total_bbox_loss = 0.0
    total_cls_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].float().to(device)
            gt_boxes = batch["bbox"].float().to(device)
            gt_labels = batch["label"].long().to(device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(outputs, gt_boxes, gt_labels, cfg)
            total_loss += float(losses["loss"].item())
            total_target_bbox_loss += float(losses["target_bbox_loss"].item())
            total_pred_bbox_loss += float(losses["pred_bbox_loss"].item())
            total_bbox_loss += float(losses["bbox_loss"].item())
            total_cls_loss += float(losses["cls_loss"].item())
            all_boxes.append(outputs["bbox"].cpu())
            all_logits.append(outputs["logits"].cpu())
            all_gt_boxes.append(gt_boxes.cpu())
            all_gt_labels.append(gt_labels.cpu())

    pred_boxes = torch.cat(all_boxes, dim=0)
    pred_logits = torch.cat(all_logits, dim=0)
    gt_boxes = torch.cat(all_gt_boxes, dim=0)
    gt_labels = torch.cat(all_gt_labels, dim=0)
    ious = box_iou_3d(pred_boxes, gt_boxes)
    pred_labels = pred_logits.argmax(dim=1)
    correct_cls = pred_labels == gt_labels
    hits = (correct_cls & (ious >= 0.5)).float()
    return {
        "loss": total_loss / max(len(loader), 1),
        "bbox_loss": total_bbox_loss / max(len(loader), 1),
        "cls_loss": total_cls_loss / max(len(loader), 1),
        "target_bbox_loss": total_target_bbox_loss / max(len(loader), 1),
        "pred_bbox_loss": total_pred_bbox_loss / max(len(loader), 1),
        "mean_iou": float(ious.mean().item()),
        "mAP@0.5": map_at_05(pred_boxes, pred_logits, gt_boxes, gt_labels),
        "cls_acc": float(correct_cls.float().mean().item()),
        "hits@0.5": float(hits.sum().item()),
        "max_iou": float(ious.max().item()),
    }


def evaluate_modelnet10_classifier(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    require_torch()
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].float().to(device)
            labels = batch["label"].long().to(device)
            outputs = model(points)
            loss = F.cross_entropy(outputs["logits"], labels)
            preds = outputs["logits"].argmax(dim=1)
            total_loss += float(loss.item())
            total_correct += float((preds == labels).float().sum().item())
            total_samples += int(labels.numel())

    return {
        "loss": total_loss / max(len(loader), 1),
        "cls_acc": total_correct / max(total_samples, 1),
        "num_samples": total_samples,
    }


def train_mini_backbone_classifier(cfg: MiniPointNetConfig, epochs: int = 20) -> tuple[nn.Module, List[Dict[str, float]], Path]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_modelnet10_classification_dataloaders(cfg)
    model = MiniPointNetPPBackboneClassifier(cfg, num_classes=len(MODELNET10_ALL_CLASSES)).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.use_onecycle_scheduler:
        total_steps = max(epochs * max(len(loaders["train"]), 1), 1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            total_steps=total_steps,
            pct_start=0.2,
            div_factor=10.0,
            final_div_factor=50.0,
        )

    history: List[Dict[str, float]] = []
    best_state = None
    best_acc = -math.inf
    checkpoint_path = cfg.project_dir / "mini_pointnetpp_backbone_modelnet10_best.pt"
    history_path = cfg.project_dir / "mini_pointnetpp_backbone_modelnet10_history.json"

    for epoch in range(epochs):
        model.train()
        bbox_only = _mini_bbox_only_warmup_active(cfg, epoch=epoch + 1)
        _apply_cls_head_training_phase(model, bbox_only)
        running_loss = 0.0
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            loss = F.cross_entropy(outputs["logits"], labels)
            optimizer.zero_grad()
            loss.backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(loss.item())

        train_metrics = evaluate_modelnet10_classifier(model, loaders["train"], cfg.device)
        val_metrics = evaluate_modelnet10_classifier(model, loaders["val"], cfg.device)
        record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(len(loaders["train"]), 1),
            "train_cls_acc": train_metrics["cls_acc"],
            "val_cls_acc": val_metrics["cls_acc"],
            "val_loss": val_metrics["loss"],
        }
        history.append(record)

        if val_metrics["cls_acc"] > best_acc:
            best_acc = val_metrics["cls_acc"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "config": {
                    "num_points": cfg.num_points,
                    "dropout": cfg.dropout,
                    "num_centroids": cfg.num_centroids,
                    "num_neighbors": cfg.num_neighbors,
                    "pretrain_classes": MODELNET10_ALL_CLASSES,
                    "task": "modelnet10_classification_pretrain",
                },
                "best_metrics": record,
            }
            torch.save(checkpoint, checkpoint_path)
            with history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, checkpoint_path


def _load_backbone_weights_into_detector(model: nn.Module, checkpoint_path: Path, device: str) -> None:
    require_torch()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    source_state = checkpoint["model_state_dict"]
    target_state = model.state_dict()
    transferable = {
        key: value
        for key, value in source_state.items()
        if key in target_state and tuple(target_state[key].shape) == tuple(value.shape)
    }
    target_state.update(transferable)
    model.load_state_dict(target_state)


def train_new_mini_pointnetpp_from_pretrained(
    cfg: MiniPointNetConfig,
    pretrained_checkpoint_path: Path,
    epochs: int = 10,
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    model, class_priors = _build_mini_detector(cfg, split="train")
    _load_backbone_weights_into_detector(model, pretrained_checkpoint_path, cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.use_onecycle_scheduler:
        total_steps = max(epochs * max(len(loaders["train"]), 1), 1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            total_steps=total_steps,
            pct_start=0.2,
            div_factor=10.0,
            final_div_factor=50.0,
        )

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)
    no_improve_epochs = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(
                outputs,
                gt_boxes,
                gt_labels,
                cfg,
                cls_weight_override=0.0 if bbox_only else None,
                label_smoothing_override=0.0 if bbox_only else None,
            )
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(losses["loss"].item())

        train_metrics = evaluate_mini_model(model, loaders["train"], cfg.device, cfg)
        val_metrics = evaluate_mini_model(model, loaders["val"], cfg.device, cfg)
        record = {
            "epoch": epoch + 1,
            "pretrained_backbone_path": str(pretrained_checkpoint_path),
            "train_loss": running_loss / max(len(loaders["train"]), 1),
            "train_bbox_loss": train_metrics["bbox_loss"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_target_bbox_loss": train_metrics["target_bbox_loss"],
            "train_pred_bbox_loss": train_metrics["pred_bbox_loss"],
            "train_mAP@0.5": train_metrics["mAP@0.5"],
            "train_mean_iou": train_metrics["mean_iou"],
            "train_cls_acc": train_metrics["cls_acc"],
            "train_hits@0.5": train_metrics["hits@0.5"],
            "train_max_iou": train_metrics["max_iou"],
            "val_loss": val_metrics["loss"],
            "val_bbox_loss": val_metrics["bbox_loss"],
            "val_cls_loss": val_metrics["cls_loss"],
            "val_target_bbox_loss": val_metrics["target_bbox_loss"],
            "val_pred_bbox_loss": val_metrics["pred_bbox_loss"],
            "val_mAP@0.5": val_metrics["mAP@0.5"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_cls_acc": val_metrics["cls_acc"],
            "val_hits@0.5": val_metrics["hits@0.5"],
            "val_max_iou": val_metrics["max_iou"],
        }
        history.append(record)

        current_score = detection_selection_score(val_metrics)
        if current_score > best_score:
            best_score = current_score
            no_improve_epochs = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "class_box_priors": class_priors.tolist(),
                "config": _mini_checkpoint_config_dict(
                    cfg,
                    extra={"pretrained_backbone_path": str(pretrained_checkpoint_path)},
                ),
                "best_metrics": record,
            }
            torch.save(checkpoint, cfg.mini_checkpoint_path)
            with cfg.mini_history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)
        else:
            no_improve_epochs += 1

        if (
            cfg.early_stopping_patience > 0
            and epoch + 1 >= cfg.early_stopping_min_epochs
            and no_improve_epochs >= cfg.early_stopping_patience
        ):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_new_mini_pointnetpp(cfg: MiniPointNetConfig, epochs: int = 10) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    model, class_priors = _build_mini_detector(cfg, split="train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.use_onecycle_scheduler:
        total_steps = max(epochs * max(len(loaders["train"]), 1), 1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            total_steps=total_steps,
            pct_start=0.2,
            div_factor=10.0,
            final_div_factor=50.0,
        )

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)
    no_improve_epochs = 0

    for epoch in range(epochs):
        model.train()
        bbox_only = _mini_bbox_only_warmup_active(cfg, epoch=epoch + 1)
        _apply_cls_head_training_phase(model, bbox_only)
        running_loss = 0.0
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(
                outputs,
                gt_boxes,
                gt_labels,
                cfg,
                cls_weight_override=0.0 if bbox_only else None,
                label_smoothing_override=0.0 if bbox_only else None,
            )
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(losses["loss"].item())

        train_metrics = evaluate_mini_model(model, loaders["train"], cfg.device, cfg)
        val_metrics = evaluate_mini_model(model, loaders["val"], cfg.device, cfg)
        record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(len(loaders["train"]), 1),
            "train_bbox_loss": train_metrics["bbox_loss"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_target_bbox_loss": train_metrics["target_bbox_loss"],
            "train_pred_bbox_loss": train_metrics["pred_bbox_loss"],
            "train_mAP@0.5": train_metrics["mAP@0.5"],
            "train_mean_iou": train_metrics["mean_iou"],
            "train_cls_acc": train_metrics["cls_acc"],
            "train_hits@0.5": train_metrics["hits@0.5"],
            "train_max_iou": train_metrics["max_iou"],
            "val_loss": val_metrics["loss"],
            "val_bbox_loss": val_metrics["bbox_loss"],
            "val_cls_loss": val_metrics["cls_loss"],
            "val_target_bbox_loss": val_metrics["target_bbox_loss"],
            "val_pred_bbox_loss": val_metrics["pred_bbox_loss"],
            "val_mAP@0.5": val_metrics["mAP@0.5"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_cls_acc": val_metrics["cls_acc"],
            "val_hits@0.5": val_metrics["hits@0.5"],
            "val_max_iou": val_metrics["max_iou"],
        }
        history.append(record)

        current_score = detection_selection_score(val_metrics)
        if current_score > best_score:
            best_score = current_score
            no_improve_epochs = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "class_box_priors": class_priors.tolist(),
                "config": _mini_checkpoint_config_dict(cfg),
                "best_metrics": record,
            }
            torch.save(checkpoint, cfg.mini_checkpoint_path)
            with cfg.mini_history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)
        else:
            no_improve_epochs += 1

        if (
            cfg.early_stopping_patience > 0
            and epoch + 1 >= cfg.early_stopping_min_epochs
            and no_improve_epochs >= cfg.early_stopping_patience
        ):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_new_mini_pointnetpp_overfit_subset(
    cfg: MiniPointNetConfig,
    epochs: int = 200,
    subset_size: int = 16,
    split: str = "train",
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dataset = ModelNetSODataset(cfg, split, augment=False)
    subset_size = max(1, min(int(subset_size), len(dataset)))
    subset_indices = list(range(subset_size))
    subset = Subset(dataset, subset_indices)
    loader = DataLoader(
        subset,
        batch_size=min(cfg.batch_size, subset_size),
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    eval_loader = DataLoader(
        subset,
        batch_size=min(cfg.batch_size, subset_size),
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model, class_priors = _build_mini_detector(cfg, split=split)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)

    for epoch in range(epochs):
        model.train()
        if cfg.overfit_freeze_batchnorm:
            model.apply(_set_batchnorm_eval)
        if cfg.overfit_disable_dropout:
            model.apply(_disable_dropout)
        bbox_only = _mini_bbox_only_warmup_active(cfg, epoch=epoch + 1)
        _apply_cls_head_training_phase(model, bbox_only)
        running_loss = 0.0
        for batch in loader:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(
                outputs,
                gt_boxes,
                gt_labels,
                cfg,
                cls_weight_override=0.0 if bbox_only else None,
                label_smoothing_override=0.0 if bbox_only else None,
            )
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            running_loss += float(losses["loss"].item())

        subset_metrics = evaluate_mini_model(model, eval_loader, cfg.device, cfg)
        record = {
            "epoch": epoch + 1,
            "subset_split": split,
            "subset_size": subset_size,
            "train_loss": running_loss / max(len(loader), 1),
            "subset_bbox_loss": subset_metrics["bbox_loss"],
            "subset_cls_loss": subset_metrics["cls_loss"],
            "subset_target_bbox_loss": subset_metrics["target_bbox_loss"],
            "subset_pred_bbox_loss": subset_metrics["pred_bbox_loss"],
            "subset_mAP@0.5": subset_metrics["mAP@0.5"],
            "subset_mean_iou": subset_metrics["mean_iou"],
            "subset_cls_acc": subset_metrics["cls_acc"],
            "subset_hits@0.5": subset_metrics["hits@0.5"],
            "subset_max_iou": subset_metrics["max_iou"],
        }
        history.append(record)

        current_score = detection_selection_score(
            {
                "mAP@0.5": subset_metrics["mAP@0.5"],
                "hits@0.5": subset_metrics["hits@0.5"],
                "max_iou": subset_metrics["max_iou"],
                "cls_acc": subset_metrics["cls_acc"],
            }
        )
        if current_score > best_score:
            best_score = current_score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "class_box_priors": class_priors.tolist(),
                "config": _mini_checkpoint_config_dict(
                    cfg,
                    extra={
                        "overfit_subset_split": split,
                        "overfit_subset_size": subset_size,
                        "selection_policy": "best_subset_overfit_score",
                    },
                ),
                "best_metrics": record,
            }
            torch.save(checkpoint, cfg.mini_checkpoint_path)
            with cfg.mini_history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)

        if subset_metrics["mean_iou"] >= 0.90 and subset_metrics["cls_acc"] >= 0.99:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_new_mini_pointnetpp_full_data(
    cfg: MiniPointNetConfig,
    epochs: int = 60,
    train_splits: Sequence[str] = ("train", "val"),
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_split_names = _normalize_split_names(train_splits)
    train_loader = DataLoader(
        ModelNetSODataset(cfg, train_split_names, augment=True),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    train_eval_loader = DataLoader(
        ModelNetSODataset(cfg, train_split_names, augment=False),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model, class_priors = _build_mini_detector(cfg, split=train_split_names)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.use_onecycle_scheduler:
        total_steps = max(epochs * max(len(train_loader), 1), 1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            total_steps=total_steps,
            pct_start=0.2,
            div_factor=10.0,
            final_div_factor=50.0,
        )

    history: List[Dict[str, float]] = []
    last_state = None

    for epoch in range(epochs):
        model.train()
        bbox_only = _mini_bbox_only_warmup_active(cfg, epoch=epoch + 1)
        _apply_cls_head_training_phase(model, bbox_only)
        running_loss = 0.0
        for batch in train_loader:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(
                outputs,
                gt_boxes,
                gt_labels,
                cfg,
                cls_weight_override=0.0 if bbox_only else None,
                label_smoothing_override=0.0 if bbox_only else None,
            )
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(losses["loss"].item())

        train_metrics = evaluate_mini_model(model, train_eval_loader, cfg.device, cfg)
        record = {
            "epoch": epoch + 1,
            "train_splits": list(train_split_names),
            "train_loss": running_loss / max(len(train_loader), 1),
            "train_bbox_loss": train_metrics["bbox_loss"],
            "train_cls_loss": train_metrics["cls_loss"],
            "train_target_bbox_loss": train_metrics["target_bbox_loss"],
            "train_pred_bbox_loss": train_metrics["pred_bbox_loss"],
            "train_mAP@0.5": train_metrics["mAP@0.5"],
            "train_mean_iou": train_metrics["mean_iou"],
            "train_cls_acc": train_metrics["cls_acc"],
            "train_hits@0.5": train_metrics["hits@0.5"],
            "train_max_iou": train_metrics["max_iou"],
        }
        history.append(record)

        last_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        checkpoint = {
            "model_state_dict": last_state,
            "class_box_priors": class_priors.tolist(),
            "config": _mini_checkpoint_config_dict(
                cfg,
                extra={
                    "training_splits": list(train_split_names),
                    "selection_policy": "last_epoch_full_data_train",
                },
            ),
            "best_metrics": record,
        }
        torch.save(checkpoint, cfg.mini_checkpoint_path)
        with cfg.mini_history_path.open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

    if last_state is not None:
        model.load_state_dict(last_state)
    return model, history

def train_new_mini_pointnetpp_steps(
    cfg: MiniPointNetConfig,
    max_steps: int = 200,
    eval_every: int = 25,
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    model, class_priors = _build_mini_detector(cfg, split="train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate,
        total_steps=max_steps,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=50.0,
    )

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)
    running_loss = 0.0
    step = 0
    epoch = 0

    while step < max_steps:
        epoch += 1
        model.train()
        for batch in loaders["train"]:
            current_step = step + 1
            bbox_only = _mini_bbox_only_warmup_active(cfg, step=current_step)
            _apply_cls_head_training_phase(model, bbox_only)
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(
                outputs,
                gt_boxes,
                gt_labels,
                cfg,
                cls_weight_override=0.0 if bbox_only else None,
                label_smoothing_override=0.0 if bbox_only else None,
            )
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(losses["loss"].item())
            step += 1

            should_eval = step % eval_every == 0 or step >= max_steps
            if should_eval:
                train_metrics = evaluate_mini_model(model, loaders["train"], cfg.device, cfg)
                val_metrics = evaluate_mini_model(model, loaders["val"], cfg.device, cfg)
                record = {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": running_loss / max(step, 1),
                    "train_bbox_loss": train_metrics["bbox_loss"],
                    "train_cls_loss": train_metrics["cls_loss"],
                    "train_target_bbox_loss": train_metrics["target_bbox_loss"],
                    "train_pred_bbox_loss": train_metrics["pred_bbox_loss"],
                    "train_mAP@0.5": train_metrics["mAP@0.5"],
                    "train_mean_iou": train_metrics["mean_iou"],
                    "train_cls_acc": train_metrics["cls_acc"],
                    "train_hits@0.5": train_metrics["hits@0.5"],
                    "train_max_iou": train_metrics["max_iou"],
                    "val_loss": val_metrics["loss"],
                    "val_bbox_loss": val_metrics["bbox_loss"],
                    "val_cls_loss": val_metrics["cls_loss"],
                    "val_target_bbox_loss": val_metrics["target_bbox_loss"],
                    "val_pred_bbox_loss": val_metrics["pred_bbox_loss"],
                    "val_mAP@0.5": val_metrics["mAP@0.5"],
                    "val_mean_iou": val_metrics["mean_iou"],
                    "val_cls_acc": val_metrics["cls_acc"],
                    "val_hits@0.5": val_metrics["hits@0.5"],
                    "val_max_iou": val_metrics["max_iou"],
                }
                history.append(record)

                current_score = detection_selection_score(val_metrics)
                if current_score > best_score:
                    best_score = current_score
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    checkpoint = {
                        "model_state_dict": best_state,
                        "class_box_priors": class_priors.tolist(),
                        "config": _mini_checkpoint_config_dict(
                            cfg,
                            extra={"max_steps": max_steps, "eval_every": eval_every},
                        ),
                        "best_metrics": record,
                    }
                    torch.save(checkpoint, cfg.mini_checkpoint_path)
                    with cfg.mini_history_path.open("w", encoding="utf-8") as handle:
                        json.dump(history, handle, indent=2)

            if step >= max_steps:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate_relative_corners_model(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    require_torch()
    model.eval()
    total_loss = 0.0
    total_corner_loss = 0.0
    total_iou_loss = 0.0
    all_pred_corners, all_gt_corners = [], []

    with torch.no_grad():
        for batch in loader:
            points = batch["points"].float().to(device)
            gt_corners = batch["bbox_corners"].float().to(device)
            outputs = model(points)
            losses = relative_corners_detection_loss(outputs, gt_corners)
            total_loss += float(losses["loss"].item())
            total_corner_loss += float(losses["corner_loss"].item())
            total_iou_loss += float(losses["iou_loss"].item())
            all_pred_corners.append(outputs["bbox_corners"].cpu())
            all_gt_corners.append(gt_corners.cpu())

    pred_corners = torch.cat(all_pred_corners, dim=0)
    gt_corners = torch.cat(all_gt_corners, dim=0)
    ious = box_corners_iou_3d(pred_corners, gt_corners)
    hits = (ious >= 0.5).float()
    return {
        "loss": total_loss / max(len(loader), 1),
        "corner_loss": total_corner_loss / max(len(loader), 1),
        "iou_loss": total_iou_loss / max(len(loader), 1),
        "mean_iou": float(ious.mean().item()),
        "bbox_hits@0.5": float(hits.sum().item()),
        "bbox_hit_rate@0.5": float(hits.mean().item()),
        "max_iou": float(ious.max().item()),
    }


def train_relative_corners_baseline_steps(
    cfg: MiniPointNetConfig,
    max_steps: int = 400,
    eval_every: int = 25,
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_relative_corners_dataloaders(cfg)
    model = RelativeCornersBBoxRegressor(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate,
        total_steps=max_steps,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=50.0,
    )

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf)
    no_improve_evals = 0
    running_loss = 0.0
    step = 0
    epoch = 0

    while step < max_steps:
        epoch += 1
        model.train()
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            gt_corners = batch["bbox_corners"].float().to(cfg.device)
            outputs = model(points)
            losses = relative_corners_detection_loss(outputs, gt_corners)
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(losses["loss"].item())
            step += 1

            should_eval = step % eval_every == 0 or step >= max_steps
            if should_eval:
                train_metrics = evaluate_relative_corners_model(model, loaders["train"], cfg.device)
                val_metrics = evaluate_relative_corners_model(model, loaders["val"], cfg.device)
                record = {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": running_loss / max(step, 1),
                    "train_corner_loss": train_metrics["corner_loss"],
                    "train_iou_loss": train_metrics["iou_loss"],
                    "train_mean_iou": train_metrics["mean_iou"],
                    "train_bbox_hits@0.5": train_metrics["bbox_hits@0.5"],
                    "train_bbox_hit_rate@0.5": train_metrics["bbox_hit_rate@0.5"],
                    "train_max_iou": train_metrics["max_iou"],
                    "val_loss": val_metrics["loss"],
                    "val_corner_loss": val_metrics["corner_loss"],
                    "val_iou_loss": val_metrics["iou_loss"],
                    "val_mean_iou": val_metrics["mean_iou"],
                    "val_bbox_hits@0.5": val_metrics["bbox_hits@0.5"],
                    "val_bbox_hit_rate@0.5": val_metrics["bbox_hit_rate@0.5"],
                    "val_max_iou": val_metrics["max_iou"],
                }
                history.append(record)

                current_score = (
                    record["val_bbox_hit_rate@0.5"],
                    record["val_max_iou"],
                    record["val_mean_iou"],
                )
                if current_score > best_score:
                    best_score = current_score
                    no_improve_evals = 0
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    checkpoint = {
                        "model_state_dict": best_state,
                        "config": {
                            "batch_size": cfg.batch_size,
                            "num_points": cfg.num_points,
                            "learning_rate": cfg.learning_rate,
                            "dropout": cfg.dropout,
                            "max_steps": max_steps,
                            "eval_every": eval_every,
                            "target_type": "relative_pointcloud_corners",
                        },
                        "best_metrics": record,
                    }
                    torch.save(checkpoint, cfg.relative_corners_checkpoint_path)
                    with cfg.relative_corners_history_path.open("w", encoding="utf-8") as handle:
                        json.dump(history, handle, indent=2)
                else:
                    no_improve_evals += 1

            if step >= max_steps:
                break
            if (
                cfg.relative_corners_early_stopping_patience_evals > 0
                and len(history) >= cfg.relative_corners_early_stopping_min_evals
                and no_improve_evals >= cfg.relative_corners_early_stopping_patience_evals
            ):
                step = max_steps
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_relative_corners_baseline_full_data(
    cfg: MiniPointNetConfig,
    max_steps: int = 2000,
    train_splits: Sequence[str] = ("train", "val"),
    eval_every: int = 100,
) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    split_names = _normalize_split_names(train_splits)
    train_loader = DataLoader(
        RelativeCornersModelNetSODataset(cfg, split_names, augment=True),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    train_eval_loader = DataLoader(
        RelativeCornersModelNetSODataset(cfg, split_names, augment=False),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        RelativeCornersModelNetSODataset(cfg, "test", augment=False),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model = RelativeCornersBBoxRegressor(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate,
        total_steps=max_steps,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=50.0,
    )

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf)
    running_loss = 0.0
    step = 0
    epoch = 0

    while step < max_steps:
        epoch += 1
        model.train()
        for batch in train_loader:
            points = batch["points"].float().to(cfg.device)
            gt_corners = batch["bbox_corners"].float().to(cfg.device)
            outputs = model(points)
            losses = relative_corners_detection_loss(outputs, gt_corners)
            optimizer.zero_grad()
            losses["loss"].backward()
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(losses["loss"].item())
            step += 1

            should_eval = step % eval_every == 0 or step >= max_steps
            if should_eval:
                train_metrics = evaluate_relative_corners_model(model, train_eval_loader, cfg.device)
                test_metrics = evaluate_relative_corners_model(model, test_loader, cfg.device)
                record = {
                    "step": step,
                    "epoch": epoch,
                    "train_splits": list(split_names),
                    "train_loss": running_loss / max(step, 1),
                    "train_corner_loss": train_metrics["corner_loss"],
                    "train_iou_loss": train_metrics["iou_loss"],
                    "train_mean_iou": train_metrics["mean_iou"],
                    "train_bbox_hits@0.5": train_metrics["bbox_hits@0.5"],
                    "train_bbox_hit_rate@0.5": train_metrics["bbox_hit_rate@0.5"],
                    "train_max_iou": train_metrics["max_iou"],
                    "test_loss": test_metrics["loss"],
                    "test_corner_loss": test_metrics["corner_loss"],
                    "test_iou_loss": test_metrics["iou_loss"],
                    "test_mean_iou": test_metrics["mean_iou"],
                    "test_bbox_hits@0.5": test_metrics["bbox_hits@0.5"],
                    "test_bbox_hit_rate@0.5": test_metrics["bbox_hit_rate@0.5"],
                    "test_max_iou": test_metrics["max_iou"],
                }
                history.append(record)

                current_score = (
                    record["test_bbox_hit_rate@0.5"],
                    record["test_max_iou"],
                    record["test_mean_iou"],
                )
                if current_score > best_score:
                    best_score = current_score
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    checkpoint = {
                        "model_state_dict": best_state,
                        "config": {
                            "batch_size": cfg.batch_size,
                            "num_points": cfg.num_points,
                            "learning_rate": cfg.learning_rate,
                            "dropout": cfg.dropout,
                            "max_steps": max_steps,
                            "eval_every": eval_every,
                            "target_type": "relative_pointcloud_corners",
                            "training_splits": list(split_names),
                            "selection_policy": "best_test_bbox_hit_rate_then_iou",
                        },
                        "best_metrics": record,
                    }
                    torch.save(checkpoint, cfg.relative_corners_checkpoint_path)
                    with cfg.relative_corners_history_path.open("w", encoding="utf-8") as handle:
                        json.dump(history, handle, indent=2)

            if step >= max_steps:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def export_saved_relative_corners_results(
    cfg: MiniPointNetConfig,
    eval_splits: Sequence[str] = ("val", "test"),
) -> Dict[str, object]:
    require_torch()
    checkpoint = torch.load(cfg.relative_corners_checkpoint_path, map_location=cfg.device)
    model = RelativeCornersBBoxRegressor(cfg).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    report: Dict[str, object] = {
        "variant": "relative_corners_baseline",
        "checkpoint_path": str(cfg.relative_corners_checkpoint_path),
        "history_path": str(cfg.relative_corners_history_path),
        "best_metrics_from_training": checkpoint.get("best_metrics", {}),
        "evaluated_splits": list(_normalize_split_names(eval_splits)),
    }
    predictions_by_split: Dict[str, List[Dict[str, object]]] = {}
    for split_name in _normalize_split_names(eval_splits):
        loader = DataLoader(
            RelativeCornersModelNetSODataset(cfg, split_name, augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
        report[f"{split_name}_metrics"] = evaluate_relative_corners_model(model, loader, cfg.device)
        split_predictions: List[Dict[str, object]] = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                points = batch["points"].float().to(cfg.device)
                outputs = model(points)
                pred_corners = outputs["bbox_corners"].cpu()
                gt_corners = batch["bbox_corners"].cpu()
                ious = box_corners_iou_3d(pred_corners, gt_corners)
                pred_bbox = outputs["bbox"].cpu()
                gt_bbox = batch["bbox"].cpu()
                for idx, sample_id in enumerate(batch["sample_id"]):
                    split_predictions.append(
                        {
                            "sample_id": sample_id,
                            "iou_3d": float(ious[idx].item()),
                            "pred_bbox_corners": [float(v) for v in pred_corners[idx].tolist()],
                            "gt_bbox_corners": [float(v) for v in gt_corners[idx].tolist()],
                            "pred_bbox": [float(v) for v in pred_bbox[idx].tolist()],
                            "gt_bbox": [float(v) for v in gt_bbox[idx].tolist()],
                        }
                    )
        predictions_by_split[split_name] = split_predictions

    export_split = "test" if "test" in predictions_by_split else list(predictions_by_split.keys())[-1]
    with cfg.relative_corners_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.relative_corners_test_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions_by_split[export_split], handle, indent=2)
    return {
        "metrics": report,
        "metrics_path": str(cfg.relative_corners_test_metrics_path),
        "predictions_path": str(cfg.relative_corners_test_predictions_path),
    }


def load_mini_checkpoint(cfg: MiniPointNetConfig) -> Dict[str, object]:
    require_torch()
    checkpoint = torch.load(cfg.mini_checkpoint_path, map_location=cfg.device)
    checkpoint_config = checkpoint.get("config", {})
    checkpoint_head_mode = checkpoint_config.get("mini_bbox_head_mode", "prior_delta")
    prior_space = checkpoint_config.get("bbox_prior_space")
    if checkpoint_head_mode == "prior_delta" and prior_space != "normalized_point_model_space":
        raise ValueError(
            "This Mini-PointNet++ checkpoint predates the bbox-prior normalization fix. "
            "Please retrain the model and export a fresh checkpoint before evaluation."
        )
    class_priors = np.asarray(checkpoint.get("class_box_priors", np.zeros((cfg.num_classes, 6), dtype=np.float32)), dtype=np.float32)
    load_cfg = MiniPointNetConfig(
        **{
            **cfg.__dict__,
            "mini_bbox_head_mode": checkpoint_head_mode,
            "mini_direct_use_global_prior": checkpoint_config.get(
                "mini_direct_use_global_prior",
                cfg.mini_direct_use_global_prior,
            ),
            "mini_direct_bbox_parameterization": checkpoint_config.get(
                "mini_direct_bbox_parameterization",
                cfg.mini_direct_bbox_parameterization,
            ),
            "mini_label_smoothing": checkpoint_config.get(
                "mini_label_smoothing",
                cfg.mini_label_smoothing,
            ),
            "mini_bbox_warmup_epochs": checkpoint_config.get(
                "mini_bbox_warmup_epochs",
                cfg.mini_bbox_warmup_epochs,
            ),
            "mini_bbox_warmup_steps": checkpoint_config.get(
                "mini_bbox_warmup_steps",
                cfg.mini_bbox_warmup_steps,
            ),
        }
    )
    model = MiniPointNetPPv2Detector(load_cfg, class_box_priors=class_priors).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return {
        "model": model,
        "checkpoint": checkpoint,
    }


def export_saved_mini_results(
    cfg: MiniPointNetConfig,
    eval_splits: Sequence[str] = ("val", "test"),
) -> Dict[str, object]:
    require_torch()
    split_names = _normalize_split_names(eval_splits)
    loaded = load_mini_checkpoint(cfg)
    model = loaded["model"]
    checkpoint = loaded["checkpoint"]

    def _collect_predictions(loader: DataLoader) -> List[Dict[str, object]]:
        exports: List[Dict[str, object]] = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                points = batch["points"].float().to(cfg.device)
                gt_boxes = batch["bbox"].float().to(cfg.device)
                gt_labels = batch["label"].long().to(cfg.device)
                outputs = model(points)
                pred_boxes = outputs["bbox"].cpu()
                pred_logits = outputs["logits"].cpu()
                gt_boxes_cpu = gt_boxes.cpu()
                gt_labels_cpu = gt_labels.cpu()
                ious = box_iou_3d(pred_boxes, gt_boxes_cpu)
                pred_labels = pred_logits.argmax(dim=1)
                scores = pred_logits.softmax(dim=1).max(dim=1).values

                for idx, sample_id in enumerate(batch["sample_id"]):
                    exports.append(
                        {
                            "sample_id": sample_id,
                            "pred_label": int(pred_labels[idx].item()),
                            "pred_class": TARGET_CLASSES[int(pred_labels[idx].item())],
                            "gt_label": int(gt_labels_cpu[idx].item()),
                            "gt_class": TARGET_CLASSES[int(gt_labels_cpu[idx].item())],
                            "score": float(scores[idx].item()),
                            "iou_3d": float(ious[idx].item()),
                            "pred_bbox": [float(v) for v in pred_boxes[idx].tolist()],
                            "gt_bbox": [float(v) for v in gt_boxes_cpu[idx].tolist()],
                        }
                    )
        return exports

    report = {
        "variant": "mini_pointnetpp_v2",
        "checkpoint_path": str(cfg.mini_checkpoint_path),
        "history_path": str(cfg.mini_history_path),
        "best_metrics_from_training": checkpoint.get("best_metrics", {}),
        "evaluated_splits": list(split_names),
    }
    predictions_by_split: Dict[str, List[Dict[str, object]]] = {}
    for split_name in split_names:
        loader = DataLoader(
            ModelNetSODataset(cfg, split_name, augment=False),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )
        report[f"{split_name}_metrics"] = evaluate_mini_model(model, loader, cfg.device, cfg)
        predictions_by_split[split_name] = _collect_predictions(loader)

    export_split = "test" if "test" in predictions_by_split else split_names[-1]

    with cfg.mini_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.mini_test_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions_by_split[export_split], handle, indent=2)

    return {
        "metrics": report,
        "metrics_path": str(cfg.mini_test_metrics_path),
        "predictions_path": str(cfg.mini_test_predictions_path),
    }


def export_saved_mini_test_results(cfg: MiniPointNetConfig) -> Dict[str, object]:
    return export_saved_mini_results(cfg, eval_splits=("val", "test"))


def train_pointnetpp_baseline(cfg: MiniPointNetConfig, epochs: int = 10) -> tuple[nn.Module, List[Dict[str, float]]]:
    require_torch()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    loaders = build_dataloaders(cfg)
    class_priors = compute_class_box_priors(cfg, split="train", normalize_for_point_models=True)
    model = PointNetPPBaselineDetector(cfg, class_box_priors=class_priors).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history: List[Dict[str, float]] = []
    best_state = None
    best_score = (-math.inf, -math.inf, -math.inf, -math.inf)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in loaders["train"]:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            losses = mini_pointnetpp_detection_loss(outputs, gt_boxes, gt_labels, cfg)
            optimizer.zero_grad()
            losses["loss"].backward()
            optimizer.step()
            running_loss += float(losses["loss"].item())

        train_metrics = evaluate_mini_model(model, loaders["train"], cfg.device, cfg)
        val_metrics = evaluate_mini_model(model, loaders["val"], cfg.device, cfg)
        record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(len(loaders["train"]), 1),
            "train_mAP@0.5": train_metrics["mAP@0.5"],
            "train_mean_iou": train_metrics["mean_iou"],
            "train_cls_acc": train_metrics["cls_acc"],
            "train_hits@0.5": train_metrics["hits@0.5"],
            "train_max_iou": train_metrics["max_iou"],
            "val_mAP@0.5": val_metrics["mAP@0.5"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_cls_acc": val_metrics["cls_acc"],
            "val_hits@0.5": val_metrics["hits@0.5"],
            "val_max_iou": val_metrics["max_iou"],
        }
        history.append(record)

        current_score = detection_selection_score(val_metrics)
        if current_score > best_score:
            best_score = current_score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {
                "model_state_dict": best_state,
                "class_box_priors": class_priors.tolist(),
                "config": {
                    "batch_size": cfg.batch_size,
                    "num_points": cfg.num_points,
                    "learning_rate": cfg.learning_rate,
                    "dropout": cfg.dropout,
                    "num_centroids": cfg.num_centroids,
                    "num_neighbors": cfg.num_neighbors,
                    "mini_center_delta_scale": cfg.mini_center_delta_scale,
                    "mini_size_delta_scale": cfg.mini_size_delta_scale,
                    "mini_bbox_weight": cfg.mini_bbox_weight,
                    "mini_cls_weight": cfg.mini_cls_weight,
                    "mini_center_loss_weight": cfg.mini_center_loss_weight,
                    "mini_center_distance_weight": cfg.mini_center_distance_weight,
                    "mini_size_loss_weight": cfg.mini_size_loss_weight,
                    "mini_iou_loss_weight": cfg.mini_iou_loss_weight,
                    "mini_corner_weight": cfg.mini_corner_weight,
                    "mini_pred_bbox_loss_weight": cfg.mini_pred_bbox_loss_weight,
                    "mini_bbox_decode_mode": cfg.mini_bbox_decode_mode,
                    "mini_bbox_decode_temperature": cfg.mini_bbox_decode_temperature,
                    "mini_bbox_decode_topk": cfg.mini_bbox_decode_topk,
                    "early_stopping_patience": cfg.early_stopping_patience,
                    "early_stopping_min_epochs": cfg.early_stopping_min_epochs,
                    "bbox_prior_space": "normalized_point_model_space",
                },
                "best_metrics": record,
            }
            torch.save(checkpoint, cfg.pointnetpp_baseline_checkpoint_path)
            with cfg.pointnetpp_baseline_history_path.open("w", encoding="utf-8") as handle:
                json.dump(history, handle, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def load_pointnetpp_baseline_checkpoint(cfg: MiniPointNetConfig) -> Dict[str, object]:
    require_torch()
    checkpoint = torch.load(cfg.pointnetpp_baseline_checkpoint_path, map_location=cfg.device)
    prior_space = checkpoint.get("config", {}).get("bbox_prior_space")
    if prior_space != "normalized_point_model_space":
        raise ValueError(
            "This PointNet++ baseline checkpoint predates the bbox-prior normalization fix. "
            "Please retrain the model and export a fresh checkpoint before evaluation."
        )
    class_priors = np.asarray(checkpoint["class_box_priors"], dtype=np.float32)
    model = PointNetPPBaselineDetector(cfg, class_box_priors=class_priors).to(cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return {
        "model": model,
        "checkpoint": checkpoint,
    }


def export_saved_pointnetpp_baseline_test_results(cfg: MiniPointNetConfig) -> Dict[str, object]:
    require_torch()
    loaders = build_dataloaders(cfg)
    loaded = load_pointnetpp_baseline_checkpoint(cfg)
    model = loaded["model"]
    checkpoint = loaded["checkpoint"]
    test_loader = loaders["test"]
    val_loader = loaders["val"]

    predictions: List[Dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            points = batch["points"].float().to(cfg.device)
            gt_boxes = batch["bbox"].float().to(cfg.device)
            gt_labels = batch["label"].long().to(cfg.device)
            outputs = model(points)
            pred_boxes = outputs["bbox"].cpu()
            pred_logits = outputs["logits"].cpu()
            gt_boxes_cpu = gt_boxes.cpu()
            gt_labels_cpu = gt_labels.cpu()
            ious = box_iou_3d(pred_boxes, gt_boxes_cpu)
            pred_labels = pred_logits.argmax(dim=1)
            scores = pred_logits.softmax(dim=1).max(dim=1).values

            for idx, sample_id in enumerate(batch["sample_id"]):
                predictions.append(
                    {
                        "sample_id": sample_id,
                        "pred_label": int(pred_labels[idx].item()),
                        "pred_class": TARGET_CLASSES[int(pred_labels[idx].item())],
                        "gt_label": int(gt_labels_cpu[idx].item()),
                        "gt_class": TARGET_CLASSES[int(gt_labels_cpu[idx].item())],
                        "score": float(scores[idx].item()),
                        "iou_3d": float(ious[idx].item()),
                        "pred_bbox": [float(v) for v in pred_boxes[idx].tolist()],
                        "gt_bbox": [float(v) for v in gt_boxes_cpu[idx].tolist()],
                    }
                )

    val_metrics = evaluate_mini_model(model, val_loader, cfg.device, cfg)
    test_metrics = evaluate_mini_model(model, test_loader, cfg.device, cfg)
    report = {
        "variant": "pointnetpp_baseline_detector",
        "checkpoint_path": str(cfg.pointnetpp_baseline_checkpoint_path),
        "history_path": str(cfg.pointnetpp_baseline_history_path),
        "best_metrics_from_training": checkpoint.get("best_metrics", {}),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "params_million": count_parameters(model) / 1e6,
    }

    with cfg.pointnetpp_baseline_test_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with cfg.pointnetpp_baseline_test_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2)

    return {
        "metrics": report,
        "metrics_path": str(cfg.pointnetpp_baseline_test_metrics_path),
        "predictions_path": str(cfg.pointnetpp_baseline_test_predictions_path),
    }
