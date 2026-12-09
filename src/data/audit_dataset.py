"""Audit image duplicates and create stratified and cluster-aware CV splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read config.yaml; install requirements.txt.") from exc

    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def git_commit_id() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown (not a git repo)"
    return commit or "unknown (not a git repo)"


def discover_images(data_root: Path, class_names: list[str]) -> tuple[list[Path], np.ndarray]:
    paths: list[Path] = []
    labels: list[int] = []
    for label, class_name in enumerate(class_names):
        class_dir = data_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        class_paths = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not class_paths:
            raise ValueError(f"No supported images found in {class_dir}")
        paths.extend(class_paths)
        labels.extend([label] * len(class_paths))
    return paths, np.asarray(labels, dtype=np.int64)


def _perceptual_hash(image: Image.Image, hash_size: int) -> int:
    side = hash_size * 4
    pixels = np.asarray(image.convert("L").resize((side, side)), dtype=np.float32)
    coefficients = dctn(pixels, norm="ortho")[:hash_size, :hash_size]
    values = coefficients.flatten()[1:]
    bits = coefficients >= np.median(values)
    bits.flat[0] = False
    result = 0
    for bit in bits.flat:
        result = (result << 1) | int(bit)
    return result


def _difference_hash(image: Image.Image, hash_size: int) -> int:
    pixels = np.asarray(
        image.convert("L").resize((hash_size + 1, hash_size)),
        dtype=np.int16,
    )
    bits = pixels[:, 1:] > pixels[:, :-1]
    result = 0
    for bit in bits.flat:
        result = (result << 1) | int(bit)
    return result


def image_hashes(paths: list[Path], hash_size: int) -> tuple[list[str], list[int], list[int]]:
    sha256: list[str] = []
    phash: list[int] = []
    dhash: list[int] = []
    for index, path in enumerate(paths, start=1):
        image_bytes = path.read_bytes()
        sha256.append(hashlib.sha256(image_bytes).hexdigest())
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format == "JPEG":
                image.draft("RGB", (hash_size * 4, hash_size * 4))
            image = image.convert("RGB")
            phash.append(_perceptual_hash(image, hash_size))
            dhash.append(_difference_hash(image, hash_size))
        if index % 100 == 0 or index == len(paths):
            print(f"Hashed {index}/{len(paths)} images", flush=True)
    return sha256, phash, dhash


def imagenet_embeddings(
    paths: list[Path],
    image_size: int,
    batch_size: int,
    cpu_threads: int,
) -> np.ndarray:
    try:
        import tensorflow as tf
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "TensorFlow is required for ImageNet embeddings. "
            "Verify the TensorFlow installation before running the full audit."
        ) from exc

    tf.config.threading.set_intra_op_parallelism_threads(cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )
    features: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        batch_images: list[np.ndarray] = []
        for path in batch_paths:
            with Image.open(path) as image:
                if image.format == "JPEG":
                    image.draft("RGB", (image_size, image_size))
                batch_images.append(
                    np.asarray(
                        image.convert("RGB").resize((image_size, image_size)),
                        dtype=np.float32,
                    )
                )
        batch = np.stack(batch_images)
        batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
        features.append(model.predict(batch, verbose=0))
        print(
            f"Embedded {min(start + len(batch_paths), len(paths))}/{len(paths)} images",
            flush=True,
        )
    tf.keras.backend.clear_session()
    embeddings = np.concatenate(features, axis=0).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("ImageNet embedding model produced a zero-length feature.")
    return embeddings / norms


def similarity_threshold(
    similarities: np.ndarray,
    bins: int,
    seed: int,
    minimum_bic_improvement: float,
    minimum_component_separation_sd: float,
    maximum_high_similarity_component_fraction: float,
) -> tuple[float | None, np.ndarray, np.ndarray, dict[str, float | str]]:
    if similarities.size < 2 or not np.isfinite(similarities).all():
        raise ValueError("At least two finite pairwise similarities are required.")
    histogram, edges = np.histogram(similarities, bins=bins, range=(-1.0, 1.0))
    mixture = GaussianMixture(n_components=2, random_state=seed, n_init=5)
    mixture.fit(similarities.reshape(-1, 1))
    high_component = int(np.argmax(mixture.means_.ravel()))
    low_component = 1 - high_component
    component_separation = float(
        abs(mixture.means_[high_component, 0] - mixture.means_[low_component, 0])
        / math.sqrt(mixture.covariances_[high_component, 0, 0] + mixture.covariances_[low_component, 0, 0])
    )
    high_component_fraction = float(mixture.weights_[high_component])
    single_component = GaussianMixture(n_components=1, random_state=seed, n_init=1)
    single_component.fit(similarities.reshape(-1, 1))
    bic_improvement = float(single_component.bic(similarities.reshape(-1, 1)) - mixture.bic(similarities.reshape(-1, 1)))
    diagnostics: dict[str, float | str] = {
        "bic_improvement_over_single_component": bic_improvement,
        "component_separation_sd": component_separation,
        "high_similarity_component_fraction": high_component_fraction,
    }
    if (
        bic_improvement < minimum_bic_improvement
        or component_separation < minimum_component_separation_sd
        or high_component_fraction > maximum_high_similarity_component_fraction
    ):
        diagnostics["decision"] = "no_distinct_high_similarity_mode"
        return None, histogram, edges, diagnostics
    grid = np.linspace(
        float(mixture.means_.min()),
        float(mixture.means_.max()),
        20_001,
    ).reshape(-1, 1)
    high_probability = mixture.predict_proba(grid)[:, high_component]
    crossing = np.flatnonzero(high_probability >= 0.5)
    if crossing.size == 0:
        diagnostics["decision"] = "no_gmm_intersection"
        return None, histogram, edges, diagnostics
    threshold = float(grid[crossing[0], 0])
    diagnostics["decision"] = "threshold_from_gmm_intersection"
    return threshold, histogram, edges, diagnostics


def _cluster_ids(pair_edges: list[tuple[int, int]], count: int) -> np.ndarray:
    parents = list(range(count))

    def find(item: int) -> int:
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    for left, right in pair_edges:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parents[root_right] = root_left

    roots: dict[int, int] = {}
    cluster_ids = np.empty(count, dtype=np.int64)
    for index in range(count):
        root = find(index)
        roots.setdefault(root, len(roots))
        cluster_ids[index] = roots[root]
    return cluster_ids


def _save_figure_pair(figure: Any, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")


def _make_audit_figures(
    paths: list[Path],
    pair_rows: list[dict[str, Any]],
    similarities: np.ndarray | None,
    threshold: float | None,
    histogram: np.ndarray | None,
    bin_edges: np.ndarray | None,
    threshold_decision: str | None,
    out_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = sorted(
        pair_rows,
        key=lambda row: (
            row["cosine_similarity"] if row["cosine_similarity"] is not None else -1.0,
            row["exact_duplicate"],
        ),
        reverse=True,
    )[:4]
    rows = max(1, len(selected))
    figure, axes = plt.subplots(rows, 2, figsize=(8, 3.2 * rows), squeeze=False)
    if selected:
        for row_index, pair in enumerate(selected):
            for column, key in enumerate(("index_a", "index_b")):
                with Image.open(paths[pair[key]]) as image:
                    axes[row_index, column].imshow(image.convert("RGB"))
                axes[row_index, column].axis("off")
                axes[row_index, column].set_title(
                    f"{pair['class_a' if column == 0 else 'class_b']}: "
                    f"{Path(paths[pair[key]]).name}"
                )
            axes[row_index, 0].set_ylabel(
                f"cos={pair['cosine_similarity'] if pair['cosine_similarity'] is not None else 'n/a'}"
            )
    else:
        axes[0, 0].text(0.5, 0.5, "No candidate near-duplicate pairs found", ha="center", va="center")
        axes[0, 0].axis("off")
        axes[0, 1].axis("off")
    figure.suptitle("Example candidate near-duplicate pairs")
    figure.tight_layout()
    _save_figure_pair(figure, out_dir / "near_duplicate_examples")
    plt.close(figure)

    if similarities is not None and histogram is not None and bin_edges is not None:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.stairs(histogram, bin_edges, fill=True, alpha=0.55)
        if threshold is not None:
            axis.axvline(threshold, color="red", linestyle="--", label=f"GMM threshold = {threshold:.4f}")
            axis.legend()
        elif threshold_decision:
            axis.text(
                0.02,
                0.98,
                "No distinct high-similarity mode; embedding cutoff not supported",
                transform=axis.transAxes,
                va="top",
            )
        axis.set(xlabel="Cosine similarity", ylabel="Pair count", title="ImageNet embedding similarity histogram")
        figure.tight_layout()
        _save_figure_pair(figure, out_dir / "embedding_similarity_histogram")
        plt.close(figure)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _inner_group_validation(
    train_indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    seed: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    folds = max(2, round(1 / fraction))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for inner_train, inner_val in splitter.split(
        np.zeros(len(train_indices)),
        labels[train_indices],
        groups[train_indices],
    ):
        fit_indices, val_indices = train_indices[inner_train], train_indices[inner_val]
        if len(np.unique(labels[fit_indices])) != n_classes or len(np.unique(labels[val_indices])) != n_classes:
            continue
        size_error = abs(len(val_indices) / len(train_indices) - fraction)
        expected = np.bincount(labels[train_indices], minlength=n_classes) / len(train_indices)
        observed = np.bincount(labels[val_indices], minlength=n_classes) / len(val_indices)
        candidates.append((size_error + float(np.abs(expected - observed).sum()), fit_indices, val_indices))
    if not candidates:
        raise ValueError("Could not form a group-aware validation split containing every class.")
    _, fit_indices, val_indices = min(candidates, key=lambda candidate: candidate[0])
    return fit_indices, val_indices


def create_splits(
    paths: list[Path],
    labels: np.ndarray,
    cluster_ids: np.ndarray,
    class_names: list[str],
    seeds: list[int],
    n_splits: int,
    validation_fraction: float,
    out_dir: Path,
) -> None:
    manifest_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    n_classes = len(class_names)

    for variant in ("plain_stratified", "group_aware"):
        for seed in seeds:
            if variant == "plain_stratified":
                outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                split_iterator = outer.split(np.zeros(len(labels)), labels)
            else:
                outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                split_iterator = outer.split(np.zeros(len(labels)), labels, cluster_ids)

            for fold, (outer_train, test_indices) in enumerate(split_iterator):
                if variant == "plain_stratified":
                    fit_local, val_local = train_test_split(
                        np.arange(len(outer_train)),
                        test_size=validation_fraction,
                        random_state=seed * 100 + fold,
                        stratify=labels[outer_train],
                    )
                    train_indices, val_indices = outer_train[fit_local], outer_train[val_local]
                else:
                    train_indices, val_indices = _inner_group_validation(
                        outer_train,
                        labels,
                        cluster_ids,
                        validation_fraction,
                        seed * 100 + fold,
                        n_classes,
                    )

                partitions = {
                    "train": train_indices,
                    "validation": val_indices,
                    "test": test_indices,
                }
                for partition, indices in partitions.items():
                    present = np.unique(labels[indices])
                    if len(present) != n_classes:
                        raise ValueError(
                            f"{variant} seed={seed} fold={fold} {partition} "
                            f"is missing classes: {sorted(set(range(n_classes)) - set(present))}"
                        )
                    if variant == "group_aware":
                        train_groups = set(cluster_ids[train_indices])
                        val_groups = set(cluster_ids[val_indices])
                        test_groups = set(cluster_ids[test_indices])
                        if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
                            raise AssertionError("A duplicate cluster crosses a group-aware partition.")
                    counts = np.bincount(labels[indices], minlength=n_classes)
                    for label, class_name in enumerate(class_names):
                        report_rows.append({
                            "variant": variant,
                            "seed": seed,
                            "fold": fold,
                            "partition": partition,
                            "class_name": class_name,
                            "class_id": label,
                            "count": int(counts[label]),
                            "total": len(indices),
                        })
                    for index in indices:
                        manifest_rows.append({
                            "variant": variant,
                            "seed": seed,
                            "fold": fold,
                            "partition": partition,
                            "image_path": str(paths[index].resolve()),
                            "label": int(labels[index]),
                            "class_name": class_names[int(labels[index])],
                            "cluster_id": int(cluster_ids[index]),
                        })

    _write_csv(
        out_dir / "split_manifest.csv",
        ["variant", "seed", "fold", "partition", "image_path", "label", "class_name", "cluster_id"],
        manifest_rows,
    )
    _write_csv(
        out_dir / "split_report.csv",
        ["variant", "seed", "fold", "partition", "class_name", "class_id", "count", "total"],
        report_rows,
    )


def audit_dataset(
    data_root: Path,
    output_root: Path,
    config: dict[str, Any],
    max_images_per_class: int | None = None,
    skip_embeddings: bool = False,
) -> None:
    classes = list(config["data"]["classes"])
    paths, labels = discover_images(data_root, classes)
    if max_images_per_class is not None:
        selected: list[int] = []
        for label in range(len(classes)):
            indices = np.flatnonzero(labels == label)[:max_images_per_class]
            selected.extend(indices.tolist())
        paths = [paths[index] for index in selected]
        labels = labels[selected]
    if len(paths) < 2:
        raise ValueError("At least two images are required.")

    audit_config = config["audit"]
    hash_size = int(audit_config["perceptual_hash_size"])
    sha256, phashes, dhashes = image_hashes(paths, hash_size)
    embeddings = None if skip_embeddings else imagenet_embeddings(
        paths,
        int(config["data"]["image_size"]),
        int(audit_config["embedding_batch_size"]),
        int(audit_config["embedding_cpu_threads"]),
    )
    similarity_matrix = embeddings @ embeddings.T if embeddings is not None else None
    pair_similarities = (
        similarity_matrix[np.triu_indices(len(paths), k=1)]
        if similarity_matrix is not None
        else None
    )
    threshold = None
    histogram = edges = None
    threshold_diagnostics: dict[str, float | str] = {"decision": "embeddings_skipped"}
    if pair_similarities is not None:
        threshold, histogram, edges, threshold_diagnostics = similarity_threshold(
            pair_similarities,
            int(audit_config["similarity_histogram_bins"]),
            int(audit_config["seed"]),
            float(audit_config["minimum_bic_improvement"]),
            float(audit_config["minimum_component_separation_sd"]),
            float(audit_config["maximum_high_similarity_component_fraction"]),
        )

    pair_rows: list[dict[str, Any]] = []
    pair_edges: list[tuple[int, int]] = []
    max_hamming = int(audit_config["perceptual_hamming_threshold"])
    for left in range(len(paths)):
        for right in range(left + 1, len(paths)):
            exact = sha256[left] == sha256[right]
            phash_distance = (phashes[left] ^ phashes[right]).bit_count()
            dhash_distance = (dhashes[left] ^ dhashes[right]).bit_count()
            cosine = float(similarity_matrix[left, right]) if similarity_matrix is not None else None
            embedding_match = threshold is not None and cosine is not None and cosine >= threshold
            if exact or phash_distance <= max_hamming or dhash_distance <= max_hamming or embedding_match:
                pair_edges.append((left, right))
                pair_rows.append({
                    "index_a": left,
                    "index_b": right,
                    "image_a": str(paths[left].resolve()),
                    "image_b": str(paths[right].resolve()),
                    "class_a": classes[int(labels[left])],
                    "class_b": classes[int(labels[right])],
                    "exact_duplicate": exact,
                    "phash_hamming": phash_distance,
                    "dhash_hamming": dhash_distance,
                    "cosine_similarity": cosine,
                    "embedding_match": embedding_match,
                    "spans_classes": bool(labels[left] != labels[right]),
                })

    cluster_ids = _cluster_ids(pair_edges, len(paths))
    cluster_sizes = Counter(cluster_ids.tolist())
    class_per_cluster: dict[int, set[int]] = {}
    for index, cluster_id in enumerate(cluster_ids):
        class_per_cluster.setdefault(int(cluster_id), set()).add(int(labels[index]))
    cluster_rows = [
        {
            "image_path": str(paths[index].resolve()),
            "label": int(labels[index]),
            "class_name": classes[int(labels[index])],
            "cluster_id": int(cluster_ids[index]),
            "cluster_size": int(cluster_sizes[int(cluster_ids[index])]),
            "spans_classes": len(class_per_cluster[int(cluster_ids[index])]) > 1,
        }
        for index in range(len(paths))
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    pair_fields = [
        "index_a", "index_b", "image_a", "image_b", "class_a", "class_b",
        "exact_duplicate", "phash_hamming", "dhash_hamming", "cosine_similarity",
        "embedding_match", "spans_classes",
    ]
    _write_csv(output_root / "duplicates.csv", pair_fields, pair_rows)
    _write_csv(
        output_root / "cluster_members.csv",
        ["image_path", "label", "class_name", "cluster_id", "cluster_size", "spans_classes"],
        cluster_rows,
    )
    summary_rows = [
        {"metric": "images", "value": len(paths)},
        {"metric": "candidate_pairs", "value": len(pair_rows)},
        {"metric": "clusters_including_singletons", "value": len(cluster_sizes)},
        {"metric": "non_singleton_clusters", "value": sum(size > 1 for size in cluster_sizes.values())},
        {"metric": "cross_class_clusters", "value": sum(len(labels_) > 1 for labels_ in class_per_cluster.values())},
        {"metric": "cluster_sizes_descending", "value": json.dumps(sorted(cluster_sizes.values(), reverse=True))},
        {"metric": "embedding_similarity_threshold", "value": threshold if threshold is not None else "not supported by histogram"},
        {"metric": "embedding_threshold_diagnostics", "value": json.dumps(threshold_diagnostics)},
    ]
    _write_csv(output_root / "audit_summary.csv", ["metric", "value"], summary_rows)
    commit = git_commit_id()
    with (output_root / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "git_commit": commit,
                "audit_seed": int(audit_config["seed"]),
                "split_seeds": list(config["splits"]["seeds"]),
                "config": config,
            },
            stream,
            indent=2,
        )
    _make_audit_figures(
        paths,
        pair_rows,
        pair_similarities,
        threshold,
        histogram,
        edges,
        str(threshold_diagnostics["decision"]),
        output_root,
    )
    print(
        f"Audit: images={len(paths)}, pairs={len(pair_rows)}, "
        f"clusters={len(cluster_sizes)}, cross-class clusters="
        f"{sum(len(labels_) > 1 for labels_ in class_per_cluster.values())}, "
        f"cosine threshold={threshold if threshold is not None else threshold_diagnostics['decision']}"
    )
    if skip_embeddings:
        print("NOTE: embeddings skipped; this output is only a split/hash smoke test, not the full audit.")
    create_splits(
        paths,
        labels,
        cluster_ids,
        classes,
        list(config["splits"]["seeds"]),
        int(config["splits"]["folds"]),
        float(config["splits"]["validation_fraction"]),
        output_root.parent / "splits",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--max-images-per-class", type=int)
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data_root = args.data or PROJECT_ROOT / config["data"]["root"]
    audit_dataset(
        data_root=data_root,
        output_root=args.out / "audit",
        config=config,
        max_images_per_class=args.max_images_per_class,
        skip_embeddings=args.skip_embeddings,
    )


if __name__ == "__main__":
    main()
