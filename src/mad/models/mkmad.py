"""Scalable MKMAD-inspired fuzzy-rough multimodal anomaly detector.

This is an explicitly approximate research prototype, not a paper-faithful
implementation of Hu et al. (MKMAD). It adapts the published KFRAD fuzzy
rough operators from attribute blocks to modality blocks and sparsifies the
reference-space approximations with anchor k-neighbour graphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

TNorm = Literal["minimum", "product", "lukasiewicz"]


def _validate_blocks(blocks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if len(blocks) < 2:
        raise ValueError("At least two modality blocks are required")
    result: dict[str, np.ndarray] = {}
    n_rows: int | None = None
    for name, values in blocks.items():
        matrix = np.asarray(values, dtype=np.float64)
        if not name or matrix.ndim != 2 or matrix.shape[1] == 0:
            raise ValueError(f"Invalid feature block: {name!r}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Feature block {name!r} contains non-finite values")
        if n_rows is None:
            n_rows = matrix.shape[0]
        elif matrix.shape[0] != n_rows:
            raise ValueError("All modality blocks must have the same row count")
        result[name] = matrix
    if n_rows is None or n_rows < 3:
        raise ValueError("At least three aligned rows are required")
    return result


def _median_squared_distance(
    X: np.ndarray, *, random_state: int, max_pairs: int = 20_000
) -> float:
    """Estimate an RBF bandwidth from train-reference pairs only."""
    rng = np.random.default_rng(random_state)
    n_rows = X.shape[0]
    n_pairs = min(max_pairs, max(1, n_rows * (n_rows - 1) // 2))
    left = rng.integers(0, n_rows, size=n_pairs)
    right = rng.integers(0, n_rows, size=n_pairs)
    different = left != right
    left = left[different]
    right = right[different]
    if left.size == 0:
        return 1.0
    distances = np.sum(np.square(X[left] - X[right]), axis=1)
    positive = distances[distances > 1e-12]
    return float(np.median(positive)) if positive.size else 1.0


def _rbf_similarity(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    distances = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-distances / gamma).astype(np.float32, copy=False)


def _fuse_tnorm(relations: list[np.ndarray], t_norm: TNorm) -> np.ndarray:
    if not relations:
        raise ValueError("At least one relation is required for T-norm fusion")
    if t_norm == "minimum":
        return np.minimum.reduce(relations)
    if t_norm == "product":
        return np.multiply.reduce(relations)
    if t_norm == "lukasiewicz":
        total = np.add.reduce(relations, dtype=np.float32)
        return np.maximum(total - (len(relations) - 1), 0.0)
    raise ValueError(f"Unsupported T-norm: {t_norm}")


def _fuzzy_s_conorm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """KFRAD fuzzy S-operator used in its lower-approximation expression."""
    value = (
        a
        + b
        - a * b
        + np.sqrt(np.maximum(2.0 * a - np.square(a), 0.0))
        * np.sqrt(np.maximum(2.0 * b - np.square(b), 0.0))
    )
    return np.minimum(value, 1.0)


def _fuzzy_t_norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """KFRAD fuzzy T-operator used in its upper-approximation expression."""
    value = a * b - np.sqrt(np.maximum(1.0 - np.square(a), 0.0)) * np.sqrt(
        np.maximum(1.0 - np.square(b), 0.0)
    )
    return np.maximum(value, 0.0)


@dataclass(frozen=True)
class _ModalityGraph:
    neighbour_indices: np.ndarray
    relation_values: np.ndarray
    anchor_indices: np.ndarray


class MKMADInspiredDetector:
    """Sparse-anchor, multi-kernel fuzzy-rough anomaly scoring prototype.

    Each modality receives its own Gaussian fuzzy similarity relation. For a
    target modality, the condition relation is the selected T-norm fusion of
    all remaining modalities. KFRAD-style fuzzy lower/upper approximation
    operators are evaluated on a sparse k-neighbour graph for sampled anchors.

    The approximation is deliberately named "inspired": the accessible
    MKMAD abstract does not expose enough equations to claim exact reproduction.
    """

    def __init__(
        self,
        *,
        t_norm: TNorm = "minimum",
        max_reference_rows: int = 1_000,
        n_anchors: int = 128,
        n_neighbors: int = 20,
        batch_size: int = 128,
        random_state: int = 42,
    ) -> None:
        if t_norm not in ("minimum", "product", "lukasiewicz"):
            raise ValueError(f"Unsupported T-norm: {t_norm}")
        if max_reference_rows < 3 or n_anchors < 1 or n_neighbors < 1:
            raise ValueError("Reference, anchor, and neighbour counts must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.t_norm = t_norm
        self.max_reference_rows = max_reference_rows
        self.n_anchors = n_anchors
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.random_state = random_state
        self.is_fitted_ = False

    def fit(self, modality_blocks: dict[str, np.ndarray]) -> MKMADInspiredDetector:
        """Fit reference kernels and leave-one-modality-out fuzzy graphs."""
        blocks = _validate_blocks(modality_blocks)
        n_rows = next(iter(blocks.values())).shape[0]
        rng = np.random.default_rng(self.random_state)
        n_reference = min(n_rows, self.max_reference_rows)
        indices = np.sort(
            rng.choice(n_rows, size=n_reference, replace=False)
            if n_reference < n_rows
            else np.arange(n_rows)
        )
        self.modalities_ = tuple(blocks)
        self.reference_ = {
            name: values[indices].copy() for name, values in blocks.items()
        }
        self.n_reference_ = n_reference
        self.gamma_ = {
            name: _median_squared_distance(
                values, random_state=self.random_state + position
            )
            for position, (name, values) in enumerate(self.reference_.items())
        }
        reference_relations = {
            name: _rbf_similarity(values, values, self.gamma_[name])
            for name, values in self.reference_.items()
        }
        self.graphs_: dict[str, _ModalityGraph] = {}
        n_anchors = min(self.n_anchors, n_reference)
        n_neighbors = min(self.n_neighbors, n_reference - 1)
        anchor_indices = np.sort(
            rng.choice(n_reference, size=n_anchors, replace=False)
            if n_anchors < n_reference
            else np.arange(n_reference)
        )

        for target_modality in self.modalities_:
            condition_relations = [
                relation
                for name, relation in reference_relations.items()
                if name != target_modality
            ]
            fused = _fuse_tnorm(condition_relations, self.t_norm)
            anchor_relation = fused[anchor_indices].copy()
            anchor_relation[np.arange(n_anchors), anchor_indices] = -np.inf
            neighbour_indices = np.argpartition(
                -anchor_relation, kth=n_neighbors - 1, axis=1
            )[:, :n_neighbors]
            neighbour_values = np.take_along_axis(
                fused[anchor_indices], neighbour_indices, axis=1
            )
            order = np.argsort(-neighbour_values, axis=1, kind="stable")
            neighbour_indices = np.take_along_axis(neighbour_indices, order, axis=1)
            neighbour_values = np.take_along_axis(neighbour_values, order, axis=1)
            self.graphs_[target_modality] = _ModalityGraph(
                neighbour_indices=neighbour_indices.astype(np.int32),
                relation_values=neighbour_values.astype(np.float32),
                anchor_indices=anchor_indices.astype(np.int32),
            )
        self.is_fitted_ = True
        return self

    def score_samples(
        self, modality_blocks: dict[str, np.ndarray], *, return_components: bool = False
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return anomaly scores; larger values indicate weaker cross-modal support."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit before score_samples")
        blocks = _validate_blocks(modality_blocks)
        if tuple(blocks) != self.modalities_:
            raise ValueError("Scoring modality names and order must match fit")
        n_rows = next(iter(blocks.values())).shape[0]
        scores = np.zeros(n_rows, dtype=np.float64)
        components = {
            name: np.zeros(n_rows, dtype=np.float64) for name in self.modalities_
        }

        for start in range(0, n_rows, self.batch_size):
            stop = min(start + self.batch_size, n_rows)
            kernels = {
                name: _rbf_similarity(
                    blocks[name][start:stop], self.reference_[name], self.gamma_[name]
                )
                for name in self.modalities_
            }
            for modality in self.modalities_:
                graph = self.graphs_[modality]
                own_similarity = kernels[modality]
                neighbour_membership = own_similarity[:, graph.neighbour_indices]
                relation = graph.relation_values[None, :, :]
                complement = 1.0 - relation
                lower_terms = _fuzzy_s_conorm(complement, neighbour_membership)
                upper_terms = _fuzzy_t_norm(relation, neighbour_membership)
                lower = np.min(lower_terms, axis=2).sum(axis=1)
                upper = np.max(upper_terms, axis=2).sum(axis=1)
                accuracy = np.divide(
                    lower,
                    upper,
                    out=np.zeros_like(lower),
                    where=upper > 1e-12,
                )
                accuracy = np.clip(accuracy, 0.0, 1.0)
                granule_cardinality = np.mean(own_similarity, axis=1)
                cardinality_weight = np.power(granule_cardinality, 1.0 / 3.0)
                sparsity_weight = 1.0 - cardinality_weight
                granule_anomaly_extent = 1.0 - accuracy * granule_cardinality
                component = granule_anomaly_extent * sparsity_weight
                components[modality][start:stop] = component
            batch_score = np.mean(
                np.column_stack(
                    [components[name][start:stop] for name in self.modalities_]
                ),
                axis=1,
            )
            scores[start:stop] = batch_score

        if return_components:
            return scores, components
        return scores

    def get_params(self) -> dict[str, object]:
        """Return constructor parameters for experiment manifests."""
        return {
            "t_norm": self.t_norm,
            "max_reference_rows": self.max_reference_rows,
            "n_anchors": self.n_anchors,
            "n_neighbors": self.n_neighbors,
            "batch_size": self.batch_size,
            "random_state": self.random_state,
        }
