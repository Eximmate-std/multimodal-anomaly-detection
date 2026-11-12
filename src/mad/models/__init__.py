"""Classical anomaly detectors, kernels, and fusion methods."""

from mad.models.classical import (
    DetectorSpec,
    ModelName,
    anomaly_scores,
    deterministic_subsample,
    make_detector,
)
from mad.models.mkmad import MKMADInspiredDetector

__all__ = [
    "MKMADInspiredDetector",
    "DetectorSpec",
    "ModelName",
    "anomaly_scores",
    "deterministic_subsample",
    "make_detector",
]
