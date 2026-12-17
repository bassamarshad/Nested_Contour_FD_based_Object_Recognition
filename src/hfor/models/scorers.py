"""Per-slot statistical anomaly scorers (Mahalanobis, Isolation Forest, One-Class SVM)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


class StatisticalScorerConfig(BaseModel):
    """Configuration for regularized per-slot statistical anomaly modeling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sigma_floor: float = Field(default=0.015, gt=0.0, allow_inf_nan=False)
    ridge_alpha: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    mahalanobis_sigma_multiplier: float = Field(default=3.5, gt=0.0, allow_inf_nan=False)
    mahalanobis_min_threshold: float = Field(default=6.3, gt=0.0, allow_inf_nan=False)
    iforest_n_estimators: int = Field(default=100, ge=8, le=500)
    iforest_contamination: float = Field(default=0.01, gt=0.0, lt=0.5, allow_inf_nan=False)
    iforest_margin: float = Field(default=0.04, ge=0.0, allow_inf_nan=False)
    ocsvm_nu: float = Field(default=0.05, gt=0.0, lt=0.5, allow_inf_nan=False)
    ocsvm_gamma: float | Literal["scale", "auto"] = 0.025
    ocsvm_margin: float = Field(default=0.07, ge=0.0, allow_inf_nan=False)
    zero_var_jitter_std: float = Field(default=0.45, gt=0.0, allow_inf_nan=False)
    zero_var_augment_count: int = Field(default=12, ge=4, le=128)
    min_fit_samples: int = Field(default=32, ge=8, le=256)
    random_state: int = 42


class SlotScorerParameters(BaseModel):
    """JSON-serializable state for a fitted per-slot statistical scorer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_dim: int = Field(gt=0)
    sample_count: int = Field(ge=1)
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    precision_matrix: tuple[tuple[float, ...], ...]
    mahalanobis_threshold: float = Field(gt=0.0, allow_inf_nan=False)
    iforest_threshold: float = Field(allow_inf_nan=False)
    ocsvm_threshold: float = Field(allow_inf_nan=False)
    training_vectors: tuple[tuple[float, ...], ...]
    config: StatisticalScorerConfig = Field(default_factory=StatisticalScorerConfig)


class SlotScoreOutput(BaseModel):
    """Per-slot statistical scorer output for a single node feature vector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mahalanobis_distance: float = Field(ge=0.0, allow_inf_nan=False)
    isolation_forest_score: float = Field(allow_inf_nan=False)
    ocsvm_score: float = Field(allow_inf_nan=False)
    mahalanobis_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    iforest_anomalous: bool
    ocsvm_anomalous: bool


def _build_fit_matrix(
    z_train: NDArray[np.float64],
    cfg: StatisticalScorerConfig,
) -> NDArray[np.float64]:
    """Augment small/zero-variance standardized training clouds deterministically."""
    n_samples, dim = z_train.shape
    max_std = float(np.max(np.std(z_train, axis=0))) if n_samples > 1 else 0.0
    if n_samples >= cfg.min_fit_samples and max_std >= 1e-6:
        return z_train

    rng = np.random.default_rng(cfg.random_state)
    aug_rows: list[NDArray[np.float64]] = [z_train]
    target_total = max(cfg.min_fit_samples, n_samples + cfg.zero_var_augment_count)
    n_needed = max(target_total - n_samples, cfg.zero_var_augment_count)
    for idx in range(n_needed):
        base = z_train[idx % n_samples]
        noise = rng.normal(0.0, cfg.zero_var_jitter_std, size=dim)
        aug_rows.append((base + noise).reshape(1, dim))
    return np.vstack(aug_rows).astype(np.float64)


def _with_radial_feature(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Append scaled L2 norm so IsolationForest isolates high-D localized spikes."""
    radial = np.linalg.norm(z, axis=1, keepdims=True) / math.sqrt(max(z.shape[1], 1))
    return np.hstack((z, radial)).astype(np.float64)


class SlotStatisticalScorer:
    """Combined Mahalanobis, Isolation Forest, and One-Class SVM scorer for one slot."""

    def __init__(
        self,
        params: SlotScorerParameters,
        mean: NDArray[np.float64],
        scale: NDArray[np.float64],
        precision: NDArray[np.float64],
        iforest: IsolationForest,
        ocsvm: OneClassSVM,
    ) -> None:
        self._params = params
        self._mean = mean
        self._scale = scale
        self._precision = precision
        self._iforest = iforest
        self._ocsvm = ocsvm

    @property
    def parameters(self) -> SlotScorerParameters:
        """Return the immutable JSON-serializable scorer parameters."""
        return self._params

    @classmethod
    def fit(
        cls,
        samples: NDArray[np.float64],
        *,
        config: StatisticalScorerConfig | None = None,
        scale_floor: NDArray[np.float64] | None = None,
    ) -> SlotStatisticalScorer:
        """Fit Mahalanobis, Isolation Forest, and One-Class SVM on ``(N, D)`` samples."""
        cfg = config if config is not None else StatisticalScorerConfig()
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            msg = f"samples must have shape (N >= 1, D >= 1), got {arr.shape}."
            raise ValueError(msg)
        if not np.all(np.isfinite(arr)):
            msg = "samples contains non-finite values."
            raise ValueError(msg)

        n_samples, dim = arr.shape
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0, ddof=0) if n_samples > 1 else np.zeros(dim, dtype=np.float64)
        floor_vec = (
            np.asarray(scale_floor, dtype=np.float64)
            if scale_floor is not None
            else np.full(dim, cfg.sigma_floor, dtype=np.float64)
        )
        if floor_vec.shape != (dim,):
            msg = f"scale_floor must have shape ({dim},), got {floor_vec.shape}."
            raise ValueError(msg)

        scale = np.maximum(std, floor_vec)
        z_train = (arr - mean) / scale

        if n_samples >= 3 and bool(np.any(np.var(z_train, axis=0) > 1e-10)):
            lw = LedoitWolf(assume_centered=True)
            lw.fit(z_train)
            emp_cov = np.asarray(lw.covariance_, dtype=np.float64)
            cov = (1.0 - cfg.ridge_alpha) * emp_cov + cfg.ridge_alpha * np.eye(
                dim, dtype=np.float64
            )
        else:
            cov = np.eye(dim, dtype=np.float64)

        precision = np.linalg.inv(cov + 1e-6 * np.eye(dim, dtype=np.float64))
        precision = 0.5 * (precision + precision.T)

        z_fit = _build_fit_matrix(z_train, cfg)
        z_fit_if = _with_radial_feature(z_fit)
        z_train_if = _with_radial_feature(z_train)
        iforest = IsolationForest(
            n_estimators=cfg.iforest_n_estimators,
            contamination=cfg.iforest_contamination,
            random_state=cfg.random_state,
        )
        iforest.fit(z_fit_if)

        ocsvm = OneClassSVM(
            kernel="rbf",
            nu=cfg.ocsvm_nu,
            gamma=cfg.ocsvm_gamma,
        )
        ocsvm.fit(z_fit)

        quad = np.sum((z_train @ precision) * z_train, axis=1)
        train_mahal = np.sqrt(np.maximum(0.0, quad))
        mahal_std = float(np.std(train_mahal)) if n_samples > 1 else 0.0
        mahal_thresh = max(
            cfg.mahalanobis_min_threshold,
            float(np.max(train_mahal)) + cfg.mahalanobis_sigma_multiplier * max(mahal_std, 0.35),
        )

        train_if = -np.asarray(iforest.decision_function(z_train_if), dtype=np.float64)
        if_thresh = float(np.quantile(train_if, 0.95)) + cfg.iforest_margin

        train_svm = -np.asarray(ocsvm.decision_function(z_train), dtype=np.float64)
        svm_thresh = float(np.quantile(train_svm, 0.95)) + cfg.ocsvm_margin

        params = SlotScorerParameters(
            feature_dim=dim,
            sample_count=n_samples,
            mean=tuple(float(v) for v in mean),
            scale=tuple(float(v) for v in scale),
            precision_matrix=tuple(tuple(float(c) for c in row) for row in precision),
            mahalanobis_threshold=float(mahal_thresh),
            iforest_threshold=float(if_thresh),
            ocsvm_threshold=float(svm_thresh),
            training_vectors=tuple(tuple(float(c) for c in row) for row in z_train),
            config=cfg,
        )
        return cls(params, mean, scale, precision, iforest, ocsvm)

    @classmethod
    def from_parameters(cls, params: SlotScorerParameters) -> SlotStatisticalScorer:
        """Reconstruct a deterministic ``SlotStatisticalScorer`` from JSON parameters."""
        cfg = params.config
        mean = np.asarray(params.mean, dtype=np.float64)
        scale = np.asarray(params.scale, dtype=np.float64)
        precision = np.asarray(params.precision_matrix, dtype=np.float64)
        z_train = np.asarray(params.training_vectors, dtype=np.float64)
        if z_train.ndim != 2 or z_train.shape[1] != params.feature_dim:
            msg = "Corrupt training_vectors shape in SlotScorerParameters."
            raise ValueError(msg)

        z_fit = _build_fit_matrix(z_train, cfg)
        z_fit_if = _with_radial_feature(z_fit)
        iforest = IsolationForest(
            n_estimators=cfg.iforest_n_estimators,
            contamination=cfg.iforest_contamination,
            random_state=cfg.random_state,
        )
        iforest.fit(z_fit_if)

        ocsvm = OneClassSVM(
            kernel="rbf",
            nu=cfg.ocsvm_nu,
            gamma=cfg.ocsvm_gamma,
        )
        ocsvm.fit(z_fit)
        return cls(params, mean, scale, precision, iforest, ocsvm)

    def score(self, feature_vector: NDArray[np.float64]) -> SlotScoreOutput:
        """Score a single 1D shape feature vector against this slot's nominal distribution."""
        vec = np.asarray(feature_vector, dtype=np.float64)
        if vec.shape != (self._params.feature_dim,):
            msg = f"Expected feature vector of length {self._params.feature_dim}, got {vec.shape}."
            raise ValueError(msg)
        if not np.all(np.isfinite(vec)):
            msg = "feature_vector contains non-finite values."
            raise ValueError(msg)

        z = (vec - self._mean) / self._scale
        quad = float(z @ self._precision @ z)
        mahal = math.sqrt(max(0.0, quad))
        z_row = z.reshape(1, -1)
        z_row_if = _with_radial_feature(z_row)
        if_score = float(-self._iforest.decision_function(z_row_if)[0])
        svm_score = float(-self._ocsvm.decision_function(z_row)[0])

        return SlotScoreOutput(
            mahalanobis_distance=mahal,
            isolation_forest_score=if_score,
            ocsvm_score=svm_score,
            mahalanobis_ratio=mahal / self._params.mahalanobis_threshold,
            iforest_anomalous=if_score > self._params.iforest_threshold,
            ocsvm_anomalous=svm_score > self._params.ocsvm_threshold,
        )
