"""Unified DescriptorPayload assembly for Pass 1 hierarchy nodes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.descriptors.contour_utils import ContourLike
from hfor.descriptors.efd import compute_efd_invariants
from hfor.descriptors.geometric import compute_geometric_features
from hfor.descriptors.persoon_fu import compute_persoon_fu
from hfor.schema.graph import DescriptorPayload


class DescriptorConfig(BaseModel):
    """Configuration controlling Pass 1 contour descriptor extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    efd_harmonics: int = Field(default=10, ge=2, le=64)
    persoon_fu_harmonics: int = Field(default=10, ge=2, le=64)
    resample_points: int = Field(default=128, ge=32, le=1024)

    @model_validator(mode="after")
    def _validate_nyquist_budget(self) -> DescriptorConfig:
        min_points = 2 * self.persoon_fu_harmonics + 3
        if self.resample_points < min_points:
            msg = (
                f"resample_points ({self.resample_points}) must be >= "
                f"2 * persoon_fu_harmonics + 3 ({min_points})."
            )
            raise ValueError(msg)
        return self


def compute_descriptor_payload(
    contour: ContourLike,
    config: DescriptorConfig | None = None,
) -> DescriptorPayload:
    """Compute a complete, pose-invariant ``DescriptorPayload`` for ``contour``."""
    cfg = config if config is not None else DescriptorConfig()
    efd = compute_efd_invariants(contour, harmonics=cfg.efd_harmonics)
    persoon_fu = compute_persoon_fu(
        contour,
        harmonics=cfg.persoon_fu_harmonics,
        num_points=cfg.resample_points,
    )
    geom = compute_geometric_features(contour)

    efd_tuple = tuple(float(v) for v in efd)
    pf_tuple = tuple(float(v) for v in persoon_fu)
    raw_vector = (
        efd_tuple
        + pf_tuple
        + (geom.circularity, geom.solidity, geom.eccentricity, geom.aspect_ratio)
        + geom.hu_moments
    )

    return DescriptorPayload(
        efd_coefficients=efd_tuple,
        persoon_fu=pf_tuple,
        geometric_moments=geom,
        raw_vector=raw_vector,
    )
