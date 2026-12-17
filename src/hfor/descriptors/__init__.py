"""Vectorized classical shape descriptors and Procrustes alignment."""

from hfor.descriptors.contour_utils import (
    ContourLike,
    as_contour_xy,
    ensure_ccw,
    resample_contour,
    signed_polygon_area,
)
from hfor.descriptors.efd import (
    compute_efd_dc_locus,
    compute_efd_invariants,
    compute_efd_matrix,
    reconstruct_from_efd,
)
from hfor.descriptors.geometric import compute_geometric_features, normalized_min_area_rect
from hfor.descriptors.payload import DescriptorConfig, compute_descriptor_payload
from hfor.descriptors.persoon_fu import (
    compute_persoon_fu,
    compute_persoon_fu_spectrum,
    persoon_fu_distance,
)
from hfor.descriptors.procrustes import ProcrustesResult, procrustes_align

__all__ = [
    "ContourLike",
    "DescriptorConfig",
    "ProcrustesResult",
    "as_contour_xy",
    "compute_descriptor_payload",
    "compute_efd_dc_locus",
    "compute_efd_invariants",
    "compute_efd_matrix",
    "compute_geometric_features",
    "compute_persoon_fu",
    "compute_persoon_fu_spectrum",
    "ensure_ccw",
    "normalized_min_area_rect",
    "persoon_fu_distance",
    "procrustes_align",
    "reconstruct_from_efd",
    "resample_contour",
    "signed_polygon_area",
]
