"""Classical image preprocessing, RETR_TREE extraction, and pose canonicalization."""

from hfor.extraction.canonicalize import (
    CanonicalizationConfig,
    CanonicalizationMode,
    canonicalize_parent_pose,
    compute_oriented_pose,
    compute_relative_geometry,
    normalize_angle_deg,
    warp_to_canonical_frame,
)
from hfor.extraction.contour_tree import (
    ContourNode,
    ContourTree,
    ContourTreeConfig,
    extract_contour_trees,
)
from hfor.extraction.pipeline import (
    EXTRACTOR_VERSION,
    ExtractionConfig,
    extract_all_hierarchy_graphs,
    extract_hierarchy_graph,
)
from hfor.extraction.preprocess import (
    PreprocessConfig,
    PreprocessResult,
    ThresholdMethod,
    preprocess_image,
    to_grayscale_uint8,
)

__all__ = [
    "EXTRACTOR_VERSION",
    "CanonicalizationConfig",
    "CanonicalizationMode",
    "ContourNode",
    "ContourTree",
    "ContourTreeConfig",
    "ExtractionConfig",
    "PreprocessConfig",
    "PreprocessResult",
    "ThresholdMethod",
    "canonicalize_parent_pose",
    "compute_oriented_pose",
    "compute_relative_geometry",
    "extract_all_hierarchy_graphs",
    "extract_contour_trees",
    "extract_hierarchy_graph",
    "normalize_angle_deg",
    "preprocess_image",
    "to_grayscale_uint8",
    "warp_to_canonical_frame",
]
