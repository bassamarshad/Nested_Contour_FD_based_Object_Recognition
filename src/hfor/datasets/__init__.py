"""Deterministic synthetic golden/anomaly assembly generators and loaders."""

from hfor.datasets.archetypes import (
    ARCHETYPES,
    AssemblyArchetype,
    AssemblyType,
    NodeBlueprint,
    NodePolarity,
    ShapeDefectKind,
    ShapeKind,
    apply_shape_defect,
    build_local_polygon,
    get_archetype,
    list_archetypes,
)
from hfor.datasets.generator import (
    GENERATOR_VERSION,
    PASS1_ANOMALY_TYPES,
    GeneratedSample,
    RenderConfig,
    generate_dataset,
    generate_sample,
    make_default_anomaly_spec,
)
from hfor.datasets.loader import (
    iter_dataset,
    load_image_file,
    load_manifest,
    load_sample,
)

__all__ = [
    "ARCHETYPES",
    "GENERATOR_VERSION",
    "PASS1_ANOMALY_TYPES",
    "AssemblyArchetype",
    "AssemblyType",
    "GeneratedSample",
    "NodeBlueprint",
    "NodePolarity",
    "RenderConfig",
    "ShapeDefectKind",
    "ShapeKind",
    "apply_shape_defect",
    "build_local_polygon",
    "generate_dataset",
    "generate_sample",
    "get_archetype",
    "iter_dataset",
    "list_archetypes",
    "load_image_file",
    "load_manifest",
    "load_sample",
    "make_default_anomaly_spec",
]
