"""Dataset sample and manifest schema contracts."""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    MetadataScalar,
)

DatasetSplit: TypeAlias = Literal["golden", "nominal_val", "anomaly_test"]


class AnomalySpec(BaseModel):
    """Specification for injecting a deterministic synthetic micro-anomaly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_type: AnomalyType
    target_slot_id: str = Field(min_length=1)
    severity: AnomalySeverity = AnomalySeverity.MODERATE
    parameters: dict[str, MetadataScalar] = Field(default_factory=dict)


class SampleRecord(BaseModel):
    """Ground-truth annotation record for a single synthetic or captured sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    split: DatasetSplit
    assembly_type: str = Field(min_length=1)
    seed: int
    image_relpath: str | None = None
    graph_relpath: str | None = None
    is_anomalous: bool = False
    injected_anomalies: tuple[AnomalySpec, ...] = ()
    expected_graph: HierarchyGraph
    anomaly_regions: tuple[BoundingBox, ...] = ()


class SampleIndexEntry(BaseModel):
    """Lightweight index entry stored inside ``DatasetManifest``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    split: DatasetSplit
    assembly_type: str = Field(min_length=1)
    seed: int
    is_anomalous: bool
    anomaly_types: tuple[AnomalyType, ...] = ()
    image_relpath: str = Field(min_length=1)
    record_relpath: str = Field(min_length=1)
    graph_relpath: str = Field(min_length=1)


class DatasetManifest(BaseModel):
    """Top-level manifest describing a generated or mounted dataset directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    dataset_name: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    base_seed: int
    assembly_types: tuple[str, ...] = Field(min_length=1)
    sample_count: int = Field(ge=0)
    golden_count: int = Field(ge=0)
    nominal_val_count: int = Field(ge=0)
    anomaly_count: int = Field(ge=0)
    samples: tuple[SampleIndexEntry, ...] = ()

    @model_validator(mode="after")
    def _validate_counts(self) -> DatasetManifest:
        if self.sample_count != len(self.samples):
            msg = (
                f"sample_count ({self.sample_count}) does not match "
                f"len(samples) ({len(self.samples)})."
            )
            raise ValueError(msg)
        split_total = self.golden_count + self.nominal_val_count + self.anomaly_count
        if split_total != self.sample_count:
            msg = f"Split counts sum to {split_total}, expected sample_count={self.sample_count}."
            raise ValueError(msg)
        return self
