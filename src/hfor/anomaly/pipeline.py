"""End-to-end Pass 2 pipeline uniting embeddings, FAISS bank, JEPA, and structural scoring."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from hfor.anomaly.scorer import FusedAnomalyScorer
from hfor.anomaly.structural import NominalStructuralModel
from hfor.anomaly.types import (
    FusedScorerConfig,
    ObjectFusedAnomalyResult,
    Pass2PipelineManifest,
    StageTimingMs,
    StructuralConfig,
)
from hfor.embeddings.encoders import build_encoder, resolve_encoder_device
from hfor.embeddings.extractor import HierarchicalEmbeddingExtractor
from hfor.embeddings.types import EmbeddingBackend, EmbeddingConfig
from hfor.jepa.predictor import JepaPredictorRunner, train_jepa_predictor
from hfor.jepa.types import JepaConfig, JepaTrainConfig, JepaTrainMetrics
from hfor.localization.base import HierarchicalLocalizer
from hfor.localization.types import LocalizedObjectResult
from hfor.memory_bank.bank import FaissNominalMemoryBank
from hfor.memory_bank.types import MemoryBankConfig
from hfor.schema.graph import SCHEMA_VERSION


def _override_embedding_device(emb_cfg: EmbeddingConfig, device: str) -> EmbeddingConfig:
    if emb_cfg.backend == EmbeddingBackend.DINOV2:
        return emb_cfg.model_copy(
            update={"dinov2": emb_cfg.dinov2.model_copy(update={"device": device})}
        )
    return emb_cfg.model_copy(
        update={"multiscale_patch": emb_cfg.multiscale_patch.model_copy(update={"device": device})}
    )


class Pass2AnomalyPipeline:
    """Unified Pass 2 micro-anomaly pipeline for fitting, inspection, and read-only persistence."""

    def __init__(
        self,
        *,
        embedding_config: EmbeddingConfig,
        extractor: HierarchicalEmbeddingExtractor,
        memory_bank: FaissNominalMemoryBank,
        jepa_runner: JepaPredictorRunner,
        structural_model: NominalStructuralModel,
        fused_scorer: FusedAnomalyScorer,
        canvas_size: int,
        tile_scales: tuple[int, ...],
    ) -> None:
        self.embedding_config = embedding_config
        self.extractor = extractor
        self.memory_bank = memory_bank
        self.jepa_runner = jepa_runner
        self.structural_model = structural_model
        self.fused_scorer = fused_scorer
        self.canvas_size = canvas_size
        self.tile_scales = tile_scales

    @classmethod
    def fit_from_localized(
        cls,
        train_localized: Sequence[LocalizedObjectResult],
        *,
        val_localized: Sequence[LocalizedObjectResult] | None = None,
        embedding_config: EmbeddingConfig | None = None,
        bank_config: MemoryBankConfig | None = None,
        jepa_config: JepaConfig | None = None,
        jepa_train_config: JepaTrainConfig | None = None,
        structural_config: StructuralConfig | None = None,
        fused_config: FusedScorerConfig | None = None,
    ) -> tuple[Pass2AnomalyPipeline, JepaTrainMetrics]:
        """Fit memory bank, JEPA predictor, and structural model from nominal objects."""
        if not train_localized:
            msg = "Cannot fit Pass2AnomalyPipeline on an empty train_localized sequence."
            raise ValueError(msg)

        emb_cfg = embedding_config if embedding_config is not None else EmbeddingConfig()
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)

        train_bundles = [extractor.extract_object(loc) for loc in train_localized]
        val_bundles = (
            [extractor.extract_object(loc) for loc in val_localized]
            if val_localized is not None
            else None
        )
        all_nominal_localized = (
            [*train_localized, *val_localized]
            if val_localized is not None
            else list(train_localized)
        )
        all_nominal_bundles = (
            [*train_bundles, *val_bundles] if val_bundles is not None else list(train_bundles)
        )

        first = train_localized[0]
        canvas_size = first.canonical_crop.transform.canvas_size
        tile_scales = first.tile_grid.scales

        memory_bank = FaissNominalMemoryBank.fit(
            all_nominal_bundles,
            embedding_config=emb_cfg,
            config=bank_config,
            canvas_size=canvas_size,
            tile_scales=tile_scales,
        )

        has_child_nodes = any(len(b.node_embeddings) > 1 for b in train_bundles)
        effective_jepa_train_cfg = (
            jepa_train_config if jepa_train_config is not None else JepaTrainConfig()
        )
        if not has_child_nodes and not effective_jepa_train_cfg.allow_empty_targets:
            effective_jepa_train_cfg = effective_jepa_train_cfg.model_copy(
                update={"allow_empty_targets": True}
            )

        jepa_runner, jepa_metrics = train_jepa_predictor(
            train_bundles,
            val_bundles=val_bundles,
            jepa_config=jepa_config,
            train_config=effective_jepa_train_cfg,
            embedding_config=emb_cfg,
        )

        structural_model = NominalStructuralModel.fit(
            [loc.graph for loc in all_nominal_localized],
            canonical_crops=[loc.canonical_crop for loc in all_nominal_localized],
            config=structural_config,
        )
        fused_scorer = FusedAnomalyScorer(config=fused_config)

        pipeline = cls(
            embedding_config=emb_cfg,
            extractor=extractor,
            memory_bank=memory_bank,
            jepa_runner=jepa_runner,
            structural_model=structural_model,
            fused_scorer=fused_scorer,
            canvas_size=canvas_size,
            tile_scales=tile_scales,
        )
        return pipeline, jepa_metrics

    def inspect_localized(
        self,
        localized: LocalizedObjectResult,
        *,
        inline_vectors: bool = False,
        include_predicted_ref: bool = False,
    ) -> ObjectFusedAnomalyResult:
        """Run embedding extraction, memory bank, JEPA, structural, and fused scoring."""
        t0 = time.perf_counter()
        bundle = self.extractor.extract_object(localized)
        t1 = time.perf_counter()

        image_size = (localized.graph.image_width, localized.graph.image_height)
        mem_res = self.memory_bank.score_bundle(
            bundle,
            canonical_crop=localized.canonical_crop,
            image_size=image_size,
        )
        t2 = time.perf_counter()

        jepa_res = self.jepa_runner.score_bundle(
            bundle,
            canonical_crop=localized.canonical_crop,
            image_size=image_size,
            include_predicted_ref=include_predicted_ref,
        )
        t3 = time.perf_counter()

        struct_res = self.structural_model.score_graph(
            localized.graph,
            canonical_crop=localized.canonical_crop,
            image_size=image_size,
        )
        t4 = time.perf_counter()

        prelim_timing = StageTimingMs(
            embedding_ms=(t1 - t0) * 1000.0,
            memory_bank_ms=(t2 - t1) * 1000.0,
            jepa_ms=(t3 - t2) * 1000.0,
            structural_ms=(t4 - t3) * 1000.0,
            fusion_ms=0.0,
        )
        fused = self.fused_scorer.score(
            localized,
            bundle=bundle,
            memory_result=mem_res,
            jepa_result=jepa_res,
            structural_result=struct_res,
            inline_vectors=inline_vectors,
            timing_ms=prelim_timing,
        )
        t5 = time.perf_counter()
        final_timing = StageTimingMs(
            embedding_ms=prelim_timing.embedding_ms,
            memory_bank_ms=prelim_timing.memory_bank_ms,
            jepa_ms=prelim_timing.jepa_ms,
            structural_ms=prelim_timing.structural_ms,
            fusion_ms=(t5 - t4) * 1000.0,
        )
        return ObjectFusedAnomalyResult(
            graph=fused.graph,
            node_scores=fused.node_scores,
            missing_slots=fused.missing_slots,
            max_fused_score=fused.max_fused_score,
            max_memory_score=fused.max_memory_score,
            max_jepa_score=fused.max_jepa_score,
            max_structural_score=fused.max_structural_score,
            is_anomalous=fused.is_anomalous,
            primary_anomaly_type=fused.primary_anomaly_type,
            canonical_fused_map=fused.canonical_fused_map,
            image_fused_map=fused.image_fused_map,
            canonical_mem_map=fused.canonical_mem_map,
            canonical_jepa_map=fused.canonical_jepa_map,
            canonical_struct_map=fused.canonical_struct_map,
            anomalous_tile_bboxes=fused.anomalous_tile_bboxes,
            localized_defect_bboxes=fused.localized_defect_bboxes,
            timing_ms=final_timing,
        )

    def inspect_scene(
        self,
        image_rgb: NDArray[np.uint8],
        localizer: HierarchicalLocalizer,
        *,
        source_image_id: str = "scene",
        inline_vectors: bool = False,
    ) -> tuple[list[LocalizedObjectResult], list[ObjectFusedAnomalyResult]]:
        """Localize all parent objects in ``image_rgb`` and run Pass 2 fused inspection."""
        scene = localizer.localize_scene(image_rgb, source_image_id=source_image_id)
        localized_list = list(scene.objects)
        fused_list = [
            self.inspect_localized(obj, inline_vectors=inline_vectors) for obj in localized_list
        ]
        return localized_list, fused_list

    def save(self, output_dir: Path) -> Path:
        """Persist the full Pass 2 pipeline under ``output_dir``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        self.memory_bank.save(output_dir / "bank")
        self.jepa_runner.save(output_dir / "jepa")
        self.structural_model.save(output_dir / "structural_model.json")

        manifest = Pass2PipelineManifest(
            schema_version=SCHEMA_VERSION,
            embedding_config=self.embedding_config,
            fused_config=self.fused_scorer.config,
            canvas_size=self.canvas_size,
            tile_scales=self.tile_scales,
        )
        manifest_path = output_dir / "pipeline_manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return manifest_path

    @classmethod
    def load(cls, model_dir: Path, *, device: str = "auto") -> Pass2AnomalyPipeline:
        """Load a persisted ``Pass2AnomalyPipeline`` from ``model_dir`` (read-only safe)."""
        manifest_path = model_dir / "pipeline_manifest.json"
        if not manifest_path.is_file():
            msg = f"Pipeline manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)
        manifest = Pass2PipelineManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        resolved_device = str(resolve_encoder_device(device))
        emb_cfg = _override_embedding_device(manifest.embedding_config, resolved_device)
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)
        memory_bank = FaissNominalMemoryBank.load(model_dir / "bank")
        jepa_runner = JepaPredictorRunner.load(model_dir / "jepa", device=resolved_device)
        structural_model = NominalStructuralModel.load(model_dir / "structural_model.json")
        fused_scorer = FusedAnomalyScorer(config=manifest.fused_config)

        return cls(
            embedding_config=emb_cfg,
            extractor=extractor,
            memory_bank=memory_bank,
            jepa_runner=jepa_runner,
            structural_model=structural_model,
            fused_scorer=fused_scorer,
            canvas_size=manifest.canvas_size,
            tile_scales=manifest.tile_scales,
        )
