# Phase 3 Implementation Plan: Dense Self-Supervised Visual Embeddings & FAISS Nominal Memory Bank

## Objective & Scope

### In Scope

Build `src/hfor/embeddings/` and `src/hfor/memory_bank/` for Pass 2 (`secondpass`) to extract dense self-supervised node and multi-scale patch embeddings inside canonicalized parent frames and score appearance/surface micro-anomalies ($S_{\text{mem}}$) against per-archetype, per-slot, and spatially grounded FAISS nominal memory banks—while preserving 100% wire compatibility with the frozen `HierarchyGraph` (`schema_version = "1.0.0"`) contract in `src/hfor/schema/` (zero schema edits, zero new third-party dependencies):

- **Embedding Contracts & Configuration (`src/hfor/embeddings/types.py`)**:
  - Frozen Pydantic v2 models and typed NumPy containers:
    - `EmbeddingBackend(StrEnum)`: `"dinov2"`, `"multiscale_patch"`.
    - `NodeExtractionMode(StrEnum)`: `"dense_mask_pool"`, `"focused_crop"`, `"hybrid"` (default `"hybrid"`).
    - `Dinov2Config` / `MultiScalePatchConfig` / `EmbeddingConfig`: encoder selection, `model_name` (default `"vit_small_patch14_dinov2.lvd142m"`), `input_size` (divisible by `patch_size=14`, e.g., `224`, `336`, `448`, `518`), `layer` (default `"final_norm"`), `pretrained=False`, `checkpoint_path: Path | None`, `model_dir: Path = Path("/models")`, `local_files_only: bool = True`, `device: str = "auto"`, `use_fp16_on_cuda: bool = True`, `batch_size: int = 16`, `normalize_embeddings: bool = True`, `node_extraction_mode`, `inline_vectors: bool = False`, and `init_seed: int = 42`.
    - `DenseFeatureOutput`: batched `global_tokens: NDArray[np.float32]` (`(B, D)`), dense `patch_grids: NDArray[np.float32]` (`(B, H_p, W_p, D)`), `patch_size: int`, `model_name: str`, `layer: str`.
    - `NodeEmbedding`: `node_id`, `slot_id`, `class_label`, `depth`, `relative_center: Point2D`, `vector: NDArray[np.float32]` (`(D,)`), `embedding_ref: EmbeddingRef`.
    - `TileEmbedding`: `spec: PatchTileSpec`, `vector: NDArray[np.float32]` (`(D,)`), `embedding_ref: EmbeddingRef`.
    - `ObjectEmbeddingBundle`: `graph_id`, `source_image_id`, `object_class`, `parent_node_id`, `model_name`, `layer`, `dim`, `parent_embedding: NodeEmbedding`, `node_embeddings: dict[str, NodeEmbedding]`, `tile_embeddings: tuple[TileEmbedding, ...]`, and `dense_feature_map: NDArray[np.float32]` (`(H_p, W_p, D)`), providing a complete representation for both Phase 3 FAISS scoring and Phase 4 JEPA training/inference.

- **Dense Visual Encoders (`src/hfor/embeddings/encoders.py`)**:
  - `DenseVisualEncoder` Protocol (`backend`, `model_name`, `embedding_dim`, `layer`, `encode_batch(images_rgb) -> DenseFeatureOutput`).
  - **`TimmDinov2Encoder` (`dinov2` backend)**:
    - Wraps `timm.create_model(model_name, pretrained=..., dynamic_img_size=True)` supporting `vit_small_patch14_dinov2.lvd142m` (384-D), `vit_base_patch14_dinov2.lvd142m` (768-D), and `reg4` variants (`vit_small_patch14_reg4_dinov2.lvd142m`, `vit_base_patch14_reg4_dinov2.lvd142m`), dynamically slicing `patch_tokens = feats[:, num_prefix_tokens:, :]` and reshaping to `(B, H_p, W_p, D)`.
    - Applies ImageNet mean/std normalization (`timm.data.resolve_model_data_config`), runs under `torch.inference_mode()` with optional CUDA fp16/bf16 autocast (`< 1.2 GB` VRAM on RTX 4070), and L2-normalizes vectors when `normalize_embeddings=True`.
    - **Offline-first weight guard**: resolves local `.safetensors`/`.pt`/`.pth`/`.bin` checkpoints via explicit `checkpoint_path` or `/models:ro` lookup; if `pretrained=True` and `local_files_only=True` with no cached/local checkpoint, raises an actionable `FileNotFoundError`/`RuntimeError`; when `pretrained=False` and `checkpoint_path=None`, uses deterministic `init_seed` for 100% offline architecture/shape/CUDA parity tests.
  - **`MultiScalePatchEncoder` (`multiscale_patch` backend)**:
    - Zero-download, deterministic PyTorch CPU/CUDA dense appearance & texture encoder computing local dense spatial feature grids `(B, H_p, W_p, D)` from multi-scale RGB + perceptual Lab-like opponent chroma channels, Sobel gradient magnitude/orientation histograms, Laplacian high-frequency micro-scratch energy, and local color/texture variance, projected to `dim` (default `192` or `384`) via a deterministic orthonormal projection.
    - Enables fast offline CPU tests and hardened runtime verification with genuine calibrated sensitivity to `APPEARANCE_DEFECT` (`stain`, `micro_scratch`, `discoloration`) and `JEPA_CONTEXT_MISMATCH` (`colorway_mismatch`, `material_mismatch`, `motif_swap`) without external weight downloads.
  - `build_encoder(config: EmbeddingConfig) -> DenseVisualEncoder` factory.

- **Hierarchical Node & Tile Embedding Extractor (`src/hfor/embeddings/extractor.py`, `__init__.py`)**:
  - `HierarchicalEmbeddingExtractor`:
    - Encodes `LocalizedObjectResult.canonical_crop.canonical_rgb` once to produce `dense_feature_map` `(H_p, W_p, D)` and parent global embedding.
    - Extracts per-node embeddings for all nodes in `LocalizedObjectResult.graph.nodes` using `node_extraction_mode`:
      - `dense_mask_pool`: area-weighted mask pooling over `dense_feature_map` (with centroid-cell fallback for tiny masks `< 1` patch cell).
      - `focused_crop`: padded canonical bounding-box crop around each node mask encoded in one batched pass, mask-pooled on foreground pixels.
      - `hybrid` (default): L2-normalized fusion of dense canonical mask-pooled features (global parent context) and focused-crop features (high-res micro-defect sensitivity on small parts like `mount_hole` / `center_bar`).
    - Batch-encodes all `PatchTile` RGB patches in `LocalizedObjectResult.tile_grid.tiles` with parent-mask foreground pooling (`tile.mask`) so background pixels outside boundary tiles do not corrupt tile embeddings.
  - `build_embedding_ref(...)` and `attach_embeddings_to_graph(graph, bundle, *, inline_vectors=False) -> HierarchyGraph`: populates exact `EmbeddingRef` fields (`model_name`, `dim`, `layer`, `vector`, `index_key`, `uri`) on every `HierarchyNode` while preserving strict `HierarchyGraph` v1.0.0 validity.

- **Memory Bank Contracts, Coreset & Pure-NumPy Slot Matcher (`src/hfor/memory_bank/types.py`, `coreset.py`)**:
  - `DistanceMetric(StrEnum)`: `"l2"`, `"cosine"`.
  - `MemoryBankConfig`: `metric="l2"`, `k_neighbors=5`, `coreset_ratio=1.0`, `max_vectors_per_index: int | None = None`, `spatial_pos_weight: float = 0.35`, `spatial_radius: float | None = 0.35`, `calibration_quantile: float = 0.99`, `threshold_margin: float = 1.25`, `min_calibration_scale: float = 1e-4`, `node_tile_fusion: Literal["max", "mean", "weighted"] = "max"`, `node_tile_weight: float = 0.5`, `seed: int = 42`.
  - `CalibrationStats`, `SlotPrototypeMeta`, `NodeMemoryScore`, `TileMemoryScore`, `ObjectMemoryScoreResult`, and `BankManifest` frozen Pydantic models.
  - `select_coreset_indices(vectors, *, ratio, max_vectors, seed)`: deterministic PatchCore-style greedy k-center coreset subsampling in pure NumPy.
  - `match_nodes_to_slots(nodes, slot_metas, *, geometry_tolerance=0.45)`: zero-SciPy exact/greedy canonical geometric matcher handling both explicit `node.slot_id` (oracle/ground-truth) and `node.slot_id is None` (neural localizer outputs) via `(depth, class_label, relative_geometry.offset, scale_ratio)`.

- **FAISS Vector Index Wrapper (`src/hfor/memory_bank/index.py`)**:
  - `FaissVectorIndex`: typed wrapper over `faiss.IndexFlatL2` and `faiss.IndexFlatIP` (`faiss-cpu 1.16.1`) storing indexed `keys: tuple[str, ...]` and `sample_ids: tuple[str, ...]`.
  - Supports batched k-NN search returning distances + matched keys, **leave-one-sample-out (LOO)** search (excluding all vectors sharing the query's `sample_id` so overlapping tiles from the same image never trivially self-match), and **position-aware spatial patch search** (indexing `[z_tile, pos_weight * dx, pos_weight * dy]` in FAISS to locate spatially consistent nominal patches, then scoring pure appearance distance in $z$-space).
  - Portable disk persistence via `faiss.write_index` / `faiss.read_index` plus `.npy` vectors and JSON key manifests.

- **Per-Slot & Multi-Scale Patch Nominal Memory Bank (`src/hfor/memory_bank/bank.py`, `__init__.py`)**:
  - `FaissNominalMemoryBank`:
    - Organized per `object_class` archetype with three aligned FAISS index tiers:
      1. `parent_index`: nominal root embeddings $z_{\text{parent}}$.
      2. `slot_indices: dict[str, FaissVectorIndex]` + `slot_metas: dict[str, SlotPrototypeMeta]`: per-slot nominal node prototypes (plus depth-level fallback index for unmatched/extra children).
      3. `patch_indices: dict[int, FaissVectorIndex]`: per-`scale_level` spatially grounded multi-scale patch tile indices inside canonical parent masks.
    - `fit(bundles: Sequence[ObjectEmbeddingBundle])`: populates all three tiers (with optional greedy k-center coreset subsampling) and runs **leave-one-sample-out (LOO)** calibration per archetype/slot/scale to compute robust `CalibrationStats` (`median`, `mad`, `mean`, `std`, `p95`, `p99`, `threshold`).
    - `score_bundle(bundle: ObjectEmbeddingBundle, *, graph: HierarchyGraph | None = None, canonical_crop: CanonicalParentCrop | None = None) -> ObjectMemoryScoreResult`:
      - Computes per-node slot $S_{\text{mem}}$ (`raw_distance`, calibrated `normalized_score`, `nearest_keys`, matched `slot_id`),
      - Computes per-tile spatially grounded $S_{\text{mem}}$,
      - Fuses each node's slot $S_{\text{mem}}$ with its overlapping tiles' $S_{\text{mem}}$ (catching subtle localized defects like tiny scratches/stains on a subset of a node),
      - Reconstructs a canonical-space `(C, C)` `float32` $S_{\text{mem}}$ score map masked to `canonical_parent_mask` (using `reconstruct_tile_coverage_map` overlap normalization), and optionally projects it back to `(H, W)` image space via `project_canonical_heatmap_to_image`.
    - `attach_scores_to_graph(graph, score_result, *, bundle=None, inline_vectors=False) -> HierarchyGraph`: updates `HierarchyNode.statistical_scores.memory_bank_score` (preserving any existing `StatisticalScores` fields) and optionally attaches `EmbeddingRef`.
    - `save(output_dir: Path)` and `load(bank_dir: Path)`: pure read-only-compatible directory persistence (`bank_manifest.json` + `indices/**/*.faiss` + `*.npy`) safe under `/models:ro` inside hardened `app`.

- **CLI, Exports, Hardened Runtime Checks & Tests (`src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile`, `tests/test_embeddings.py`, `tests/test_memory_bank.py`)**:
  - Export public Phase 3 types and builders from `src/hfor/embeddings/__init__.py`, `src/hfor/memory_bank/__init__.py`, and `src/hfor/__init__.py`.
  - Add Typer `hfor bank build` and `hfor bank score` CLI subcommands (`Annotated[..., typer.Option(...)]`).
  - Extend `verify-hardened` and `verify-hardened-gpu` in `Makefile` to build a memory bank in `dev` and run `hfor bank score` against `/data:ro` + `/models:ro` inside the hardened `read_only: true` `app` container writing only to `/tmp`.
  - Add comprehensive deterministic tests in `tests/test_embeddings.py` and `tests/test_memory_bank.py` covering `TimmDinov2Encoder` (ViT-S/14 + reg4 shapes, dynamic input sizes, `local_files_only=True` guard, local checkpoint reload, CUDA AMP when available), `MultiScalePatchEncoder`, `HierarchicalEmbeddingExtractor` (all 3 modes + `HierarchyGraph` v1.0.0 round-trip), coreset subsampling, slot matching (with and without `slot_id`), FAISS L2/cosine indices, LOO calibration, nominal vs. `APPEARANCE_DEFECT` (`stain`, `micro_scratch`, `discoloration`) & `JEPA_CONTEXT_MISMATCH` separation + heatmap localization, save/load parity, `NeuralFpnDetector` + `FaissNominalMemoryBank` integration, and `hfor bank` CLI commands.
  - Verify full Docker gates on both WSL2 CPU (`make build-app && make check && make verify-hardened`) and Pop!_OS RTX 4070 CUDA (`make build-gpu && make check-gpu && make verify-hardened-gpu`), followed by Phase 3 closure docs.

### Out of Scope

- Modifying `HierarchyGraph` v1.0.0 wire schema (`src/hfor/schema/{graph,dataset}.py`).
- Adding new PyPI/Docker dependencies (`timm 1.0.32`, `faiss-cpu 1.16.1`, `torch`, `opencv-python-headless`, `numpy`, `pydantic`, `typer` are already installed; no `scipy` or `faiss-gpu`).
- Downloading external pretrained DINOv2 weights during `docker build` or `pytest` (all external checkpoints mount via `/models:ro` or cache at runtime in `/tmp/.cache`).
- PyTorch JEPA latent predictor (`src/hfor/jepa/`), fused anomaly scoring ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$) & `AnomalyFlag` decision engine (`src/hfor/anomaly/`), visualization overlays (`src/hfor/viz/`), and Pass 2 vs. Pass 1 cross-host benchmarks (`src/hfor/benchmark/`) — all Phase 4.

---

## Key Design Contracts & Invariants

1. **Schema v1.0.0 Continuity**: Zero changes to `src/hfor/schema/`. `EmbeddingRef` uses exact schema field names (`model_name`, `dim`, `layer`, `vector`, `index_key`, `uri`), and `StatisticalScores` updates `memory_bank_score` non-destructively.
2. **100% Offline, Deterministic CPU Unit Testing + GPU Parity**: `make test` performs zero network calls on WSL2 CPU. `TimmDinov2Encoder` supports local `/models:ro` checkpoints and deterministic `pretrained=False` testing, while `MultiScalePatchEncoder` provides zero-download appearance-defect sensitivity for offline end-to-end tests. Both run identically on CPU and RTX 4070 CUDA (`torch.inference_mode()` + optional AMP).
3. **8 GB RTX 4070 VRAM & `faiss-cpu` Discipline**: Vision encoders run on CUDA with optional fp16/bf16 autocast (`vit_small_patch14_dinov2` `< 1.2 GB` VRAM), while all FAISS indices run on CPU via `faiss-cpu` to preserve GPU VRAM for Phase 4 JEPA training/inference.
4. **Leave-One-Sample-Out Calibration & Spatial Grounding**: Nominal calibration excludes all vectors sharing the query's `source_image_id` to prevent tile-overlap leakage, and patch tile retrieval respects canonical parent-frame coordinates $\Delta p$ so spatially misplaced motifs or localized surface defects cannot falsely match unrelated parent regions.
5. **Hardened Read-Only Runtime Compatibility**: Saved memory banks load strictly read-only from `/models:ro` inside `app` (`read_only: true`, `cap_drop: [ALL]`), and all development/lint/typecheck/test/build commands execute exclusively inside Docker containers.

---

## Task Breakdown & Routing Table

- [x] `P3-T1` Implement Phase 3 embedding Pydantic configs and typed bundle contracts (`EmbeddingBackend`, `NodeExtractionMode`, `EmbeddingConfig`, `DenseFeatureOutput`, `NodeEmbedding`, `TileEmbedding`, `ObjectEmbeddingBundle`) | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/embeddings/types.py` | Verify: `make lint`
- [x] `P3-T2` Implement `DenseVisualEncoder` protocol, `TimmDinov2Encoder` (`timm` DINOv2/reg4, `dynamic_img_size=True`, `/models:ro` & `local_files_only` guard, CUDA AMP), `MultiScalePatchEncoder`, and `build_encoder` factory | Agent: Main | Model: Tier 1 | Files: `src/hfor/embeddings/encoders.py` | Verify: `make lint`
- [x] `P3-T3` Implement `HierarchicalEmbeddingExtractor` (dense mask pooling, focused crop, hybrid node extraction, parent-masked tile batching), `build_embedding_ref`, `attach_embeddings_to_graph`, and `embeddings` package exports | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/embeddings/extractor.py`, `src/hfor/embeddings/__init__.py` | Verify: `make lint`
- [x] `P3-T4` Implement memory bank Pydantic models, deterministic greedy k-center coreset subsampling, and zero-SciPy canonical geometric slot matcher | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/memory_bank/types.py`, `src/hfor/memory_bank/coreset.py` | Verify: `make lint`
- [x] `P3-T5` Implement typed `FaissVectorIndex` wrapper (`IndexFlatL2`/`IndexFlatIP`, LOO sample-excluded search, position-aware spatial patch retrieval, `.faiss` persistence) | Agent: Main | Model: Tier 1 | Files: `src/hfor/memory_bank/index.py` | Verify: `make lint`
- [x] `P3-T6` Implement `FaissNominalMemoryBank` (per-archetype parent/slot/patch indices, LOO robust calibration, node+tile $S_{\text{mem}}$ fusion, canonical/image $S_{\text{mem}}$ map reconstruction, `attach_scores_to_graph`, `save`/`load`) and package exports | Agent: Main | Model: Tier 1 | Files: `src/hfor/memory_bank/bank.py`, `src/hfor/memory_bank/__init__.py`, `src/hfor/__init__.py` | Verify: `make lint`
- [x] `P3-T7` Wire `hfor bank build` and `hfor bank score` Typer CLI subcommands and extend hardened `/data:ro` + `/models:ro` runtime checks in `Makefile` | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/cli.py`, `Makefile` | Verify: `make lint`
- [x] `P3-T8` Add comprehensive offline CPU/GPU tests for `src/hfor/embeddings/` and `src/hfor/memory_bank/` (DINOv2 + reg4 shapes/guards/checkpoints, `MultiScalePatchEncoder`, extractor modes, coreset, slot matching, FAISS L2/cosine, LOO calibration, `APPEARANCE_DEFECT` & `JEPA_CONTEXT_MISMATCH` separation + spatial localization, `NeuralFpnDetector` integration, CLI) | Agent: Subagent | Model: Tier 2 | Files: `tests/test_embeddings.py`, `tests/test_memory_bank.py` | Verify: `make lint && make test`
- [ ] `P3-T9` Verify local WSL2 CPU & remote Pop!_OS RTX 4070 CUDA builds/tests/hardened runtime checks, commit & push Phase 3 to `origin/secondpass`, and complete Phase 3 closure docs | Agent: Main | Model: Tier 2 | Files: `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_3/implementation_plan.md`, `docs/phases/phase_3/status.md` | Verify: `make build-app && make check && make verify-hardened` and `ssh bsa@192.168.1.181 "... make build-gpu && make check-gpu && make verify-hardened-gpu"`

---

## Risks & Dependencies

1. **`timm` DINOv2 Resolution & Prefix Token Variations**: DINOv2 patch size is `14×14`, so non-multiples of `14` fail unless resized; `reg4` models emit `5` prefix tokens (`1` CLS + `4` registers) vs. `1` for standard DINOv2. Mitigate by enforcing `input_size % patch_size == 0` in config validation, passing `dynamic_img_size=True`, and dynamically slicing `num_prefix_tokens` from the instantiated `timm` model.
2. **`mypy --strict` & Ruff Cleanliness with `timm` / `faiss`**: Both `timm` and `faiss` lack full PEP 561 stubs (already listed under `[[tool.mypy.overrides]]`), and `faiss.Index.search` / `faiss.write_index` return untyped values. Mitigate with explicit `Any` adapter bindings and `np.asarray(..., dtype=np.float32)` / `np.int64` casts while avoiding constant `getattr` (Ruff `B009`).
3. **Small-Sample LOO Calibration Stability**: With very few nominal samples (e.g., `2–3` golden samples per archetype in smoke tests or `verify-hardened`), MAD can approach `0.0` or LOO neighbor count `k` can exceed available reference vectors. Mitigate by clamping effective `k = min(k_neighbors, available_refs)`, falling back to `std` / `min_calibration_scale` when `mad < eps`, and handling `1`-sample edge cases gracefully without `NaN`/`Inf`.
4. **Missing `slot_id` on Neural Localizer Graphs**: `NeuralFpnDetector`, `GroundingDinoSam2Detector`, and `YoloSam2Detector` emit `node.slot_id = None`. Mitigate via canonical geometric slot matching in `match_nodes_to_slots` (pure NumPy, no `scipy`) with depth-level fallback indices so neural-localized objects score cleanly against the memory bank.
5. **Dilution of Micro-Defects in Whole-Node Pooling**: Subtle stains or thin micro-scratches on a small part of a node can be averaged out by global pooling. Mitigate by combining focused child crops (`hybrid` mode) with overlapping multi-scale `PatchTileGrid` $S_{\text{mem}}$ scores and reconstructing a canonical-space `(C, C)` $S_{\text{mem}}$ score map.
6. **Untracked Directory Preservation & Docker-Only Execution**: Preserve local `dev_12_17_2026/` and remote `Nested_FD_python_impl/` untouched; execute all linting, typechecking, tests, and builds strictly inside Docker containers.
