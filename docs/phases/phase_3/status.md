# Phase 3 Status: Dense Self-Supervised Visual Embeddings & FAISS Nominal Memory Bank

## Implemented Solution

- **Embedding Contracts & Configuration (`src/hfor/embeddings/types.py`)**:
  - Defined `EmbeddingBackend` (`dinov2`, `multiscale_patch`), `NodeExtractionMode` (`dense_mask_pool`, `focused_crop`, `hybrid`), `Dinov2Config` (divisible-by-14 validation), `MultiScalePatchConfig` (`patch_size=8`, `embedding_dim=192`), `EmbeddingConfig`, `DenseFeatureOutput`, `NodeEmbedding` (with foreground `patch_vectors`), `TileEmbedding`, and `ObjectEmbeddingBundle`.
- **Dense Visual Encoders (`src/hfor/embeddings/encoders.py`)**:
  - Defined `DenseVisualEncoder` protocol, `resolve_encoder_device`, and `build_encoder`.
  - Implemented `TimmDinov2Encoder` wrapping `timm` DINOv2 / DINOv2-reg4 (`dynamic_img_size=True`, dynamic `num_prefix_tokens` slicing, CUDA fp16 AMP autocast, deterministic `init_seed` offline init, and `/models:ro` + `local_files_only=True` checkpoint resolution/guards).
  - Implemented zero-download `MultiScalePatchEncoder` computing deterministic PyTorch dense appearance grids from centered RGB, luminance, raw & luminance-normalized opponent chromaticity, 4-orientation Sobel energies, 5x5 dilated Laplacian/high-pass micro-scratch peaks, and 3x3 neighborhood contrast projected onto an orthonormal subspace.
- **Hierarchical Node & Tile Extractor (`src/hfor/embeddings/extractor.py`, `src/hfor/embeddings/__init__.py`)**:
  - Implemented `HierarchicalEmbeddingExtractor` supporting `dense_mask_pool`, `focused_crop`, and `hybrid` node extraction, extracting up to `128` foreground `patch_vectors` per node, batch-encoding parent-masked `PatchTileGrid` patches, and building/attaching `EmbeddingRef` (`build_embedding_ref`, `attach_embeddings_to_graph`) on `HierarchyGraph` v1.0.0.
- **Coreset, Zero-SciPy Slot Matcher & FAISS Index (`src/hfor/memory_bank/types.py`, `coreset.py`, `index.py`)**:
  - Implemented `DistanceMetric` (`l2`, `cosine`), `MemoryBankConfig`, `CalibrationStats`, `SlotPrototypeMeta`, `NodeMemoryScore`, `TileMemoryScore`, `ObjectMemoryScoreResult`, and `BankManifest`.
  - Implemented greedy k-center `select_coreset_indices` and zero-SciPy canonical geometric `match_nodes_to_slots` (handling both explicit `slot_id` and `slot_id=None` neural outputs).
  - Implemented `FaissVectorIndex` (`IndexFlatL2` / `IndexFlatIP`) with sample-excluded LOO search, position-aware spatial patch retrieval (`spatial_pos_weight`, `spatial_radius`), and `.faiss` / `.npy` / JSON persistence.
- **FAISS Nominal Memory Bank, CLI & Hardened Checks (`src/hfor/memory_bank/bank.py`, `__init__.py`, `src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile`)**:
  - Implemented `FaissNominalMemoryBank` (`fit`, `score_bundle`, `score_object`, `attach_scores_to_graph`, `save`, `load`) with per-archetype `parent_index`, `slot_indices`, `slot_patch_indices` (top-3 sub-patch LOO calibration), `depth_indices` fallback, spatially grounded `patch_indices`, and canonical/image $S_{\text{mem}}$ score map reconstruction.
  - Wired `hfor bank build` and `hfor bank score` Typer CLI commands and extended `verify-hardened` / `verify-hardened-gpu` to build and score a bank read-only from `/models:ro` inside `app`.
- **Tests (`tests/test_embeddings.py`, `tests/test_memory_bank.py`)**:
  - Added 11 unit/integration tests covering DINOv2 + reg4 shapes, dynamic inputs, `local_files_only=True` error guards, local checkpoint reload, CUDA AMP parity, `MultiScalePatchEncoder` defect sensitivity, all 3 extractor modes + `HierarchyGraph` round-trip, coreset selection, slot matching, FAISS L2/cosine/LOO/persistence, nominal vs. `APPEARANCE_DEFECT` (`stain`, `micro_scratch`, `discoloration`) & `JEPA_CONTEXT_MISMATCH` separation + spatial heatmap localization, `NeuralFpnDetector` integration, and `hfor bank` CLI commands.

## Execution Nuances & Deviations

- **Foreground Sub-Patch Bank (`NodeEmbedding.patch_vectors` + `slot_patch_indices`)**: Whole-node and 64×64 tile mean pooling diluted localized `stain` and 1-px `micro_scratch` defects; extracting up to `128` foreground patch cells from each node's focused crop and scoring their top-3 mean L2 distance against per-slot `slot_patch_indices` eliminated dilution (`stain`: `1.3202`, `discoloration`: `1.1178`, `micro_scratch`: `0.5763` vs. `0.3013` matching nominal).
- **`MultiScalePatchEncoder` Granularity & Normalized Opponent Chroma (`patch_size=8`)**: Lowered default `patch_size` from `16` to `8` and added centered RGB, luminance-normalized opponent chroma (`(R-G)/(L+0.12)`, `(0.5(R+G)-B)/(L+0.12)`), and 5×5 max-pooled Laplacian/high-pass channels so defects on dark surfaces (e.g. dark navy `center_bar`) are not overwhelmed by bright adjacent regions.
- **Multi-Colorway `k_neighbors=1` Default**: Changed `MemoryBankConfig.k_neighbors` default from `5` to `1` (PatchCore standard) so LOO calibration in multi-colorway banks with few samples per colorway matches within the same colorway rather than inflating thresholds against unrelated colorways.
- **`verify-hardened` FPN Epochs (`--epochs 12`) & Scene-Based `hfor bank build`**: Bumped `verify-hardened` / `verify-hardened-gpu` `train-fpn` from `--epochs 1` to `--epochs 12` (matching `tests/test_localization.py` convergence) and updated `hfor bank build` to iterate `localize_scene` across samples so `neural_fpn` cleanly detects and indexes objects without failing on an occasional missed sample.

## Dead Ends (Do Not Repeat)

- **Whole-node / 64×64 tile mean pooling alone for thin micro-scratches & stains**: Averaging 256+ spatial cells across a tile or node dilutes localized surface defects by ~10×; keep per-node foreground `patch_vectors` (`slot_patch_indices`) alongside tile scoring.
- **`k_neighbors=3` LOO calibration on a 3-sample-per-colorway bank**: Excluding the query leaves only 2 same-colorway samples, forcing the 3rd neighbor into a different colorway and doubling the LOO threshold.
- **Using `colorway_id="safety_crimson"` for `RECTANGULAR_PLATE` in tests**: `RECTANGULAR_PLATE` defines `brushed_steel`, `olive_anodized`, and `graphite_brass` (pass `colorway_id=None` to use each archetype's default).

## Verification Evidence

All build, lint, typecheck, test, CUDA smoke, and hardened runtime gates passed inside Docker on both hosts:

- **Local WSL2 CPU Host (`12 vCPU`, commit `437fc7a`)**:
  - `make build-app`: exited `0` (`hfor-p2-runtime:local` built).
  - `make check`: exited `0` (`All checks passed!`, `36 files already formatted`, `Success: no issues found in 36 source files`, `37 passed, 1 skipped in 55.44s` with `test_dinov2_cuda_amp_parity` skipped on CPU, `88%` total coverage across `4587` statements, `hfor health` `"status": "ok"` on `cpu`).
  - `make verify-hardened`: exited `0` (verified read-only `/app`, `/data:ro` `dataset inspect`, `train-fpn --epochs 12`, `hfor bank build`, and `/data:ro` + `/models:ro` `hfor localize run` + `hfor bank score` writing `score_summary.json` to `/tmp/vh_bank_out`).
- **Remote Pop!_OS GPU Host (`bsa@192.168.1.181`, `NVIDIA GeForce RTX 4070 Laptop GPU`, commit `437fc7a`)**:
  - `make build-gpu`: exited `0` (`hfor-p2-gpu-dev:local` and `hfor-p2-gpu-runtime:local` built cleanly).
  - `make check-gpu`: exited `0` (`All checks passed!`, `36 files already formatted`, `Success: no issues found in 36 source files`, `38 passed in 32.52s`, `88%` total coverage, `hfor health --require-cuda` `"status": "ok"` on `cuda:0`, `torch_version: "2.14.1+cu126"`, `NVIDIA GeForce RTX 4070 Laptop GPU`, `7805` MB total VRAM).
  - `make verify-hardened-gpu`: exited `0` (verified CUDA health, read-only `/app`, `/data:ro` dataset inspect, `train-fpn`, `hfor bank build`, and `/data:ro` + `/models:ro` `hfor localize run` + `hfor bank score` inside hardened `app`).
  - **CUDA DINOv2 + FAISS Smoke (`dev` GPU container)**: `TimmDinov2Encoder` (`vit_small_patch14_dinov2.lvd142m`, `224x224`, `cuda:0`, fp16 AMP) + `FaissNominalMemoryBank.score_object` scored `45` multi-scale tiles and 7 nodes in `94.52 ms` with `peak_vram_mb = 155.66 MB` (`max_node_score = 0.5326`).

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 4** (`docs/phases/phase_4/implementation_plan.md`) — implement:
  - `src/hfor/jepa/`: PyTorch JEPA latent predictor $(z_{\text{parent}}, z_{\text{context}}, \Delta p) \rightarrow \hat{z}_{\text{child}}$, nominal training loop, `JepaResidual`, and $S_{\text{JEPA}}$ scoring;
  - `src/hfor/anomaly/`: Structural hierarchy delta $S_{\text{struct}}$ + fused micro-anomaly scorer ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$) emitting `AnomalyFlag`s on `HierarchyGraph` v1.0.0;
  - `src/hfor/viz/`: Spatial residual heatmap overlays (`canonical_score_map` + `project_canonical_heatmap_to_image`) & bounding-box anomaly annotations;
  - `src/hfor/benchmark/`: Pass 2 vs. Pass 1 cross-host evaluation suite on WSL2 CPU and RTX 4070 GPU.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_3/status.md`
  - `src/hfor/embeddings/types.py` (`ObjectEmbeddingBundle`, `NodeEmbedding`, `TileEmbedding`)
  - `src/hfor/memory_bank/bank.py` (`FaissNominalMemoryBank`, `ObjectMemoryScoreResult`, `attach_scores_to_graph`)
  - `src/hfor/schema/graph.py` (`JepaResidual`, `StatisticalScores`, `AnomalyFlag`)
- **Known Tech Debt / Open Questions**:
  - `TimmDinov2Encoder` real pretrained weights (`vit_small_patch14_dinov2.lvd142m`) were tested via `pretrained=False` + saved/reloaded local `.pt` checkpoint parity; if pretrained DINOv2 weights are mounted under `/models:ro` for Phase 4 benchmarking, run an ablation comparing `dinov2` vs. `multiscale_patch` on `APPEARANCE_DEFECT` and `JEPA_CONTEXT_MISMATCH`.
  - Consider separate per-colorway or mixture-mode calibration in Phase 4 if multi-colorway assemblies with high-contrast radial metal textures (`hazard_amber`) require tighter per-colorway thresholds.
