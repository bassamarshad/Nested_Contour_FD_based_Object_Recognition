# Phase 5 Status — Pretrained Multi-Layer DINOv2 ViT-S/14, Micro-Appearance Localization & End-to-End Neural Localizer Benchmarks

## Implemented Solution

- **Multi-Layer DINOv2 Support & Offline Weight Caching ([`src/hfor/embeddings/`](../../src/hfor/embeddings/))**:
  - Extended `Dinov2Config` with optional `feature_layers: tuple[int, ...] | None`, implemented `get_intermediate_layers` L2-normalized patch/CLS averaging in `TimmDinov2Encoder`, and added `cache_dinov2_weights` (exported in `hfor.embeddings` and `hfor`) for `weights_only=True` `.pt` caching under `/models:ro`.
  - Extended `EmbeddingConfig` (`max_node_patches = 384`) and `NodeEmbedding` (`patch_positions`, `patch_canonical_bboxes`) in [`types.py`](../../src/hfor/embeddings/types.py) and [`extractor.py`](../../src/hfor/embeddings/extractor.py).
- **Vectorized Spatially-Grounded Sub-Patch FAISS Memory Bank ([`src/hfor/memory_bank/`](../../src/hfor/memory_bank/))**:
  - Vectorized `FaissVectorIndex.search` in 256-row chunks with integer sample-ID codes and spatial radius filtering in [`index.py`](../../src/hfor/memory_bank/index.py).
  - Extended `MemoryBankConfig` (`slot_patch_top_k=2`, `slot_patch_margin=1.15`, `slot_patch_spatial_weight=0.45`, `slot_patch_spatial_radius=0.45`, `enable_dense_parent_grid=True`, `dense_patch_top_k=5`, `use_mad_slot_patch_calibration=True`) and `ArchetypeBankManifest` (`dense_patch_stats`) in [`types.py`](../../src/hfor/memory_bank/types.py).
  - Updated [`bank.py`](../../src/hfor/memory_bank/bank.py) with spatially-grounded `slot_patch_indices`, single-margin MAD-robust child calibration, and pixel-wise max fusion of sub-patch residual boxes and multi-scale tiles inside `_reconstruct_canonical_score_map`.
- **Connected-Component Defect Boxes, Decoupled Triggers & Overlays ([`src/hfor/anomaly/`](../../src/hfor/anomaly/), [`src/hfor/viz/`](../../src/hfor/viz/))**:
  - Added `extract_residual_defect_bboxes`, `FusedScorerConfig` (`slot_mem_trigger=1.08`, `residual_box_*`), and `ObjectFusedAnomalyResult.localized_defect_bboxes` in [`types.py`](../../src/hfor/anomaly/types.py), [`scorer.py`](../../src/hfor/anomaly/scorer.py), and [`pipeline.py`](../../src/hfor/anomaly/pipeline.py).
  - Ranked `primary_overall` by `(fused_anomaly_score, peak)` so `JEPA_CONTEXT_MISMATCH` target nodes beat overlapping bystander tiles, updated `collect_predicted_anomaly_bboxes` to prioritize tight defect boxes for `APPEARANCE_DEFECT`, and rendered `localized_defect_bboxes` in [`overlay.py`](../../src/hfor/viz/overlay.py).
- **Neural Localizer Isotropic Alignment & Multi-Object Refinement ([`src/hfor/localization/`](../../src/hfor/localization/))**:
  - Added `recover_isotropic_from_children` (child-centroid PCA + elongated-child fallback + skewness 180° tie-break) in [`canonicalize.py`](../../src/hfor/localization/canonicalize.py) and synchronized `graph.canonical_frame` / `root_node.pose` / direct-child `relative_geometry` strictly for non-oracle backends in [`base.py`](../../src/hfor/localization/base.py).
  - Added batched two-pass per-parent crop refinement (`refine_parent_crops=True`) and `CosineAnnealingLR` + scale-jitter augmentation (gated to `epochs >= 20`) in [`neural_localizer.py`](../../src/hfor/localization/neural_localizer.py).
- **Comparative Benchmark Matrix, CLI, Exports & Tests**:
  - Extended [`src/hfor/benchmark/`](../../src/hfor/benchmark/) with pretrained DINOv2 / localizer controls, generic `detector` injection, disjoint `stress_fpn` training, and `run_comparative_benchmark` / `format_comparative_markdown` / `save_comparative_report`.
  - Added CLI `hfor models cache-dinov2`, `hfor benchmark-compare`, DINOv2 flags across `bank`/`jepa`/`pipeline`/`benchmark`, and GPU `Makefile` targets (`cache-dinov2-gpu`, `benchmark-dinov2-gpu`, `benchmark-fpn-gpu`, `benchmark-matrix-gpu`).
  - Expanded offline test coverage in [`tests/test_embeddings.py`](../../tests/test_embeddings.py), [`tests/test_memory_bank.py`](../../tests/test_memory_bank.py), [`tests/test_anomaly.py`](../../tests/test_anomaly.py), [`tests/test_localization.py`](../../tests/test_localization.py), and [`tests/test_benchmark.py`](../../tests/test_benchmark.py).

## Execution Nuances & Deviations

- **Reverted Extra `MultiScalePatchEncoder` DoG / Self-Norm Channels**: Initial Phase 5 tests added 4 smoothed DoG / self-normalized deviation channels (`raw_cell_dim` `60 -> 76`). Empirical benchmarking showed those channels diluted RGB/chroma/Sobel energy (`S_mem only` TPR dropped `64.6% -> 37.5%`, `jepa_context_mismatch` dropped `100% -> 83.3%`, `cluttered_stress` FPR rose `0.0% -> 11.1%`) and slowed CPU extraction (`749 ms -> 1094 ms/obj`). Restoring the sharp 15-channel (`raw_cell_dim = 60`) encoder while keeping the spatially-grounded sub-patch bank and `extract_residual_defect_bboxes` lifted `multiscale_patch` `appearance_defect` detection to `66.7%` (`mean_iou = 0.324`, **8.3×** Phase 4's `0.039`) and `cluttered_stress` to `91.67%` TPR / `0.00%` FPR / `95.65%` F1.
- **Double-Margin Removal & Decoupled Child Slot Trigger**: `median + 3 * mad_scale` stacked with `threshold_margin = 1.25` pushed `center_bar` sub-patch thresholds to `0.649` (nearly 2× `p99 = 0.330`). Switching child `slot_patch_stats` to single-margin `max(q_val * 1.15, median + 1.5 * mad_scale)` and decoupling child `slot_mem_trigger = 1.08` from coarse-tile/parent `mem_trigger = 1.25` unlocked `stain`, `micro_scratch`, and `discoloration` separation while preserving `0.00%` FPR on pretrained DINOv2.
- **Epoch Gate on `NeuralFpnTrainConfig` LR Schedule & Scale Jitter**: Gating `use_cosine_lr` and `augment_scale_jitter` to `cfg.epochs >= 20` preserved deterministic convergence in short 12–14 epoch CPU unit tests while enabling full augmentation and cosine decay for 32+ epoch training.
- **Vectorized `FaissVectorIndex.search`**: Replaced the per-row Python filtering loop with 256-row chunked NumPy vectorization (`outer_octagon` `3,456`-vector LOO search dropped to `0.25 s` on CPU).

## Dead Ends (Do Not Repeat)

- Do NOT use `avg_pool2d(..., count_include_pad=False)` or grouped `conv2d` smoothing inside `MultiScalePatchEncoder` on CPU — hits PyTorch's slow unvectorized fallback (~5× slowdown).
- Do NOT stack `median + 3 * robust_scale` AND multiply by `threshold_margin` on `slot_patch_stats` — use single-margin calibration (`max(q_val * slot_patch_margin, median + 1.5 * mad_scale)`).
- Do NOT rank `primary_overall` in `FusedAnomalyScorer` solely by raw max modality score (`mem`/`jepa`/`struct`) — rank by `(fused_anomaly_score, peak)` so overlapping bystander tiles cannot shadow `JEPA_CONTEXT_MISMATCH` target nodes.
- Do NOT add extra blurred DoG / self-normalized channels into `MultiScalePatchEncoder` (`raw_cell_dim = 60` outperforms `76` across recall, FPR, and latency).

## Verification Evidence

### Cross-Host Build, Lint, Test & Hardened Runtime Gates

- **Local WSL2 CPU Host**:
  - `make format && make lint && make test`: `54 files left unchanged`, Ruff `All checks passed!`, `mypy --strict` `Success: no issues found in 54 source files`, `pytest`: **`53 passed, 2 skipped in 499.19s`** (`89%` coverage across `7428` statements).
  - `make build-app && make health && make verify-hardened`: exited `0` (`torch 2.16.0+cpu`, `timm 1.0.32`, `faiss 1.16.1`, `ultralytics 8.4.249`, read-only `/app`, `/data:ro`, `/models:ro`).
- **Remote Pop!_OS RTX 4070 GPU Host (`xxx@100.100.1.1`)**:
  - `git pull --ff-only origin secondpass && make build-gpu && make check-gpu && make verify-hardened-gpu`: Ruff `All checks passed!`, `mypy --strict` `Success: no issues found in 54 source files`, `pytest`: **`55 passed in 327.23s`** (`0` skipped; CUDA DINOv2 + CUDA JEPA parity tests passed on `NVIDIA GeForce RTX 4070 Laptop GPU`, CUDA `12.6`, `7805` MB VRAM, `torch 2.14.1+cu126`).
  - `make cache-dinov2-gpu` + hardened `/models:ro` offline DINOv2 smoke test: cached `/tmp/hfor_models/vit_small_patch14_dinov2.lvd142m.pt` (`85M`), printed `OFFLINE_DINOV2_RO_OK` with `local_files_only=True` inside read-only GPU `app` container.

### RTX 4070 CUDA Comparative Benchmark Matrix (`mode=all`, `device=cuda:0`, `/models:ro`)

#### `synthetic_nominal_textured` (18 Nominal / 48 Anomalous)

| Config | Backend | Encoder | TPR | FPR | F1 | Arch Acc | Slot Rec | App Det | App IoU | JEPA Det | Mean ms | FPS | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle+multiscale_patch` | `oracle` | `multiscale_patch` | `95.8%` | `11.1%` | `95.8%` | `100.0%` | `100.0%` | `66.7%` | `0.324` | `100.0%` | `198.1` | `5.05` | `287.7 MB` |
| `oracle+dinov2` (`final_norm`) | `oracle` | `dinov2*` | `95.8%` | `0.0%` | `97.9%` | `100.0%` | `100.0%` | `83.3%` | `0.109` | `83.3%` | `122.2` | `8.18` | `171.5 MB` |
| **`oracle+dinov2 (-4,-1)`** | **`oracle`** | **`dinov2*`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.176`** | **`100.0%`** | **`129.1`** | **`7.75`** | **`206.3 MB`** |
| `neural_fpn+multiscale_patch` | `neural_fpn` | `multiscale_patch` | `89.6%` | `72.2%` | `82.7%` | `100.0%` | `75.1%` | `66.7%` | `0.069` | `100.0%` | `157.8` | `6.34` | `291.1 MB` |
| `neural_fpn+dinov2` (`final_norm`) | `neural_fpn` | `dinov2*` | `87.5%` | `77.8%` | `80.8%` | `100.0%` | `75.1%` | `83.3%` | `0.032` | `100.0%` | `127.2` | `7.86` | `244.9 MB` |

#### `cluttered_stress` (9 Nominal / 24 Anomalous, `low_contrast_mode=True`)

| Config | TPR | FPR | F1 | Arch Acc | Slot Rec | App Det | App IoU | JEPA Det | Mean ms | FPS | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle+multiscale_patch` | `91.7%` | `0.0%` | `95.7%` | `100.0%` | `100.0%` | `33.3%` | `0.249` | `100.0%` | `191.1` | `5.23` | `293.3 MB` |
| `oracle+dinov2` (`final_norm`) | `100.0%` | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.472` | `100.0%` | `124.6` | `8.02` | `263.0 MB` |
| **`oracle+dinov2 (-4,-1)`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.461`** | **`100.0%`** | **`138.0`** | **`7.25`** | **`296.8 MB`** |
| `neural_fpn+multiscale_patch` | `54.2%` | `88.9%` | `57.8%` | `97.0%` | `68.4%` | `66.7%` | `0.155` | — | `168.4` | `5.94` | `300.0 MB` |
| `neural_fpn+dinov2` (`final_norm`) | `50.0%` | `66.7%` | `57.1%` | `97.0%` | `68.4%` | `66.7%` | `0.155` | — | `128.0` | `7.81` | `425.2 MB` |

#### `multi_object` (3 Cluttered Scenes / 9 Objects, RTX 4070 CUDA)

| Config | Count Acc | Class Acc | Anomaly Acc | Scene ms | Obj ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `oracle+multiscale_patch` | `100.0%` | `100.0%` | `77.8%` | `663.5` | `221.2` |
| `oracle+dinov2` (`final_norm`) | `100.0%` | `100.0%` | `100.0%` | `414.5` | `138.2` |
| **`oracle+dinov2 (-4,-1)`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`445.1`** | **`148.4`** |
| `neural_fpn+multiscale_patch` | `33.3%` | `55.6%` | `33.3%` | `452.5` | `150.8` |
| `neural_fpn+dinov2` (`final_norm`) | `33.3%` | `55.6%` | `33.3%` | `387.8` | `129.3` |

### WSL2 CPU Benchmarks (`device=cpu`) & Modality Ablation (`oracle+dinov2 (-4,-1)`, GPU)

- **WSL2 CPU `oracle+multiscale_patch`**: `synthetic_nominal_textured` TPR `95.83%` / FPR `11.11%` / F1 `95.83%` (`appearance_defect` det `66.7%`, `iou_hit 50.0%`, `mean_iou 0.324`, `1103.4 ms/obj`); `cluttered_stress` TPR `91.67%` / FPR `0.00%` / F1 `95.65%` (`appearance_defect` det `33.3%`, `mean_iou 0.249`, `846.0 ms/obj`); `multi_object` Count `100.0%` / Class `100.0%` / Anom `77.8%`.
- **WSL2 CPU `neural_fpn+multiscale_patch`**: `synthetic_nominal_textured` TPR `100.0%` / FPR `72.2%` / F1 `88.1%` (Arch `100.0%`, Slot Recall `83.24%`, `945.4 ms/obj`); `cluttered_stress` TPR `66.7%` / FPR `44.4%` / F1 `72.7%` (Arch `100.0%`, Slot Recall `41.02%`); `multi_object` Count `33.3%` / Class `55.6%` / Anom `44.4%`.
- **`oracle+dinov2 (-4,-1)` Modality Ablation (`synthetic_nominal_textured`, RTX 4070 CUDA)**:
  - `S_mem only`: TPR `52.1%`, FPR `0.0%`, F1 `68.5%`, Pass 1 Geom `36.1%`, **Appearance `100.0%`**, **JEPA Mismatch `100.0%`**.
  - `S_JEPA only`: TPR `41.7%`, FPR `0.0%`, F1 `58.8%`, Pass 1 Geom `30.6%`, **Appearance `50.0%`**, **JEPA Mismatch `100.0%`**.
  - `S_struct only`: TPR `75.0%`, FPR `0.0%`, F1 `85.7%`, Pass 1 Geom `100.0%`, Appearance `0.0%`, JEPA Mismatch `0.0%`.
  - `Fused (S_mem + S_JEPA + S_struct)`: **TPR `100.0%`, FPR `0.0%`, F1 `100.0%`, Pass 1 Geom `100.0%`, Appearance `100.0%`, JEPA Mismatch `100.0%`**.

*(Compare against Phase 4 `oracle+multiscale_patch`: `appearance_defect` detection jumped `50.0% -> 100.0%` on `synthetic_nominal_textured` and `0.0% -> 100.0%` on `cluttered_stress`; `mean_iou` jumped `0.039 -> 0.176` (`0.324` with `multiscale_patch`) and `0.000 -> 0.461` (`0.472` with `final_norm`).)*

## Next Phase Handoff

- **Immediate Entry Point**: Phase 5 is complete and verified across both hosts. **Phase 6** (real-world industrial dataset ingestion: **MVTec-AD / VisA** and custom inspection imagery) can build directly on pretrained `vit_small_patch14_dinov2.lvd142m` (`feature_layers=(-4, -1)`), which achieved `100.0%` TPR / `0.0%` FPR / `100.0%` F1 inside `297 MB` peak VRAM on RTX 4070 CUDA.
- **Key Files to Read**:
  - [`docs/master_plan.md`](../../master_plan.md)
  - [`docs/architecture.md`](../../architecture.md)
  - [`docs/research/post_phase4_roadmap.md`](../../research/post_phase4_roadmap.md)
  - [`src/hfor/embeddings/encoders.py`](../../src/hfor/embeddings/encoders.py)
  - [`src/hfor/anomaly/scorer.py`](../../src/hfor/anomaly/scorer.py)
  - [`src/hfor/benchmark/runner.py`](../../src/hfor/benchmark/runner.py)
- **Known Tech Debt / Open Questions**:
  - The compact 32-epoch scratch-trained `NeuralFpnDetector` yields `68–83%` slot recall and `44–78%` FPR from child-mask jitter and splits/merges on `768x768` multi-object scenes (`33.3%` count accuracy). Phase 6 should evaluate mounted pretrained **`gdino_sam2` / `yolo_sam2`** weights (and/or a larger, longer-trained detector checkpoint) alongside real industrial datasets.
  - On `synthetic_nominal_textured` with `oracle+dinov2 (-4,-1)`, `appearance_defect` reaches `100.0%` detection and `100.0%` center hit, while `mean_iou` is `0.176` due to `14×14` patch coarseness on thin micro-scratches; testing `dinov2_input_size=336` or `vit_base_patch14_reg4_dinov2.lvd142m` is a natural Phase 6/7 ablation.
