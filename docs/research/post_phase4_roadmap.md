# Post-Phase 4 Roadmap & Expansion Proposals (`secondpass`)

## 1. Current Verified Baseline

All core roadmap phases (**Phases 0–4**) on the clean orphan `secondpass` branch are complete and verified across both compute hosts inside Docker containers (`hfor` v0.2.0, `HierarchyGraph` schema v1.0.0):

| Split / Benchmark (`oracle` + `multiscale_patch`) | Host / Device | TPR | FPR | F1 | Fit Time | Mean Latency / Object | Throughput | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_nominal_textured` (18 / 48) | WSL2 CPU (`cpu`) | `93.75%` | `5.56%` | `95.74%` | `44979.5 ms` | `749.19 ms` (`p95 850.45 ms`) | `1.33 FPS` | — |
| `synthetic_nominal_textured` (18 / 48) | Pop!_OS RTX 4070 (`cuda:0`, CUDA `12.6`) | `93.75%` | `5.56%` | `95.74%` | `10393.8 ms` | `109.59 ms` (`p95 133.97 ms`) | `9.12 FPS` | `287.71 MB` |
| `cluttered_stress` (9 / 24) | WSL2 CPU (`cpu`) | `87.50%` | `0.00%` | `93.33%` | (disjoint stress fit) | `741.93 ms` (`p95 824.77 ms`) | `1.35 FPS` | — |
| `cluttered_stress` (9 / 24) | Pop!_OS RTX 4070 (`cuda:0`, CUDA `12.6`) | `87.50%` | `0.00%` | `93.33%` | (disjoint stress fit) | `115.51 ms` (`p95 128.58 ms`) | `8.66 FPS` | `293.29 MB` |
| `multi_object` (3 scenes / 9 objs) | WSL2 CPU (`cpu`) | Count `100.0%` | Class `100.0%` | Anom `88.9%` | — | `716.64 ms`/obj (`2149.91 ms`/scene) | — | — |
| `multi_object` (3 scenes / 9 objs) | Pop!_OS RTX 4070 (`cuda:0`) | Count `100.0%` | Class `100.0%` | Anom `88.9%` | — | `126.47 ms`/obj (`379.42 ms`/scene) | — | — |

### Known Open Quality & Evaluation Gaps

1. **`appearance_defect` Recall & Mask Localization**: Under the default `multiscale_patch` encoder and calibration thresholds, `appearance_defect` achieves `50.0%` detection (`mean_iou = 0.039`) on `synthetic_nominal_textured` and `0.0%` on `cluttered_stress` (`low_contrast_mode=True`).
2. **Offline vs. Self-Supervised Backbone Coverage**: The cross-host Phase 4 benchmark baseline used `--encoder multiscale_patch` rather than dense pretrained DINOv2 (`vit_small_patch14_dinov2.lvd142m`) features on GPU.
3. **Oracle vs. End-to-End Neural Localizer Evaluation**: The Phase 4 benchmark suite ran with `--backend oracle`; end-to-end accuracy, slot alignment, and latency of `neural_fpn`, `gdino_sam2`, and `yolo_sam2` across `synthetic_nominal_textured`, `cluttered_stress`, and `multi_object` splits remain unbenchmarked.

---

## 2. Proposal 1 — Phase 5 (Recommended Next): DINOv2 ViT-S/14 CUDA Benchmarks, Micro-Appearance Localization & End-to-End Neural Localizer Evaluation

### Objective
Close the quality and evaluation gaps from Phase 4 so Pass 2 demonstrates verified high recall on subtle appearance defects and end-to-end neural localization without oracle masks.

### Concrete Workstreams
1. **DINOv2 ViT-S/14 CUDA Benchmarking (`xxx@100.100.1.1`)**:
   - Run and compare `--encoder dinov2` (`vit_small_patch14_dinov2.lvd142m`) vs. `multiscale_patch` across `synthetic_nominal_textured`, `cluttered_stress`, and `multi_object` on RTX 4070 CUDA.
   - Measure self-supervised dense patch sensitivity, fit time, per-stage latency, throughput (FPS), and peak VRAM within the 8 GB RTX 4070 envelope.
2. **Micro-Appearance Recall & Localization Improvements (`src/hfor/memory_bank/`, `src/hfor/anomaly/`)**:
   - Leverage dense DINOv2 spatial patch tokens + tile/sub-patch residual heatmaps.
   - Add spatial residual connected-component / mask-thresholding box extraction for micro-defects (scratches, stains, low-contrast discoloration) alongside `anomalous_tile_bboxes` to lift `appearance_defect` detection and `mean_iou`.
   - Tune `low_contrast_mode` normalization / contrast-invariant feature pooling without inflating `nominal_textured` or `cluttered_stress` FPR.
3. **End-to-End Neural Localizer Benchmarks (`src/hfor/localization/`, `src/hfor/benchmark/`)**:
   - Benchmark `neural_fpn` (and `gdino_sam2` / `yolo_sam2` where weights/cache are available inside Docker) end-to-end from raw RGB images to fused anomaly predictions and overlays, comparing directly against `--backend oracle`.

### Target Outcomes & Verification
- Maintain `synthetic_nominal_textured` and `cluttered_stress` `FPR <= 5–10%` while substantially improving `appearance_defect` detection rate and IoU localization.
- Pass `make format && make lint && make test`, `make build-app && make health && make verify-hardened`, and `make build-gpu && make check-gpu && make verify-hardened-gpu` plus recorded `hfor benchmark --mode all` telemetry across both hosts.

---

## 3. Proposal 2 — Phase 6 Candidate: Real-World Industrial & Custom Dataset Evaluation

### Objective
Validate `Pass2AnomalyPipeline` generalization outside synthetic procedural assemblies on real industrial anomaly and mechanical/electronics inspection imagery.

### Concrete Workstreams
1. **Dataset Ingestion Adapters (`src/hfor/datasets/`)**:
   - Add clean adapters converting standard benchmarks (e.g., **MVTec-AD**, **VisA**) and custom PCB / stamped metal / assembly inspection imagery into the canonical `/data` manifest format while keeping `HierarchyGraph` v1.0.0 strict compatibility.
   - Support optional ground-truth pixel defect masks during dataset-mode evaluation (`hfor benchmark --mode dataset`).
2. **Calibration & Inspection Workflow**:
   - Train nominal memory banks and JEPA predictors via `hfor pipeline build` using few-shot nominal industrial samples.
   - Visually inspect predicted residual heatmaps, localized defect bounding boxes, and canonical slot diagnostic panels produced by `hfor inspect --save-overlay --save-panel`.

### Key Risks
- **Domain Shift & Specular Glare**: Real lighting reflections and sensor noise differ from procedural textures.
- **Zero-Shot Part Segmentation**: Real parts without synthetic golden renders depend heavily on `gdino_sam2` / `yolo_sam2` prompt/mask quality for parent-child hierarchy construction.

---

## 4. Proposal 3 — Phase 7 Candidate: Production Serving & GPU Inference Acceleration

### Objective
Package the Pass 2 pipeline for low-latency deployment and automated quality-inspection workflows while preserving Docker-only isolation and read-only hardened runtime guarantees.

### Concrete Workstreams
1. **Containerized Inference Service & Batch Worker**:
   - Wrap `Pass2AnomalyPipeline` in a stateless Dockerized inference server (FastAPI HTTP / gRPC or asynchronous batch directory watcher) inside `docker-compose.yml`.
   - Enforce pinned model bundle versioning (checksummed manifest + `weights_only=True` PyTorch checkpoints + FAISS index), deterministic `HierarchyGraph` v1.0.0 JSON responses, and optional overlay PNG emission.
2. **GPU Inference Acceleration (`xxx@100.100.1.1`)**:
   - Profile and accelerate the dominant GPU bottleneck (`embedding_ms`: `66.94 ms` out of `109.59 ms`/obj on RTX 4070 under `multiscale_patch`, plus DINOv2 ViT-S/14 forward pass).
   - Evaluate FP16/BF16 mixed precision (`torch.autocast`), batched tile/sub-patch extraction, `torch.compile`, and ONNX Runtime / TensorRT export for `NeuralFpnLocalizer`, DINOv2, and `HierarchicalJepaPredictor`.
   - Verify all containers continue running cleanly with a read-only rootfs and non-root `appuser` (`make verify-hardened`, `make verify-hardened-gpu`).

---

## 5. Proposal 4 — Release & Cross-Pass Wrap-Up

### Objective
Consolidate, tag, and document both modernization tracks (`firstpass` and `secondpass`) cleanly for downstream users and reviewers.

### Concrete Workstreams
1. **Orphan-Branch Invariant Audit**:
   - Verify zero files shared/imported improperly between `firstpass`, `secondpass`, and `master`/`core`, and confirm `HierarchyGraph` schema v1.0.0 parity holds across both tracks.
2. **Milestone Release Tagging**:
   - Create annotated tags on verified commits (e.g., `v0.1.0-firstpass` on `firstpass`, `v0.2.0-secondpass` on `secondpass` / post-Phase 5 milestone).
3. **Top-Level Documentation & Summary**:
   - Add a comprehensive root `README.md` / cross-pass evaluation summary comparing classical Pass 1 vs. neural Pass 2 (`secondpass`), including cross-host WSL2 CPU vs. RTX 4070 CUDA benchmark tables, CLI quickstarts, and Docker architecture.

---

## 6. Recommended Sequencing & Decision Gate

| Priority | Proposal | Estimated Effort | Primary Value | Prerequisites |
| :---: | :--- | :--- | :--- | :--- |
| **1 (Next)** | **Proposal 1 (Phase 5)**: DINOv2 CUDA Benchmarks, `appearance_defect` Localization & End-to-End Neural Localizer Eval | Medium | Directly closes Phase 4 `appearance_defect` (`0–50%`) and `oracle`-only benchmark gaps | None — ready immediately on `secondpass` |
| **2** | **Proposal 2 (Phase 6)**: Real-World Industrial / MVTec-AD / VisA Evaluation | Medium–High | Proves generalization beyond synthetic procedural objects | Proposal 1 DINOv2 + neural localizer tuning |
| **3** | **Proposal 3 (Phase 7)**: Production Serving & GPU Inference Acceleration | Medium–High | Pushes RTX 4070 throughput well beyond `9.12 FPS` and adds deployable API/worker | Stabilized DINOv2 + localizer model stack |
| **4** | **Proposal 4**: Release Tagging & Cross-Pass Wrap-Up | Low | Clean public milestone, tags, and comparative README | Can execute after Phase 5 or Phase 6/7 |

**Recommended Action**: Execute **Proposal 1** as **Phase 5** next.
