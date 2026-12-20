# Master Plan: Hierarchical Feature Object Recognition & Micro-Anomaly Localization (`secondpass`)

## 1. Project Vision

Modernize the 2016 nested-contour and Fourier Descriptor thesis (`Nested_Contour_FD_based_Object_Recognition`) into a **Hierarchical Part-Whole Graph + Micro-Anomaly Localization** system. Rather than flattening objects into a single black-box classifier, both modernization passes preserve explicit **parent–child spatial hierarchies**, canonicalized parent coordinate frames, and exact pixel-level localization of subtle structural or appearance anomalies.

Pass 1 (`firstpass`) established the classical/geometric baseline and shared `HierarchyGraph` v1.0.0 schema. Pass 2 (`secondpass`) builds on that exact schema contract with **neural parent/child localization, dense self-supervised visual embeddings (DINOv2), FAISS nominal memory banks, and a PyTorch JEPA latent predictor** to catch subtle appearance defects and contextual mismatches alongside geometric anomalies.

See [modernization_blueprint.md](research/modernization_blueprint.md), [secondpass_handoff.md](research/secondpass_handoff.md), and [post_phase4_roadmap.md](research/post_phase4_roadmap.md) for the full conceptual, baseline, and post-Phase 4 expansion foundation.

---

## 2. Branch & Compute Strategy

| Track | Orphan Branch | Stack | Primary Compute Target |
| :--- | :--- | :--- | :--- |
| **Pass 1 (Minimal Modernization — Complete)** | `firstpass` | Python 3.11, OpenCV (`cv2`), NumPy, SciPy, scikit-learn, Pydantic, Typer | CPU-friendly — verified on WSL2 and Pop!_OS |
| **Pass 2 (Full Modernization — Active)** | `secondpass` | Python 3.11, PyTorch, `torchvision`, `timm`, `faiss-cpu`, YOLO / Grounding DINO + SAM 2, JEPA predictor | Dual CPU/GPU — authored/tested on WSL2 (CPU) and GPU-accelerated on `xxx@100.100.1.1` (RTX 4070 Laptop 8 GB VRAM, `nvidia-container-runtime`) |

Both branches are **clean orphan branches** with zero code imported from `master` or `core`, sharing the canonical `HierarchyGraph` (`schema_version = "1.0.0"`) contract so Pass 2 attaches dense embeddings and JEPA predictive residuals directly to the same hierarchical schema.

**Non-Negotiable Execution Rule**: All development, linting, typechecking, testing, and deployment run inside Docker containers (`docker compose` / `Makefile`) with zero host environment mutations.

---

## 3. Current Active Phase

- **Active Branch**: `secondpass`
- **Current Active Phase**: `Phase 7 Complete`

---

## 4. Phase Roadmap (`secondpass` — Pass 2)

| Phase | Title | Status | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Clean Orphan `secondpass` Branch Bootstrap, Governance, Shared Schema v1.0.0 & Dual CPU/GPU Docker Harness | `done` | Clean orphan `secondpass` branch, `AGENTS.md` + `docs/` governance, carried-over `HierarchyGraph` v1.0.0 schema, parameterized CPU/CUDA multi-stage `Dockerfile`, `docker-compose.yml` + `docker-compose.gpu.yml`, `Makefile`, typed `hfor` v0.2.0 scaffold (`runtime`, `cli`), and WSL2 CPU + Pop!_OS RTX 4070 CUDA verification |
| **Phase 1** | Rich Textured/Cluttered Synthetic Dataset & Appearance/JEPA Micro-Anomaly Suite | `done` | Textured/cluttered synthetic dataset generator + `APPEARANCE_DEFECT` (stains, micro-scratches, discoloration) and `JEPA_CONTEXT_MISMATCH` injectors, blurred/cluttered geometric anomalies, and `/data` dataset loader |
| **Phase 2** | Neural Parent/Child Localization, Pose Canonicalization & High-Res Patch Tiling | `done` | Neural parent/child detectors (`neural_fpn`, `gdino_sam2`, `yolo_sam2`, `oracle`), containment tree builder, invertible canonical parent frame alignment, and high-resolution multi-scale patch tiling inside parent masks |
| **Phase 3** | Dense Self-Supervised Visual Embeddings & FAISS Nominal Memory Bank | `done` | `timm` DINOv2/reg4 & offline `MultiScalePatchEncoder` dense node/sub-patch/tile embeddings (`EmbeddingRef`), per-archetype/slot/spatial-patch `faiss-cpu` nominal memory bank, LOO calibration, and $S_{\text{mem}}$ scoring + heatmaps |
| **Phase 4** | PyTorch JEPA Latent Predictor, Fused Scoring, Residual Heatmaps & Benchmarks | `done` | PyTorch JEPA predictor $(z_{\text{parent}}, z_{\text{context}}, \Delta p) \rightarrow \hat{z}_{\text{child}}$ (`JepaResidual`, $S_{\text{JEPA}}$), fused scoring ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$), spatial residual heatmaps, and Pass 2 vs. Pass 1 cross-host benchmarks |
| **Phase 5** | Pretrained Multi-Layer DINOv2 ViT-S/14, Micro-Appearance Localization & End-to-End Neural Localizer Benchmarks | `done` | Multi-layer DINOv2 (`feature_layers=(-4, -1)`) + offline `/models:ro` caching (`hfor models cache-dinov2`), vectorized spatially-grounded sub-patch FAISS bank, connected-component defect box localization (`localized_defect_bboxes`), isotropic child-PCA neural canonicalization, two-pass `NeuralFpnDetector` crop refinement, and `hfor benchmark-compare` cross-host matrix (`100.0%` TPR / `0.0%` FPR / `100.0%` F1 on RTX 4070 CUDA with `oracle + dinov2 (-4,-1)`) |
| **Phase 6** | Real-World Industrial Dataset Ingestion (MVTec-AD / VisA / Custom), Pixel-Level Mask Evaluation & Pretrained Localizer Validation | `done` | Zero-schema-drift industrial ingestion adapters (`ingest_mvtec_ad`, `ingest_visa`, `ingest_custom_folder`) + read-only defect mask loader (`masks/<sample_id>.png`), root-only JEPA no-op support, leak-free `BenchmarkMode.DATASET`, pure-NumPy/OpenCV AUROC/AUPRO/Dice/IoU metrics, `transformers 5.x` `gdino_sam2`/`yolo_sam2` hardening & caching, DINOv2 `224` vs `336` ablation, and real MVTec-AD RTX 4070 CUDA validation (`tile` `1.0000` Img / `0.9242` Px AUROC, `bottle` `0.9979` / `0.9562`, `metal_nut` `full_frame` `1.0000` / `0.9831` / `0.9391` AUPRO at `194.9 MB` VRAM) |
| **Phase 7** | Production Serving, GPU/ONNX Inference Acceleration & Adaptive Operating-Point Calibration | `done` | Hardened non-root/read-only FastAPI HTTP server (`GET /health`, `/ready`, `/schema`, `POST /inspect`, `/inspect/batch`) + idempotent `BatchInspectionWorker`, SHA-256 checksummed model bundle verification (`verify_pipeline_bundle`), unified single-pass embedding batching + CUDA FP16/BF16 + safe `torch.compile` (`2.25×` RTX 4070 speedup: `149.42 ms -> 66.50 ms`, `15.04 FPS`), ONNX export/runtime parity (`min_cos=0.9999998` for multi-layer DINOv2), and adaptive per-category operating-point calibration + `--mem-trigger` (`metal_nut` `full_frame`: `0.0% -> 45.8%` calibrated / `87.5%` TPR at `0.90`, `0.0%` FPR, `1.0000` Img AUROC; `bottle` `100.0%` TPR / `1.0000` Img AUROC) |
