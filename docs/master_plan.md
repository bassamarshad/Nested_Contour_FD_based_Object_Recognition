# Master Plan: Hierarchical Feature Object Recognition & Micro-Anomaly Localization (`secondpass`)

## 1. Project Vision

Modernize the 2016 nested-contour and Fourier Descriptor thesis (`Nested_Contour_FD_based_Object_Recognition`) into a **Hierarchical Part-Whole Graph + Micro-Anomaly Localization** system. Rather than flattening objects into a single black-box classifier, both modernization passes preserve explicit **parent–child spatial hierarchies**, canonicalized parent coordinate frames, and exact pixel-level localization of subtle structural or appearance anomalies.

Pass 1 (`firstpass`) established the classical/geometric baseline and shared `HierarchyGraph` v1.0.0 schema. Pass 2 (`secondpass`) builds on that exact schema contract with **neural parent/child localization, dense self-supervised visual embeddings (DINOv2), FAISS nominal memory banks, and a PyTorch JEPA latent predictor** to catch subtle appearance defects and contextual mismatches alongside geometric anomalies.

See [modernization_blueprint.md](research/modernization_blueprint.md) and [secondpass_handoff.md](research/secondpass_handoff.md) for the full conceptual and baseline foundation.

---

## 2. Branch & Compute Strategy

| Track | Orphan Branch | Stack | Primary Compute Target |
| :--- | :--- | :--- | :--- |
| **Pass 1 (Minimal Modernization — Complete)** | `firstpass` | Python 3.11, OpenCV (`cv2`), NumPy, SciPy, scikit-learn, Pydantic, Typer | CPU-friendly — verified on WSL2 and Pop!_OS |
| **Pass 2 (Full Modernization — Active)** | `secondpass` | Python 3.11, PyTorch, `torchvision`, `timm`, `faiss-cpu`, YOLO / Grounding DINO + SAM 2, JEPA predictor | Dual CPU/GPU — authored/tested on WSL2 (CPU) and GPU-accelerated on `bsa@192.168.1.181` (RTX 4070 Laptop 8 GB VRAM, `nvidia-container-runtime`) |

Both branches are **clean orphan branches** with zero code imported from `master` or `core`, sharing the canonical `HierarchyGraph` (`schema_version = "1.0.0"`) contract so Pass 2 attaches dense embeddings and JEPA predictive residuals directly to the same hierarchical schema.

**Non-Negotiable Execution Rule**: All development, linting, typechecking, testing, and deployment run inside Docker containers (`docker compose` / `Makefile`) with zero host environment mutations.

---

## 3. Current Active Phase

- **Active Branch**: `secondpass`
- **Current Active Phase**: `Phase 3 Complete (ready for Phase 4)`

---

## 4. Phase Roadmap (`secondpass` — Pass 2)

| Phase | Title | Status | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Clean Orphan `secondpass` Branch Bootstrap, Governance, Shared Schema v1.0.0 & Dual CPU/GPU Docker Harness | `done` | Clean orphan `secondpass` branch, `AGENTS.md` + `docs/` governance, carried-over `HierarchyGraph` v1.0.0 schema, parameterized CPU/CUDA multi-stage `Dockerfile`, `docker-compose.yml` + `docker-compose.gpu.yml`, `Makefile`, typed `hfor` v0.2.0 scaffold (`runtime`, `cli`), and WSL2 CPU + Pop!_OS RTX 4070 CUDA verification |
| **Phase 1** | Rich Textured/Cluttered Synthetic Dataset & Appearance/JEPA Micro-Anomaly Suite | `done` | Textured/cluttered synthetic dataset generator + `APPEARANCE_DEFECT` (stains, micro-scratches, discoloration) and `JEPA_CONTEXT_MISMATCH` injectors, blurred/cluttered geometric anomalies, and `/data` dataset loader |
| **Phase 2** | Neural Parent/Child Localization, Pose Canonicalization & High-Res Patch Tiling | `done` | Neural parent/child detectors (`neural_fpn`, `gdino_sam2`, `yolo_sam2`, `oracle`), containment tree builder, invertible canonical parent frame alignment, and high-resolution multi-scale patch tiling inside parent masks |
| **Phase 3** | Dense Self-Supervised Visual Embeddings & FAISS Nominal Memory Bank | `done` | `timm` DINOv2/reg4 & offline `MultiScalePatchEncoder` dense node/sub-patch/tile embeddings (`EmbeddingRef`), per-archetype/slot/spatial-patch `faiss-cpu` nominal memory bank, LOO calibration, and $S_{\text{mem}}$ scoring + heatmaps |
| **Phase 4** | PyTorch JEPA Latent Predictor, Fused Scoring, Residual Heatmaps & Benchmarks | `pending` | PyTorch JEPA predictor $(z_{\text{parent}}, z_{\text{context}}, \Delta p) \rightarrow \hat{z}_{\text{child}}$ (`JepaResidual`, $S_{\text{JEPA}}$), fused scoring ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$), spatial residual heatmaps, and Pass 2 vs. Pass 1 cross-host benchmarks |
