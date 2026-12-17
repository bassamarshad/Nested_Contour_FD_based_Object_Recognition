# Master Plan: Hierarchical Feature Object Recognition & Micro-Anomaly Localization

## 1. Project Vision

Modernize the 2016 nested-contour and Fourier Descriptor thesis (`Nested_Contour_FD_based_Object_Recognition`) into a **Hierarchical Part-Whole Graph + Micro-Anomaly Localization** system. Rather than flattening objects into a single black-box classifier, both modernization passes preserve explicit **parent–child spatial hierarchies**, canonicalized parent coordinate frames, and exact pixel-level localization of subtle structural or appearance anomalies.

See [modernization_blueprint.md](research/modernization_blueprint.md) for the full conceptual foundation.

---

## 2. Branch & Compute Strategy

| Track | Orphan Branch | Stack | Primary Compute Target |
| :--- | :--- | :--- | :--- |
| **Pass 1 (Minimal Modernization)** | `firstpass` | Python 3.11, OpenCV (`cv2`), NumPy, SciPy, scikit-learn, Pydantic, Typer | CPU-friendly — runs identically in Docker on local WSL2 dev host and remote host |
| **Pass 2 (Full Modernization)** | `secondpass` | PyTorch, `timm` / `transformers`, YOLO / Grounding DINO + SAM 2, FAISS / Qdrant, JEPA predictor | GPU-accelerated — `bsa@192.168.1.181` (RTX 4070 Laptop 8 GB VRAM, `nvidia-container-runtime`) |

Both branches are **clean orphan branches** with zero code imported from `master` or `core`, sharing a compatible canonical parent–child JSON/graph contract so Pass 2 attaches dense embeddings and JEPA predictive residuals cleanly to the same hierarchical schema.

**Non-Negotiable Execution Rule**: All development, linting, typechecking, testing, and deployment run inside Docker containers (`docker compose` / `Makefile`) with zero host environment mutations.

---

## 3. Current Active Phase

- **Active Branch**: `firstpass`
- **Current Active Phase**: `Phase 4 Complete` (`Pass 1 complete; ready for secondpass bootstrap`)

---

## 4. Phase Roadmap (`firstpass` — Pass 1)

| Phase | Title | Status | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Clean Branch Bootstrap, `docs/` Governance & Dockerized Dev/Test Harness | `done` | Clean orphan `firstpass` branch, `AGENTS.md` + `docs/` hierarchy, multi-stage `Dockerfile`, `docker-compose.yml`, `Makefile`, typed `hfor` package & smoke tests |
| **Phase 1** | Canonical Parent–Child Schema & Deterministic Golden/Anomaly Dataset | `done` | Pydantic v2 hierarchical graph schema (forward-compatible with Pass 2), deterministic synthetic generator for golden assemblies + micro-anomalies (missing/extra child, spatial drift, rotation/scale shift, shape defect) |
| **Phase 2** | Classical Extraction Core (`RETR_TREE`, Pose Canonicalization & Vectorized FDs) | `done` | Binary/edge preprocessing, `RETR_TREE` contour tree builder with concentric border filtering, `minAreaRect`/Procrustes parent canonicalization, vectorized normalized EFD & Persoon–Fu descriptors + geometric moments |
| **Phase 3** | Statistical Reference Bank, Slot Matcher & Micro-Anomaly Localization Overlays | `done` | Per-node statistical anomaly scoring (Mahalanobis, Isolation Forest, One-Class SVM via `scikit-learn`), structural tree delta checks, exact pixel/contour anomaly overlay renderer & CLI inference pipeline |
| **Phase 4** | Benchmarking, Runtime Container Hardening & Remote Host Verification | `done` | Cached `BankInspector` (~9x speedup), multi-object `inspect_scene`, `hfor benchmark` (disjoint synthetic + `/data:ro` fixtures), hardened `runtime` container, WSL2 + `bsa@192.168.1.181` verification & [secondpass_handoff.md](research/secondpass_handoff.md) |

---

## 5. Future Track (`secondpass` — Pass 2 Overview)

Once `firstpass` is complete, a clean orphan `secondpass` branch will be bootstrapped with GPU-enabled Docker (`nvidia-container-runtime` on `bsa@192.168.1.181`):
1. **Pass 2 Phase 0–1**: GPU Docker scaffold + shared canonical graph schema ingestion.
2. **Pass 2 Phase 2**: Neural parent/child segmentation (YOLO / Grounding DINO + SAM 2) & high-resolution patch tiling inside canonicalized parent masks.
3. **Pass 2 Phase 3**: Dense self-supervised visual embeddings (`timm` / `transformers` DINOv2) + FAISS nominal memory bank ($S_{\text{mem}}$).
4. **Pass 2 Phase 4**: PyTorch JEPA latent predictor $(z_{\text{parent}}, z_{\text{context}}, \Delta p) \rightarrow \hat{z}_{\text{child}}$ ($S_{\text{JEPA}}$), fused scoring ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$), and spatial residual heatmaps.
