# Pass 1 (`firstpass`) Baseline & Pass 2 (`secondpass`) Handoff

## 1. Pass 1 Completion Summary

Pass 1 (`firstpass`) is complete, verified end-to-end inside hardened Docker containers on both the local WSL2 development host and the remote Pop!_OS GPU host (`bsa@192.168.1.181`), and delivers:

- **Canonical Hierarchical Graph Contract (`hfor.schema`)**: Immutable Pydantic v2 `HierarchyGraph` (`schema_version = "1.0.0"`) preserving parent–child trees, canonicalized parent poses, relative geometry, and Pass 2 extension slots.
- **Deterministic Synthetic & Fixture Datasets (`hfor.datasets`)**: Three depth-2 assembly archetypes (`octagonal_sign`, `circular_badge`, `rectangular_plate`) and six Pass 1 micro-anomaly injectors, plus disk loaders for `/data` mounts.
- **Classical Extraction & Vectorized Descriptors (`hfor.extraction`, `hfor.descriptors`)**: `RETR_TREE` hierarchy extraction with concentric border filtering, `minAreaRect`/Procrustes canonicalization, and 49-D vectorized EFD + Persoon–Fu + geometric descriptors.
- **Statistical Reference Bank, Slot Matcher & Overlays (`hfor.models`, `hfor.anomaly`, `hfor.viz`)**: Pure-JSON `NominalReferenceBank`, `BankInspector` cached scorer (~9x warm speedup), symmetry-aware Hungarian slot matcher, multi-object `inspect_scene`, and pure-OpenCV pixel/contour anomaly overlays.
- **Offline Benchmarking & Hardened Runtime (`hfor.benchmark`, `Dockerfile`, `docker-compose.yml`)**: Disjoint-seed synthetic, multi-object, and `/data` fixture runners exposed via `hfor benchmark`, packaged in a non-root, wheel-installed `runtime` image running with `read_only: true`, `/tmp` `tmpfs`, `cap_drop: [ALL]`, and `no-new-privileges:true`.

---

## 2. Verified Cross-Host Pass 1 Baselines

Both hosts ran the exact same Docker images (`hfor-dev:local`, `hfor-runtime:local`) and `hfor benchmark --mode all --data-dir /data` (disjoint `train_seed=42`, `eval_seed=1042`, plus 27-sample `/data:ro` manifest fixture with `seed=77`):

| Metric | Local WSL2 (`12 vCPU`) | Remote Pop!_OS (`24 vCPU`) |
| :--- | :---: | :---: |
| **Synthetic Samples** | 18 nominal, 36 anomalous | 18 nominal, 36 anomalous |
| **True Positive Rate (TPR)** | `97.22%` | `97.22%` |
| **False Positive Rate (FPR)** | `0.00%` | `0.00%` |
| **Precision / F1 Score** | `100.00%` / `98.59%` | `100.00%` / `98.59%` |
| **Archetype Accuracy** | `100.00%` | `100.00%` |
| **Nominal Slot Recall** | `100.00%` | `100.00%` |
| **Warm Mean Latency (with overlay)** | `51.51 ms` (`19.4 FPS`) | `44.70 ms` (`22.4 FPS`) |
| **Cold Mean Latency (uncached)** | `462.46 ms` | `404.60 ms` |
| **Warm Cache Speedup** | `8.98x` (`1432.60 ms` compile) | `9.05x` (`1137.78 ms` compile) |
| **Multi-Object Scene Accuracy (4 scenes / 11 objects)** | `100%` count / `100%` class / `100%` anomaly | `100%` count / `100%` class / `100%` anomaly |
| **Multi-Object Latency** | `140.32 ms`/scene (`51.03 ms`/obj) | `120.77 ms`/scene (`43.92 ms`/obj) |
| **Mounted `/data:ro` (27 samples)** | `100%` class / `100%` det / `100%` IoU (`48.89 ms`) | `100%` class / `100%` det / `100%` IoU (`42.15 ms`) |

### Per-Anomaly Detection & Localization Breakdown (Identical Across Hosts)

| Anomaly Type | Samples | Detection | Exact Type | IoU Hit (`>= 0.25`) | Center Hit | Mean IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `extra_child` | 6 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.841` |
| `missing_child` | 6 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.781` |
| `rotation_shift` | 6 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.977` |
| `scale_shift` | 6 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.979` |
| `shape_defect` | 6 | `83.3%` | `83.3%` | `83.3%` | `83.3%` | `0.824` |
| `spatial_drift` | 6 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.988` |

---

## 3. Shared Schema Continuity Contract for Pass 2 (`secondpass`)

Pass 2 MUST emit `HierarchyGraph` (`schema_version = "1.0.0"`) documents compatible with Pass 1 consumers by populating the reserved Pass 2 fields defined in `src/hfor/schema/graph.py`:

1. **`HierarchyNode.embedding_ref` (`EmbeddingRef`)**:
   - Store dense backbone embeddings (`backbone`, `embedding_dim`, `index_name`, `vector_id`, and optional inline `inline_vector` or FAISS/Qdrant pointer).
2. **`HierarchyNode.jepa_residual` (`JepaResidual`)**:
   - Store latent prediction diagnostics (`predictor_version`, `l2_residual`, `cosine_distance`, `context_node_ids`, `predicted_embedding_ref`).
3. **`HierarchyNode.statistical_scores` (`StatisticalScores`)**:
   - Populate `memory_bank_score` ($S_{\text{mem}}$), `jepa_residual_score` ($S_{\text{JEPA}}$), `structural_delta_score` ($S_{\text{struct}}$), and `fused_anomaly_score` ($S_{\text{total}}$).
4. **`AnomalyType` Pass 2 Categories**:
   - `APPEARANCE_DEFECT` (`"appearance_defect"`): subtle texture, staining, discoloration, or surface scratches lacking strong binary contour edges.
   - `JEPA_CONTEXT_MISMATCH` (`"jepa_context_mismatch"`): child/patch embeddings violating parent-conditioned latent expectations.

---

## 4. Classical Pass 1 Gaps That Pass 2 Addresses

1. **Blurred/Low-Contrast Subtle Shape Defects**: On `eval_seed=1042`, 1 of 6 `shape_defect` cases (`octagonal_sign` `center_bar` `notch` under `blur_sigma=0.6`, `noise_std=3.0`, `scale=0.90`) yielded `mahal=6.259` (just below the `6.3` nominal false-positive guard) while `ocsvm_score=+0.047` flagged it. Dense local patch embeddings + JEPA latent residuals capture local boundary notches independently of global 42-D FD variance.
2. **Non-Geometric Surface / Texture Anomalies**: Binary thresholding and `RETR_TREE` cannot observe surface discoloration, micro-scratches, or material defects inside uniform regions.
3. **Background Clutter & Partial Occlusion**: Global Otsu/adaptive thresholding assumes clean figure–ground contrast; Pass 2 neural detectors (YOLO / Grounding DINO + SAM 2) decouple part localization from binary thresholding.

---

## 5. Remote GPU Host Readiness & `secondpass` Bootstrap Checklist

Verified via SSH on `bsa@192.168.1.181`:
- **GPU**: `NVIDIA GeForce RTX 4070 Laptop GPU` (`8188 MiB` VRAM, driver `580.178.04`)
- **Docker**: `Docker version 29.10.2`, `Docker Compose version v5.8.1`, `nvidia-container-runtime` registered under `docker info` (`"nvidia": {"path": "nvidia-container-runtime", ...}`)
- **Branch Bootstrap (Next Session)**:
  1. Create a clean orphan `secondpass` branch (`git checkout --orphan secondpass && git rm -rf .`) with **zero files imported** from `master` or `core`.
  2. Copy/re-establish only the shared `HierarchyGraph` v1.0.0 schema contract, `AGENTS.md`, and `docs/` governance structure.
  3. Stand up GPU-enabled multi-stage `Dockerfile` (`nvidia/cuda` / PyTorch + `timm` / `transformers` + `ultralytics` / SAM 2 + FAISS) and verify `nvidia-smi` inside Docker on `bsa@192.168.1.181`.
