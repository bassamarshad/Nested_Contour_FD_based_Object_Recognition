# Modernization Blueprint: Hierarchical Feature Object Detection, Recognition & Micro-Anomaly Localization

## 1. Full Context & Modernization Ask

### 1.1 Origin: 2016 Thesis Work
This blueprint builds directly on the 2016 C++ Visual Studio thesis repository:
- **Repository**: `bassamarshad/nested_contour_fd_based_object_recognition`
- **Solution / Project**: `Nested_FD_Test.sln` / `Nested_FD1.vcxproj`
- **Core Concept**: Nested contour hierarchy combined with Fourier descriptors (FDs) for object detection and recognition (demonstrated on structured road-sign models).

#### Original Archive Modules
| Stage | Original Files | Role |
| :--- | :--- | :--- |
| **Edge & Boundary Extraction** | `Deriche_Edge_Detector.h`, `laplacianEdgeDetector.h`, `ZhangSuenEdgeThinning.h`, `watershed.h`, `IPToolbox.h` | Multi-stage edge detection, thinning, and region/boundary segmentation. |
| **Fourier Descriptor & Feature Extraction** | `EllipticalFD.h`, `FDPersoonFu.h`, `FVExtract.h`, `RoadSignModels.h` | Compact shape signatures using Elliptic and Persoon–Fu Fourier descriptors mapped into hierarchical feature vectors. |
| **Matching & Parallelism** | `FVCompare.h`, `ParallelCompute.h` | Structural/descriptor comparison against stored reference models with parallelized execution. |
| **Driver & Test Assets** | `Source.cpp`, `stop1.jpg`, `README.md`, `Models/` (`STOP_SIGN.txt`, `YIELD_SIGN.txt`, `PEDESTRIAN_SIGN.txt`, `PEDESTRIAN_SIGN_CIRCLE.txt`, `SCHOOL_ZONE_SIGN.txt`, `WALK_SIGN.txt`) | End-to-end execution driver, test image, and stored road-sign model definitions. |

### 1.2 Modernization Objectives
The user requested a conceptual modernization of this pipeline with four core requirements:
1. **Preserve Hierarchical Features**: Continue building on parent–child hierarchical representations for object detection and recognition rather than flattening everything into a single black-box classifier.
2. **Two Distinct Passes**:
   - **Pass 1 — Minimal Modernization**: Upgrade the plumbing, geometry, and scoring while keeping the classical, explainable contour/shape hierarchy.
   - **Pass 2 — Full Modernization**: Leverage state-of-the-art, widely available, practical libraries and research implementations.
3. **Explore JEPA & Embeddings-Based Approaches**: Incorporate dense visual embeddings and Joint-Embedding Predictive Architectures (JEPA) into the hierarchical framework.
4. **High-Fidelity Localization for Micro-Anomalies**: Maintain exact spatial localization of both **parent** and **child** features so the system can pinpoint subtle micro-anomalies in known objects where the hierarchical feature map is already established.

---

## 2. Core Conceptual Shift: From Nested Contours to Hierarchical Embeddings & JEPA

In the original design, nested contours captured outer vs. inner boundaries (e.g., a sign's outer frame vs. inner symbols/text), while Fourier descriptors provided compact, invariant shape signatures.

In modern computer vision, that exact concept generalizes to a **Hierarchical Part-Whole Graph + Latent Predictive Anomaly Engine**:

1. **Parent Node (Macro Object)**:
   - The whole known object or assembly, localized and optionally pose-canonicalized.
   - Carries a global identity/structure embedding and defines the reference coordinate frame for all children.
2. **Child Nodes (Micro Parts / Sub-Regions)**:
   - Inner cutouts, symbols, seams, fasteners, edges, surface patterns, or fine-grained boundary segments.
   - Each child stores:
     - **Relative geometry**: offset $\Delta p = (\Delta x, \Delta y)$, scale ratio, orientation delta relative to parent.
     - **Structural role**: nesting depth, expected multiplicity/count, and parent-child topology.
     - **Local representation**: shape descriptor (Pass 1) or dense embedding vector $z_{\text{child}}$ (Pass 2).
3. **Embeddings-Based Micro-Anomaly Detection**:
   - Known-good objects are indexed in a multi-scale feature/embedding space.
   - A micro-anomaly occurs when the **parent** passes coarse recognition/pose checks, but a **child** patch or sub-part embedding exhibits high distance (cosine, Euclidean, or Mahalanobis) from nominal prototypes.
4. **JEPA-Style Cross-Scale Predictive Consistency**:
   - Instead of reconstructing raw pixels (which wastes model capacity on lighting, sensor noise, or benign texture shifts), a **Joint-Embedding Predictive Architecture (JEPA)** predicts the **latent embedding of a child/target region** from the **context embedding** (parent object and/or neighboring parts):
     $$\hat{z}_{\text{child}} = f_\phi\big(z_{\text{parent}}, z_{\text{context}}, \Delta p\big)$$
   - The anomaly residual is measured directly in embedding space:
     $$e_{\text{JEPA}} = \| z_{\text{child}} - \hat{z}_{\text{child}} \|_2$$
   - A high residual flags structural, geometric, or micro-defect deviations *even on parts that look visually plausible in isolation* because they violate parent-conditioned expectations.

---

## 3. Pass 1: Minimal Modernization (Classical/Geometric Hierarchy)

**Goal**: Preserve the explicit contour tree and explainable math of the 2016 thesis while replacing legacy boilerplate with modern, fast, maintainable tooling and statistical scoring.

### 3.1 Practical Stack & Libraries
- **OpenCV (Python `cv2` or C++17+)**:
  - Replace custom edge-thinning/watershed scaffolding with modern pipelines where helpful (Canny/Deriche variants, morphological cleanup, `findContours(..., RETR_TREE)` for explicit parent–child contour hierarchy).
  - Use `minAreaRect`, `fitEllipse`, and homography/affine warping to canonicalize parent pose before comparing children.
- **NumPy / SciPy**:
  - Vectorized computation of normalized Elliptic Fourier Descriptors (EFDs) and Persoon–Fu invariants.
  - Procrustes alignment for shape-to-shape comparison.
- **scikit-learn**:
  - Replace rigid hard-coded thresholds with per-node statistical modeling: Mahalanobis distance, Isolation Forest, or One-Class SVM across descriptor vectors and relative geometry ratios.

### 3.2 Architecture & Pipeline
1. **Preprocessing & Contour Extraction**: Generate clean binary/edge maps and extract the full contour tree via `RETR_TREE` (preserving `[next, previous, first_child, parent]` indices).
2. **Parent Canonicalization**: Identify top-level parent contours matching a known object class and normalize scale, rotation, and translation.
3. **Hierarchical Descriptor Tree Construction**: For every node (parent and children), compute:
   - Normalized Fourier descriptors (shape signature).
   - Area/perimeter ratios, solidity, eccentricity, and hu/geometric moments.
   - Parent-relative centroid offset $(\Delta x, \Delta y)$ and nesting depth.
4. **Nominal Model Comparison & Micro-Anomaly Localization**:
   - Match the parent node against the known object reference bank.
   - Traverse child slots: flag **missing/extra children**, **abnormal nesting depth**, **spatial drift**, or **shape descriptor distance exceeding threshold**.
   - Output exact bounding boxes/contours for every anomalous child node.

### 3.3 Strengths & Trade-offs
- **Strengths**: Very fast, CPU-friendly, minimal training data (can start from a handful of golden samples), and 100% geometrically explainable.
- **Trade-offs**: Sensitive to heavy occlusion, complex background clutter, and non-geometric surface defects (e.g., subtle discoloration, micro-scratches without strong edge contrast).

---

## 4. Pass 2: Full Modernization (Hierarchical Detectors + Dense Embeddings + JEPA)

**Goal**: Combine high-fidelity neural parent/child localization with self-supervised dense embeddings and JEPA-style predictive consistency to detect subtle micro-anomalies across both geometry and appearance.

### 4.1 Practical Stack & Widely Available Libraries
- **Hierarchical Localization (Parent & Child)**:
  - **Ultralytics YOLO** (Detection / OBB / Segmentation) for high-speed parent and known-child localization in production.
  - **Grounding DINO / RF-DETR + SAM / SAM 2 / SAM 3** for high-fidelity zero-shot or fine-tuned parent object masks and fine-grained child part segmentation.
- **Dense Visual & Patch Backbones**:
  - **`timm`** and **Hugging Face `transformers` / `peft`** for self-supervised dense vision encoders (e.g., DINOv2/DINOv3 families and JEPA-style backbones).
- **Vector Indexing & Nominal Memory Banks**:
  - **FAISS** or **Qdrant** for fast nearest-neighbor search over parent embeddings and per-child patch memory banks.
- **JEPA-Style Latent Predictor**:
  - **PyTorch** lightweight Transformer or MLP predictor trained exclusively on anomaly-free nominal objects using smooth $L_1$, cosine, or VICReg-regularized latent prediction loss.
- **Anomaly Visualization**:
  - Spatial residual heatmaps projected directly back into the canonicalized parent mask and child bounding regions.

### 4.2 End-to-End Architecture
1. **Stage A — High-Fidelity Parent & Child Localization**
   - Detect and segment the **parent object**; warp/canonicalize it into a standardized coordinate frame.
   - Simultaneously detect/segment explicit **child parts** (and/or tile a high-resolution multi-scale patch grid inside the parent mask for unannotated micro-features).
2. **Stage B — Multi-Level Embedding Extraction**
   - Extract global parent embedding $z_{\text{parent}}$ from the canonicalized parent crop.
   - Extract localized child/patch embeddings $\{z_{\text{child}}^{(i)}\}$ preserving spatial coordinates $\Delta p^{(i)}$ relative to the parent frame.
3. **Stage C — Dual Micro-Anomaly Scoring**
   - **Memory-Bank Distance ($S_{\text{mem}}$)**: Compare each child/patch embedding $z_{\text{child}}^{(i)}$ against its nominal slot's FAISS/Qdrant prototype bank.
   - **JEPA Predictive Residual ($S_{\text{JEPA}}$)**: Predict $\hat{z}_{\text{child}}^{(i)} = f_\phi(z_{\text{parent}}, z_{\text{context}}, \Delta p^{(i)})$ and compute residual $\|z_{\text{child}}^{(i)} - \hat{z}_{\text{child}}^{(i)}\|_2$.
   - **Structural Hierarchy Delta ($S_{\text{struct}}$)**: Verify expected child presence, count, relative pose, and parent-child containment.
4. **Stage D — Fused Localization Output**
   - Combine scores per child region:
     $$S_{\text{total}}^{(i)} = w_1 S_{\text{mem}}^{(i)} + w_2 S_{\text{JEPA}}^{(i)} + w_3 S_{\text{struct}}^{(i)}$$
   - Render a high-resolution anomaly overlay highlighting exact pixel coordinates, offending child IDs, and the primary failure mode (appearance/texture vs. latent contextual mismatch vs. structural/geometric drift).

---

## 5. Side-by-Side Comparison

| Dimension | Original 2016 Thesis | Pass 1: Minimal Modernization | Pass 2: Full Modernization |
| :--- | :--- | :--- | :--- |
| **Hierarchy Mechanism** | Nested contours from edge/thinning stages | OpenCV `RETR_TREE` contour tree + pose normalization | Parent–child object/part detectors/masks + multi-scale patch grid |
| **Feature Representation** | Elliptic & Persoon–Fu Fourier descriptors | Vectorized FDs + geometric invariants + relative pose | Dense self-supervised embeddings + relational positional tokens |
| **Anomaly / Matching Logic** | Hard-coded model comparison (`FVCompare.h`) | Mahalanobis / Isolation Forest / One-Class SVM per tree level | Memory-bank k-NN distance + JEPA latent prediction residual + graph delta |
| **Micro-Anomaly Sensitivity** | Strong on crisp shape/edge shifts | Strong on geometric, count, and positional defects | Strong on subtle texture, missing parts, micro-defects, and contextual violations |
| **Compute & Data Requirements** | Lightweight C++ CPU | Very light (CPU-friendly, few golden samples) | Moderate–high (GPU preferred; excels on unlabeled anomaly-free data) |
| **Explainability** | High (explicit contours & FDs) | High (explicit geometry, nesting & descriptor deltas) | High when paired with per-child scores & spatial JEPA residual maps |

---

## 6. Recommended Phased Roadmap

1. **Phase 1 — Baseline & Data Schema**: Define the canonical parent–child JSON/graph schema (node ID, class, bbox/mask, relative coordinates, parent ID, descriptor/embedding pointer) and establish a golden dataset of known-good objects plus representative micro-anomalies.
2. **Phase 2 — Pass 1 Prototype**: Build the OpenCV `RETR_TREE` + normalized FD + statistical scoring baseline to benchmark speed, geometric precision, and false-positive behavior on CPU.
3. **Phase 3 — Pass 2 Embedding Bank**: Plug in a pretrained dense vision encoder (via `timm` / `transformers`) + FAISS patch/part memory bank inside the canonicalized parent mask to capture non-geometric micro-anomalies.
4. **Phase 4 — JEPA Predictive Layer**: Train a lightweight PyTorch predictor to map $(z_{\text{parent}}, z_{\text{context}}, \Delta p) \rightarrow \hat{z}_{\text{child}}$ on anomaly-free nominal data, then fuse $S_{\text{JEPA}}$ with $S_{\text{mem}}$ and $S_{\text{struct}}$ for high-fidelity micro-anomaly localization.
