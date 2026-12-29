# ScanSpace / Unfold — Complete System Architecture & Execution Specification

**Status:** Approved Master Technical Specification & Execution Blueprint  
**Target Environment:** Local Apple M5 Pro (15-core, 48 GB Unified Memory, macOS) + Gemini API Cloud Explanation Service  
**Repository Architecture:** Monorepo (`apps/web` and `services/backend`)

---

## 1. Executive Summary & Core Product Mission

ScanSpace (Unfold) is a research prototype and patient-education platform. Its objective is to help patients and students understand complex CT scans and associated radiology reports by explicitly connecting **2D imaging evidence**, a **patient-specific 3D anatomical reconstruction**, and a **plain-language explanation** that preserves clinical uncertainty.

### Core Non-Negotiables
1. **CT Volume is the Absolute Source of Truth:** All voxel intensities (Hounsfield Units), voxel spacing, origin, and directional affines are canonical. Generative AI is strictly forbidden from inventing anatomical structures or guessing 3D coordinates from text.
2. **Explicit Data Provenance:** Every UI element must clearly display its origin:
   - Ground Truth 2D CT Slices (DICOM/NIfTI source)
   - Pretrained Anatomical Segmentation (TotalSegmentator / MONAI)
   - Dataset-Annotated Finding (LIDC-IDRI radiologist contours / consensus)
   - Demo Radiology Report (Clearly labeled synthetic/sample report)
   - AI Plain-Language Assistant (Gemini API, bounded strictly by report excerpts)
3. **Local-First Privacy Architecture:** Volume loading, segmentation, surface extraction, mesh simplification, and slice viewing run entirely on the local machine. Only minimal, de-identified report excerpts are sent to external LLMs.

---

## 2. Technical Stack & Monorepo Organization

```text
Unfold/
├── ScanSpace_Project_Specification.md   # Initial master specification
├── apps/
│   └── web/                             # Next.js (TypeScript) + Tailwind CSS
│       ├── src/
│       │   ├── components/
│       │   │   ├── viewer-3d/           # Three.js 3D viewport (organ meshes, nodule surface, camera sync)
│       │   │   ├── viewer-2d/           # Cornerstone3D v2 MPR viewports (Axial, Coronal, Sagittal)
│       │   │   ├── sidebar/             # Tabbed Right Sidebar (Findings, Report, Provenance, Gemini Chat)
│       │   │   └── common/              # Status badges, provenance tags, error boundaries
│       │   ├── lib/
│       │   │   ├── coordinates.ts       # Coordinate system conversions: World (mm) ↔ Voxel (i,j,k) ↔ Three.js
│       │   │   ├── cornerstone-init.ts  # Cornerstone3D engine initialization & tools setup
│       │   │   └── api-client.ts        # Typed client for backend communication
│       │   └── pages/ or app/
├── services/
│   └── backend/                         # Python 3 + FastAPI Service
│       ├── src/
│       │   ├── core/
│       │   │   ├── dicom_io.py          # DICOM/NIfTI loader, header extraction, metadata validator
│       │   │   ├── coordinates.py       # Affine transform matrices, spacing & orientation verifier
│       │   │   ├── segmentation.py      # TotalSegmentator pipeline (Apple Silicon MPS / CPU)
│       │   │   ├── meshing.py           # Marching cubes (scikit-image) + Laplacian smoothing + trimesh decimation
│       │   │   └── lidc_parser.py       # pylidc integration with 50% consensus & fallback XML parser
│       │   ├── api/
│       │   │   ├── routes_cases.py      # Case metadata, slice serving, precomputed GLB delivery
│       │   │   ├── routes_process.py    # Secondary on-demand processing endpoint
│       │   │   └── routes_explain.py    # Gemini API client with strict grounding guardrails
│       │   └── main.py
├── data/
│   ├── raw/                             # Downloaded LIDC-IDRI cases (DICOM series / XML)
│   ├── precomputed/                     # Precomputed GLB meshes, consensus masks, metadata JSON
│   └── sample_reports/                  # Curated demonstration radiology reports
```

---

## 3. Data Plan: LIDC-IDRI Curation & Ground-Truth Findings

### 3.1. Targeted Dataset Strategy (Curated Subset over Bulk)
- Avoid uncompressed bulk downloads (~130 GB).
- **Primary Demonstration Case:** Select 1 well-documented LIDC-IDRI case exhibiting:
  - Clean, complete axial thin-slice CT series.
  - At least one radiologist-annotated solid or sub-solid lung nodule with multi-reader consensus.
  - Complete XML annotation files.
- **Secondary Evaluation Cases:** 2–3 diverse test cases downloaded to benchmark the automated pipeline.

### 3.2. Nodule Annotation Processing (`pylidc` + Safeguards)
1. **Contour Extraction:** Use `pylidc` to cluster multi-radiologist segmentations for the targeted nodule.
2. **Consensus Mask:** Generate a **50% consensus mask** (voxels where at least half of the annotating radiologists agreed).
3. **Explicit Labeling:** Frontend and metadata explicitly flag this as a *derived consensus annotation*, detailing the number of contributing radiologists and their agreement metrics.
4. **Fallback:** Preserve direct XML parsing routines in `services/backend/src/core/lidc_parser.py` if `pylidc` encounters formatting anomalies.
5. **End-to-End Alignment Gate:** Before rendering:
   - Verify coordinate transformation from DICOM patient coordinates `(X, Y, Z)` to voxel indices `(i, j, k)`.
   - Validate overlay against axial, coronal, and sagittal slice slices.
   - Project the verified boundary onto the Three.js 3D mesh.

---

## 4. Anatomical Segmentation & Mesh Extraction Pipeline

### 4.1. Core Anatomical Target Structures
For the initial MVP release, prioritize 5 foundational anatomical structures:
1. **Lungs:** Left Lung and Right Lung (separate masks / distinct meshes).
2. **Airways:** Trachea and primary bronchi tree.
3. **Bones:** Spine and Rib cage (high-contrast bone threshold/segmentation).
4. **Cardiovascular / Mediastinum:** Heart and ascending/descending Aorta.
5. **Finding:** Target Lung Nodule (isolated surface mesh extracted from the verified consensus mask).

*Future extension:* Expandable to TotalSegmentator's complete 104-class set (liver, kidneys, spleen, etc.) once the core 5 are validated.

### 4.2. Surface Extraction & Mesh Optimization
1. **Isosurface Generation:** scikit-image Marching Cubes on binary label masks using original voxel spacing $(s_x, s_y, s_z)$.
2. **Transformation:** Explicit multiplication by the volume's direction affine matrix and origin translation to position vertices in physical patient space (millimeters).
3. **Refinement & Decimation:**
   - Conservative surface smoothing (Laplacian smoothing with low iterations to prevent volume shrinkage).
   - Quadric edge-collapse decimation via `trimesh` to achieve target polygon count (~50k–100k faces per organ) for 60 FPS web rendering.
   - Validation step: Compare bounding boxes and centroids between raw voxel masks and final decimated meshes to guarantee $<0.5\text{ mm}$ drift.
4. **Export Format:** Binary glTF (`.glb`) with Draco compression support.

### 4.3. Precomputation vs. Live Processing
- **Precomputed Demo Pipeline:** Primary demo cases are segmented and meshed offline, with artifacts cached under `data/precomputed/` to ensure instantaneous UI startup.
- **On-Demand Pipeline:** FastAPI endpoint accepts uploaded NIfTI/DICOM inputs, runs local PyTorch/MPS inference, and streams processing progress.

---

## 5. UI/UX Layout & Synchronized Interaction Architecture

### 5.1. Layout Structure
Designed to prevent cognitive overload by avoiding overcrowded screens:
- **Primary 3D Viewport (Three.js):**
  - Renders patient-specific anatomical organs with individual visibility toggles and opacity sliders (0.0 to 1.0).
  - Crosshair / marker highlighting the exact position of the nodule finding.
  - OrbitControls for pan, tilt, and zoom.
  - *Post-MVP:* Add clipping planes and advanced mesh controls only after baseline works reliably.
- **Multi-Planar 2D Viewports (Cornerstone3D v2):**
  - Synchronized Axial, Coronal, and Sagittal viewports.
  - Standard lung windowing (e.g., Window Width: 1500 HU, Window Center: -600 HU) and bone windowing presets.
  - Real-time crosshairs tracking active slice coordinates.
  - Dynamic overlay of the verified nodule contour on intersecting slices.
- **Right Sidebar (Tabbed Navigation):**
  - **Tab 1: Findings:** List of verified findings (e.g., "Finding 001: Right Lower Lobe Solid Nodule, 8.2 mm consensus diameter").
  - **Tab 2: Radiology Report:** Clearly labeled synthetic demonstration clinical report with interactive excerpt highlighting.
  - **Tab 3: Data Provenance:** Inspection panel showing scan parameters, slice thickness, model versions, annotator consensus details, and uncertainty scores.
  - **Tab 4: Explanation Assistant:** Gemini-powered interactive dialogue explaining technical findings and clinical terminology in plain language.

### 5.2. Bi-Directional Synchronized Evidence-Linking Workflow
1. **Selecting a Finding in Sidebar:**
   - Three.js camera smoothly animates and centers on the 3D nodule mesh; surrounding lung opacity lowers to highlight the finding.
   - Cornerstone3D viewports automatically navigate (jump) to the exact Axial, Coronal, and Sagittal slice indices matching the nodule centroid.
   - Crosshairs center on the finding; verified 2D contour is highlighted.
   - Supporting sentence in the sample radiology report is highlighted with a provenance tag.
2. **Navigating Slices in 2D Viewport:**
   - Crosshair position updates physical $(X, Y, Z)$ world coordinates.
   - Three.js plane indicator moves synchronously through the 3D volume.

---

## 6. Report Parsing & Gemini Explanation Guardrails

### 6.1. Curated Sample Report
- Paired with the primary LIDC-IDRI demo case.
- Clearly watermarked and labeled in the UI: `DEMONSTRATION SAMPLE REPORT — NOT AN ACTUAL PATIENT RECORD`.
- Contains realistic clinical phrasing, anatomical descriptors, measurements, and explicit clinical uncertainties (e.g., *"Cannot exclude early granulomatous etiology; recommend 3-month low-dose CT follow-up."*).

### 6.2. LLM Assistant Guardrails (Stage 8)
- **Engine:** Google Gemini API (`GEMINI_API_KEY` loaded exclusively from backend environment variables; never exposed to browser).
- **Prompt Guardrails:**
  1. **Strict Context Grounding:** Assistant answers solely using the supplied report excerpt and basic anatomical definitions.
  2. **Preservation of Uncertainty:** The model must preserve hedging phrases (*"indeterminate"*, *"cannot exclude"*, *"suspicious for"*) and never convert possibilities into definitive diagnoses.
  3. **No Diagnostic or Treatment Advice:** Hard refusal instructions against suggesting medications, surgery, prognosis, or contradicting healthcare providers.
  4. **No Coordinate Fabrication:** The model is strictly prohibited from inferring or generating spatial coordinates or voxel bounding boxes from prose.
  5. **Provenance Transparency:** Every explanation references the exact sentence from the report.

---

## 7. Phased Implementation Roadmap

### Phase 1: Medical Imaging Core & Coordinate Verification
- Setup monorepo: `apps/web` (Next.js) and `services/backend` (FastAPI).
- Download primary LIDC-IDRI demonstration case.
- Implement `dicom_io.py` and `lidc_parser.py` with `pylidc`.
- **Validation Gate:** Calculate voxel-to-world affine matrix; confirm nodule contour overlays match ground-truth slice features exactly.

### Phase 2: Segmentation, Meshing & Precomputed Cache
- Run TotalSegmentator on primary demo scan to generate masks for the 5 target structures.
- Implement Marching Cubes and `trimesh` decimation pipeline.
- Export optimized `.glb` models to `data/precomputed/`.
- **Validation Gate:** Check mesh boundary against binary masks; guarantee $<0.5\text{ mm}$ drift and smooth rendering performance in browser.

### Phase 3: Synchronized 2D/3D Frontend
- Integrate Three.js in `apps/web` with orbit controls, organ visibility, and opacity management.
- Integrate Cornerstone3D v2 with Axial, Coronal, and Sagittal MPR viewports.
- Connect bidirectional coordinate synchronization between Three.js and Cornerstone3D.
- **Validation Gate:** Clicking nodule in 3D immediately centers all three 2D viewports on the correct slice.

### Phase 4: Tabbed Sidebar, Report Linking & Gemini Assistant
- Build the Right Sidebar with tabs: Findings, Report, Provenance, and Explanation.
- Link findings selection to report text highlighting.
- Implement FastAPI endpoint for Gemini API with strict system instructions and structured citation responses.
- Implement fallback mode when API key is unset or offline.

### Phase 5: Verification, Polish & Demonstration Hardening
- End-to-end verification of all acceptance criteria.
- Performance optimization (progressive mesh loading, responsive canvas sizing).
- Finalize documentation, setup scripts, and evaluation benchmarks.
