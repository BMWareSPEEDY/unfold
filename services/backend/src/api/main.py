"""
ScanSpace / Unfold — FastAPI Application
Delivers:
- Case metadata and spatial manifests
- Precomputed 3D GLB anatomical and finding meshes
- 2D CT slice extraction and windowed image tiles
- Verified multi-reader consensus findings and 2D contour paths
"""

import os
import json
import math
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import numpy as np
import SimpleITK as sitk
from PIL import Image
import io

from src.ai.clinical_scoring import compute_brock_and_fleischner, simulate_progression, TrajectoryType
from src.ai.gemini_service import (
    chat_with_copilot,
    generate_doctor_questions,
    simplify_radiology_report,
    analyze_uploaded_ct_image,
    analyze_uploaded_radiology_report,
)

app = FastAPI(
    title="ScanSpace Backend API",
    description="Evidence-linked medical image visualization & patient education service",
    version="1.0.0"
)

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
PRECOMPUTED_DIR = os.path.join(BASE_DIR, "data", "precomputed")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "ScanSpace Backend"}


@app.get("/api/cases")
def list_cases():
    """Returns all available precomputed CT study cases."""
    cases = []
    if os.path.exists(PRECOMPUTED_DIR):
        for entry in os.listdir(PRECOMPUTED_DIR):
            manifest_file = os.path.join(PRECOMPUTED_DIR, entry, "manifest.json")
            if os.path.exists(manifest_file):
                with open(manifest_file, "r") as f:
                    data = json.load(f)
                    cases.append({
                        "case_id": data.get("case_id", entry),
                        "patient_id": data.get("patient_id"),
                        "dataset_source": data.get("dataset_source"),
                        "dimensions": data.get("dimensions"),
                        "spacing": data.get("spacing"),
                        "finding_type": data.get("finding", {}).get("type", "Nodule")
                    })
    return {"cases": cases}


@app.get("/api/cases/{case_id}/manifest")
def get_case_manifest(case_id: str):
    """Returns spatial metadata, transform matrices, and mesh summaries."""
    manifest_file = os.path.join(PRECOMPUTED_DIR, case_id, "manifest.json")
    if not os.path.exists(manifest_file):
        raise HTTPException(status_code=404, detail=f"Case {case_id} manifest not found")
    with open(manifest_file, "r") as f:
        return json.load(f)


@app.get("/api/cases/{case_id}/finding")
def get_case_finding(case_id: str):
    """Returns verified finding coordinates, multi-reader consensus, and 2D contours."""
    finding_file = os.path.join(PRECOMPUTED_DIR, case_id, "finding.json")
    if not os.path.exists(finding_file):
        raise HTTPException(status_code=404, detail=f"Case {case_id} finding not found")
    with open(finding_file, "r") as f:
        return json.load(f)


@app.get("/api/cases/{case_id}/meshes/{filename}")
def get_mesh_file(case_id: str, filename: str):
    """Streams binary GLB 3D meshes for organs and findings."""
    mesh_path = os.path.join(PRECOMPUTED_DIR, case_id, filename)
    if not os.path.exists(mesh_path):
        raise HTTPException(status_code=404, detail=f"Mesh {filename} for case {case_id} not found")
    return FileResponse(mesh_path, media_type="model/gltf-binary")


# In-memory cached volume for fast slice extraction
_CACHED_VOLUME = {}

def get_loaded_volume(case_id: str) -> np.ndarray:
    if case_id in _CACHED_VOLUME:
        return _CACHED_VOLUME[case_id]
    
    # Load from raw DICOM directory or precomputed work volume
    nii_path = os.path.join(RAW_DIR, "LIDC-IDRI-0001", "work", "input_volume.nii.gz")
    if os.path.exists(nii_path):
        img = sitk.ReadImage(nii_path)
        arr = sitk.GetArrayFromImage(img)  # (slices, rows, cols) -> (Z, Y, X)
        _CACHED_VOLUME[case_id] = arr
        return arr
    raise HTTPException(status_code=404, detail="Underlying CT volume not found")


@app.get("/api/cases/{case_id}/slice/{axis}/{slice_idx}")
def get_slice_image(
    case_id: str,
    axis: str,
    slice_idx: int,
    window_center: float = Query(-600.0, description="Hounsfield Units center (e.g. -600 for lung)"),
    window_width: float = Query(1500.0, description="Hounsfield Units width (e.g. 1500 for lung)"),
    isotropic: bool = Query(True, description="Whether to bilinearly resample to isotropic aspect ratio")
):
    """
    Renders an orthogonal CT slice (axial, coronal, or sagittal)
    formatted as a PNG image with standard medical windowing applied.
    When isotropic is True, resamples the vertical axis according to slice thickness (2.5 mm vs 0.7 mm).
    """
    vol = get_loaded_volume(case_id)
    slices, rows, cols = vol.shape

    if axis == "axial":
        if not (0 <= slice_idx < slices):
            raise HTTPException(status_code=400, detail=f"Slice index out of bounds [0, {slices-1}]")
        raw_slice = vol[slice_idx, :, :]
    elif axis == "coronal":
        if not (0 <= slice_idx < rows):
            raise HTTPException(status_code=400, detail=f"Slice index out of bounds [0, {rows-1}]")
        raw_slice = vol[:, slice_idx, :]
    elif axis == "sagittal":
        if not (0 <= slice_idx < cols):
            raise HTTPException(status_code=400, detail=f"Slice index out of bounds [0, {cols-1}]")
        raw_slice = vol[:, :, slice_idx]
    else:
        raise HTTPException(status_code=400, detail="Axis must be axial, coronal, or sagittal")

    # Apply CT windowing: window_center (C) and window_width (W)
    # min_val = C - W/2, max_val = C + W/2
    min_hu = window_center - (window_width / 2.0)
    max_hu = window_center + (window_width / 2.0)
    
    clipped = np.clip(raw_slice, min_hu, max_hu)
    normalized = ((clipped - min_hu) / (max_hu - min_hu) * 255.0).astype(np.uint8)

    # For non-axial slices, DICOM orientation has Z inverted (Inf->Sup); flip vertically for standard anatomical viewing
    if axis in ["coronal", "sagittal"]:
        normalized = np.flipud(normalized)

    img = Image.fromarray(normalized)

    # Resample coronal and sagittal slices to isotropic physical proportions
    if isotropic and axis in ["coronal", "sagittal"]:
        # Spacing: dx=0.703125 mm, dz=2.5 mm -> scale factor = 2.5 / 0.703125 = 3.555556
        iso_h = int(round(slices * (2.5 / 0.703125)))
        img_w = cols if axis == "coronal" else rows
        img = img.resize((img_w, iso_h), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


# ==============================================================================
# Clinical Decision Support & Longitudinal Progression Simulator (Local Edge)
# ==============================================================================

@app.get("/api/cases/{case_id}/risk-assessment")
def get_case_risk_assessment(case_id: str):
    """
    Returns Brock University (PanCan) Malignancy Probability and
    Fleischner Society 2017 clinical guideline matching for the case.
    """
    finding_path = os.path.join(PRECOMPUTED_DIR, case_id, "finding.json")
    if not os.path.exists(finding_path):
        finding_path = os.path.join(PRECOMPUTED_DIR, case_id, "finding_nodule.json")

    diameter_mm = 23.4
    volume_mm3 = 4214.74
    attenuation = "Solid"
    lobe = "Right Lower Lobe (RLL)"
    
    if os.path.exists(finding_path):
        with open(finding_path, "r") as f:
            finding_data = json.load(f)
            metrics = finding_data.get("metrics", {})
            diameter_mm = metrics.get("equivalent_diameter_mm", 23.4)
            volume_mm3 = metrics.get("volume_mm3", 4214.74)
            finding_type = finding_data.get("type", "")
            if "Ground Glass" in finding_type or "Sub-solid" in finding_type:
                attenuation = "Sub-solid / Ground Glass"
            loc = finding_data.get("location", {})
            if "target_slice_axial" in loc:
                target_slice = loc["target_slice_axial"]
                if target_slice > 100:
                    lobe = "Right Upper / Mid Lobe"

    return compute_brock_and_fleischner(
        diameter_mm=diameter_mm,
        volume_mm3=volume_mm3,
        lobe=lobe,
        attenuation=attenuation,
    )


@app.get("/api/cases/{case_id}/simulate")
def get_case_progression_simulation(
    case_id: str,
    months: float = Query(0.0, ge=0.0, le=12.0, description="Follow-up timepoint in months (0 to 12)"),
    trajectory: TrajectoryType = Query("malignant", description="Trajectory: malignant | stable | response"),
    custom_diameter_mm: Optional[float] = Query(None, gt=0.0, le=120.0, description="Optional custom baseline diameter from uploaded scan/report"),
):
    """
    Computes mathematical volumetric progression or treatment regression over time (0-12 months).
    """
    finding_path = os.path.join(PRECOMPUTED_DIR, case_id, "finding.json")
    if not os.path.exists(finding_path):
        finding_path = os.path.join(PRECOMPUTED_DIR, case_id, "finding_nodule.json")

    diameter_mm = 23.4
    volume_mm3 = 4214.74
    if custom_diameter_mm is not None:
        diameter_mm = custom_diameter_mm
        radius_mm = diameter_mm / 2.0
        volume_mm3 = round((4.0 / 3.0) * math.pi * (radius_mm ** 3), 1)
    elif os.path.exists(finding_path):
        with open(finding_path, "r") as f:
            finding_data = json.load(f)
            metrics = finding_data.get("metrics", {})
            diameter_mm = metrics.get("equivalent_diameter_mm", 23.4)
            volume_mm3 = metrics.get("volume_mm3", 4214.74)

    return simulate_progression(
        months=months,
        trajectory=trajectory,
        base_diameter_mm=diameter_mm,
        base_volume_mm3=volume_mm3,
    )


# ==============================================================================
# Cloud AI Orchestration Routes (Powered by Gemini 3.8 Flash — Zero PII Sent)
# ==============================================================================

class CopilotChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = None
    current_state: Optional[Dict[str, Any]] = None


class DoctorQuestionsRequest(BaseModel):
    patient_concerns: Optional[str] = ""


class SimplifyReportRequest(BaseModel):
    clinical_text: Optional[str] = ""


class AnalyzeImageRequest(BaseModel):
    image_base64: str
    mime_type: Optional[str] = "image/png"
    patient_notes: Optional[str] = ""


class AnalyzeReportRequest(BaseModel):
    report_text: str


@app.post("/api/ai/chat")
async def ai_copilot_chat(req: CopilotChatRequest):
    """
    Conversational AI Co-Pilot with structured UI tool-calling actions.
    """
    return await chat_with_copilot(
        message=req.message,
        history=req.history,
        current_state=req.current_state,
    )


@app.post("/api/ai/doctor-questions")
async def ai_doctor_questions(req: DoctorQuestionsRequest):
    """
    Generates personalized Pre-Consultation Checklist questions for the pulmonologist visit.
    """
    return await generate_doctor_questions(patient_concerns=req.patient_concerns or "")


@app.post("/api/ai/simplify-report")
async def ai_simplify_report(req: SimplifyReportRequest):
    """
    Translates technical radiology prose into calm, plain-English patient takeaways.
    """
    return await simplify_radiology_report(clinical_text=req.clinical_text or "")


@app.post("/api/ai/analyze-image")
async def ai_analyze_uploaded_image(req: AnalyzeImageRequest):
    """
    Idea 5: 'Snapshot-to-Insight' Multimodal Gemini Vision Pipeline.
    Analyzes a single 2D CT photograph or screenshot, extracts bounding boxes and size,
    and projects the finding onto the 3D anatomical atlas.
    """
    return await analyze_uploaded_ct_image(
        image_base64=req.image_base64,
        mime_type=req.mime_type or "image/png",
        patient_notes=req.patient_notes or "",
    )


@app.post("/api/ai/analyze-report")
async def ai_analyze_uploaded_report(req: AnalyzeReportRequest):
    """
    Idea 6: 'Radiology Report PDF / Text Decoder' & Report-to-3D Synthesis.
    Parses clinical report text, extracts measurements and sentence-by-sentence breakdown,
    and projects onto the 3D anatomical atlas.
    """
    return await analyze_uploaded_radiology_report(report_text=req.report_text)

