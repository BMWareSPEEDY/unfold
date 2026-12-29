"""
ScanSpace / Unfold — Complete Primary Case Pipeline Runner
1. Ingests and validates LIDC-IDRI-0001 DICOM series.
2. Extracts and verifies multi-reader nodule consensus and contours.
3. Runs TotalSegmentator for lungs, airways, and cardiovascular, plus high-res bone window.
4. Generates and validates 3D GLB meshes for all 5 structures + nodule.
5. Emits precomputed JSON manifests and GLBs into data/precomputed/case_001/.
"""

import os
import json
import numpy as np
from src.core.dicom_io import DicomVolumeLoader
from src.core.lidc_parser import LidcConsensusParser
from src.core.meshing import MeshExtractor
from src.core.segmentation import AnatomicalSegmenter


def run_pipeline(
    dicom_dir: str = "data/raw/LIDC-IDRI-0001/dicom",
    seg_parent_dir: str = "data/raw/LIDC-IDRI-0001/seg",
    output_dir: str = "data/precomputed/case_001"
):
    print("==================================================")
    print(" ScanSpace: Pipeline Execution for Primary Demo Case")
    print("==================================================")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load and Validate CT Volume
    print("\n[Step 1] Loading CT Volume & Geometry...")
    loader = DicomVolumeLoader(dicom_dir)
    volume_hu, transformer = loader.load_and_validate()
    print(f"Volume loaded successfully! Shape: {volume_hu.shape} (slices, rows, cols)")
    print(f"Spatial Spacing: {transformer.spacing} mm")
    print(f"LPS Origin: {transformer.origin} mm")

    # 2. Extract Multi-Reader Consensus Finding
    print("\n[Step 2] Processing Radiologist Annotations (Consensus finding)...")
    lidc_parser = LidcConsensusParser(transformer)
    seg_dirs = [
        os.path.join(seg_parent_dir, r)
        for r in ["reader1", "reader2", "reader3", "reader4"]
        if os.path.exists(os.path.join(seg_parent_dir, r))
    ]
    finding_data = lidc_parser.parse_dicom_segs(seg_dirs, consensus_threshold=0.5)
    print(f"Identified Finding: {finding_data['finding_id']}")
    print(f"Target Axial Slice: {finding_data['location']['target_slice_axial']}")
    print(f"Centroid (World LPS): {finding_data['location']['world_centroid_lps']}")
    print(f"Centroid (Three.js): {finding_data['location']['threejs_centroid']}")
    print(f"Equivalent Diameter: {finding_data['metrics']['equivalent_diameter_mm']} mm")

    # 3. Mesh Extractor & High-Def Isotropic Nodule Mesh
    print("\n[Step 3] Extracting High-Def Isotropic 3D Mesh for Nodule Finding...")
    mesher = MeshExtractor(transformer)
    nodule_mask = finding_data.pop("consensus_mask")  # Remove ndarray before JSON serialization
    nodule_mesh = mesher.extract_mesh_from_mask(
        nodule_mask,
        organ_name="nodule_consensus",
        target_faces=16000,
        isotropic_resample=True,
        smoothing_iterations=2
    )
    nodule_glb_path = os.path.join(output_dir, "finding_nodule.glb")
    mesher.export_glb(nodule_mesh, nodule_glb_path)
    nodule_val = mesher.validate_mesh_fidelity(nodule_mesh, nodule_mask)
    print(f"Saved High-Def Nodule GLB ({os.path.getsize(nodule_glb_path)} bytes)")
    print(f"Nodule Mesh Verification: {nodule_val}")

    # 4. TotalSegmentator Anatomy Segmentation
    print("\n[Step 4] Loading / Reusing Precomputed TotalSegmentator Masks...")
    segmenter = AnatomicalSegmenter(transformer)
    work_dir = "data/raw/LIDC-IDRI-0001/work"
    seg_output_dir = os.path.join(work_dir, "segmentations")
    
    seg_files = {}
    if os.path.exists(seg_output_dir):
        for f in os.listdir(seg_output_dir):
            if f.endswith('.nii.gz') or f.endswith('.nii'):
                name = f.replace('.nii.gz', '').replace('.nii', '')
                seg_files[name] = os.path.join(seg_output_dir, f)
    
    if not seg_files:
        print("[INFO] Running TotalSegmentator...")
        seg_files = segmenter.run_totalsegmentator(volume_hu, work_dir, fast_mode=True)
    else:
        print(f"[INFO] Reusing existing {len(seg_files)} segmentation masks.")

    print("\n[Step 5] Aggregating Anatomical Structures & Generating High-Def Isotropic Meshes...")
    structures = segmenter.aggregate_mvp_structures(volume_hu, seg_files)

    mesh_summary = {}
    organ_targets = {
        "lung_left": {"faces": 100000, "smooth": 2},
        "lung_right": {"faces": 100000, "smooth": 2},
        "airways": {"faces": 40000, "smooth": 2},
        "bones": {"faces": 250000, "smooth": 2},
        "cardiovascular": {"faces": 80000, "smooth": 2}
    }

    for organ_name, mask in structures.items():
        if not np.any(mask):
            print(f"[WARNING] Mask for {organ_name} is empty, skipping.")
            continue
        
        cfg = organ_targets.get(organ_name, {"faces": 80000, "smooth": 2})
        print(f"Generating high-def isotropic mesh for: {organ_name} (target: {cfg['faces']} faces)...")
        mesh = mesher.extract_mesh_from_mask(
            mask,
            organ_name=organ_name,
            target_faces=cfg["faces"],
            isotropic_resample=True,
            smoothing_iterations=cfg["smooth"]
        )
        glb_path = os.path.join(output_dir, f"organ_{organ_name}.glb")
        mesher.export_glb(mesh, glb_path)
        val = mesher.validate_mesh_fidelity(mesh, mask)
        mesh_summary[organ_name] = {
            "file": f"organ_{organ_name}.glb",
            "size_bytes": os.path.getsize(glb_path),
            "vertices": val["mesh_vertices"],
            "faces": val["mesh_faces"],
            "bounding_box_error_mm": val["bounding_box_error_mm"],
            "centroid_drift_mm": val["centroid_drift_mm"],
            "passed_tolerance": val["passed_tolerance"]
        }
        print(f"  -> Exported {organ_name}.glb ({mesh_summary[organ_name]['size_bytes']} bytes), faces={val['mesh_faces']}, drift={val['centroid_drift_mm']}mm")

    # 5. Export Metadata Manifest
    manifest = {
        "case_id": "case_001",
        "dataset_source": "LIDC-IDRI",
        "patient_id": loader.series_metadata["patient_id"],
        "series_instance_uid": loader.series_metadata["series_instance_uid"],
        "dimensions": loader.series_metadata["dimensions"],
        "spacing": loader.series_metadata["spacing"],
        "origin": loader.series_metadata["origin"],
        "hu_range": [loader.series_metadata["hu_min"], loader.series_metadata["hu_max"]],
        "transformer": transformer.to_dict(),
        "finding": finding_data,
        "meshes": mesh_summary
    }

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[Step 6] Saved pipeline manifest to {manifest_path}")

    # Also save finding details for fast UI queries
    finding_path = os.path.join(output_dir, "finding.json")
    with open(finding_path, "w") as f:
        json.dump(finding_data, f, indent=2)

    print("\n==================================================")
    print(" Primary Demo Pipeline Complete & Precomputed! ")
    print("==================================================")


if __name__ == "__main__":
    run_pipeline()
