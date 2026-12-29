"""
ScanSpace / Unfold — DICOM & NIfTI Volume IO Module
Loads CT series, computes Hounsfield Units, validates geometry.
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pydicom
import SimpleITK as sitk
from .coordinates import CoordinateTransformer


class DicomVolumeLoader:
    def __init__(self, dicom_dir: str):
        self.dicom_dir = dicom_dir
        self.slices: List[pydicom.Dataset] = []
        self.volume_hu: Optional[np.ndarray] = None
        self.transformer: Optional[CoordinateTransformer] = None
        self.series_metadata: Dict[str, Any] = {}

    def load_and_validate(self) -> Tuple[np.ndarray, CoordinateTransformer]:
        """Loads all slices in directory, checks continuity, and scales to HU."""
        if not os.path.exists(self.dicom_dir):
            raise FileNotFoundError(f"DICOM directory {self.dicom_dir} does not exist")

        files = [
            os.path.join(self.dicom_dir, f)
            for f in os.listdir(self.dicom_dir)
            if f.endswith('.dcm') or not '.' in f
        ]
        
        valid_datasets = []
        for f in files:
            try:
                ds = pydicom.dcmread(f)
                if hasattr(ds, 'ImagePositionPatient') and hasattr(ds, 'PixelData'):
                    valid_datasets.append(ds)
            except Exception:
                continue

        if not valid_datasets:
            raise ValueError(f"No valid CT DICOM slices found in {self.dicom_dir}")

        # Sort slices by ImagePositionPatient Z (or along normal axis)
        # Using direction cosines for generalized slice ordering
        orientation = [float(x) for x in valid_datasets[0].ImageOrientationPatient]
        row_cos = np.array(orientation[0:3])
        col_cos = np.array(orientation[3:6])
        slice_normal = np.cross(row_cos, col_cos)

        valid_datasets.sort(
            key=lambda s: float(np.dot([float(x) for x in s.ImagePositionPatient], slice_normal))
        )
        self.slices = valid_datasets

        ref = self.slices[0]
        num_slices = len(self.slices)
        rows = int(ref.Rows)
        cols = int(ref.Columns)
        
        pixel_spacing = [float(x) for x in ref.PixelSpacing]
        dx, dy = pixel_spacing[1], pixel_spacing[0]  # col spacing (x), row spacing (y)
        
        # Calculate dz between consecutive slices
        positions = [
            np.array([float(x) for x in s.ImagePositionPatient])
            for s in self.slices
        ]
        spacings_z = [
            float(np.linalg.norm(positions[i+1] - positions[i]))
            for i in range(num_slices - 1)
        ]
        
        if spacings_z:
            dz = float(np.mean(spacings_z))
            # Verify slice spacing tolerance (must be within 0.05 mm consistency)
            max_diff = max(abs(s - dz) for s in spacings_z)
            if max_diff > 0.05:
                print(f"[WARNING] Non-uniform slice spacing detected: max delta={max_diff:.4f}mm")
        else:
            dz = float(getattr(ref, 'SliceThickness', 1.0))

        origin = tuple(float(x) for x in ref.ImagePositionPatient)
        spacing = (dx, dy, dz)
        direction = tuple(orientation)
        dimensions = (cols, rows, num_slices)

        self.transformer = CoordinateTransformer(
            origin=origin,
            spacing=spacing,
            direction=direction,
            dimensions=dimensions
        )

        # Assemble full 3D Volume in Hounsfield Units (HU)
        # Shape: (num_slices, rows, cols) -> (Z, Y, X)
        vol = np.zeros((num_slices, rows, cols), dtype=np.int16)
        
        for k, s in enumerate(self.slices):
            slope = float(getattr(s, 'RescaleSlope', 1.0))
            intercept = float(getattr(s, 'RescaleIntercept', 0.0))
            raw = s.pixel_array.astype(np.float32)
            hu = raw * slope + intercept
            vol[k, :, :] = np.clip(hu, -2048, 4096).astype(np.int16)

        self.volume_hu = vol
        
        self.series_metadata = {
            "patient_id": str(getattr(ref, 'PatientID', 'Unknown')),
            "study_instance_uid": str(getattr(ref, 'StudyInstanceUID', 'Unknown')),
            "series_instance_uid": str(getattr(ref, 'SeriesInstanceUID', 'Unknown')),
            "modality": str(getattr(ref, 'Modality', 'CT')),
            "dimensions": [cols, rows, num_slices],
            "spacing": [dx, dy, dz],
            "origin": list(origin),
            "hu_min": int(np.min(vol)),
            "hu_max": int(np.max(vol)),
            "hu_mean": float(np.mean(vol)),
            "transformer": self.transformer.to_dict()
        }

        return self.volume_hu, self.transformer
