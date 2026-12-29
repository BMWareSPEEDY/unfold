"""
ScanSpace / Unfold — LIDC Consensus Nodule Parser
Parses radiologist segmentation annotations (DICOM-SEG or XML),
computes 50% consensus masks, extracts 3D centroids, equivalent diameters,
and 2D boundary contour paths for Cornerstone3D overlay.
"""

import os
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pydicom
from scipy import ndimage
from .coordinates import CoordinateTransformer


class LidcConsensusParser:
    def __init__(self, transformer: CoordinateTransformer):
        self.transformer = transformer

    def parse_dicom_segs(self, seg_dirs: List[str], consensus_threshold: float = 0.5) -> Dict[str, Any]:
        """
        Parses multi-reader DICOM-SEG objects for a target case,
        accumulates individual reader binary masks, and calculates
        the consensus volume.
        
        :param seg_dirs: Directory paths containing each reader's DICOM-SEG file.
        :param consensus_threshold: e.g. 0.5 for >= 50% reader agreement.
        """
        cols, rows, slices = self.transformer.dimensions
        # Accumulated reader count array in shape (slices, rows, cols) -> (Z, Y, X)
        accumulator = np.zeros((slices, rows, cols), dtype=np.uint8)
        num_readers = 0
        reader_summaries = []

        for reader_dir in seg_dirs:
            dcm_files = [
                os.path.join(reader_dir, f)
                for f in os.listdir(reader_dir)
                if f.endswith('.dcm')
            ]
            if not dcm_files:
                continue

            try:
                ds = pydicom.dcmread(dcm_files[0], force=True)
                if not hasattr(ds, 'file_meta') or not getattr(ds.file_meta, 'TransferSyntaxUID', None):
                    ds.file_meta = pydicom.dataset.FileMetaDataset()
                    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            except Exception as e:
                print(f"[WARNING] Could not read SEG file in {reader_dir}: {e}")
                continue

            reader_name = os.path.basename(reader_dir)
            per_frame_seq = ds[0x5200, 0x9230].value if (0x5200, 0x9230) in ds else []
            num_frames = len(per_frame_seq)
            pixel_data = ds.pixel_array  # (frames, rows, cols)
            
            # Map each frame to its corresponding slice in the CT volume
            reader_mask = np.zeros((slices, rows, cols), dtype=bool)
            
            for frame_idx in range(num_frames):
                frame_meta = per_frame_seq[frame_idx]
                # Plane Position Sequence: (0020, 9113) -> Image Position Patient: (0020, 0032)
                plane_pos_seq = frame_meta[0x0020, 0x9113].value[0]
                pos_patient = plane_pos_seq[0x0020, 0x0032].value
                # Find matching slice index k
                # Convert world position to voxel
                vox = self.transformer.world_to_voxel(
                    float(pos_patient[0]),
                    float(pos_patient[1]),
                    float(pos_patient[2])
                )
                k = int(round(vox[2]))
                if 0 <= k < slices:
                    frame_slice = pixel_data[frame_idx] > 0
                    reader_mask[k, :, :] = np.logical_or(reader_mask[k, :, :], frame_slice)

            vox_count = int(np.sum(reader_mask))
            if vox_count > 0:
                accumulator += reader_mask.astype(np.uint8)
                num_readers += 1
                reader_summaries.append({
                    "reader": reader_name,
                    "voxel_count": vox_count,
                    "volume_mm3": float(vox_count * np.prod(self.transformer.spacing))
                })

        if num_readers == 0:
            raise ValueError("No valid reader masks could be extracted from provided SEG directories.")

        # Compute consensus mask (agreement threshold)
        required_votes = int(np.ceil(consensus_threshold * num_readers))
        consensus_mask = (accumulator >= required_votes)
        consensus_voxels = int(np.sum(consensus_mask))

        if consensus_voxels == 0:
            # Fallback to at least 1 reader if agreement is disjoint
            consensus_mask = (accumulator >= 1)
            consensus_voxels = int(np.sum(consensus_mask))

        # Calculate centroid in voxel space (z, y, x)
        z_indices, y_indices, x_indices = np.where(consensus_mask)
        mean_z = float(np.mean(z_indices))
        mean_y = float(np.mean(y_indices))
        mean_x = float(np.mean(x_indices))

        # World coordinates (LPS mm)
        world_centroid = self.transformer.voxel_to_world(mean_x, mean_y, mean_z)
        threejs_centroid = self.transformer.world_to_threejs(
            world_centroid[0], world_centroid[1], world_centroid[2]
        )

        # Calculate equivalent spherical diameter
        voxel_vol_mm3 = float(np.prod(self.transformer.spacing))
        total_vol_mm3 = consensus_voxels * voxel_vol_mm3
        equiv_diameter_mm = float(2.0 * ((3.0 * total_vol_mm3) / (4.0 * np.pi)) ** (1.0 / 3.0))

        # Extract 2D slice contours for all 3 orthogonal planes (Cornerstone/Canvas)
        slice_contours_axial = self._extract_slice_contours(consensus_mask)
        slice_contours_coronal = self._extract_coronal_contours(consensus_mask)
        slice_contours_sagittal = self._extract_sagittal_contours(consensus_mask)

        return {
            "finding_id": "FINDING-LIDC-001",
            "type": "Pulmonary Nodule",
            "provenance": {
                "source": "LIDC-IDRI Radiologist Consensus",
                "readers_count": num_readers,
                "consensus_threshold": consensus_threshold,
                "required_agreed_readers": required_votes,
                "individual_readers": reader_summaries
            },
            "metrics": {
                "voxel_count": int(consensus_voxels),
                "volume_mm3": float(round(total_vol_mm3, 2)),
                "equivalent_diameter_mm": float(round(equiv_diameter_mm, 2)),
                "slice_range": [int(np.min(z_indices)), int(np.max(z_indices))]
            },
            "location": {
                "voxel_centroid": [float(round(mean_x, 2)), float(round(mean_y, 2)), float(round(mean_z, 2))],
                "world_centroid_lps": [float(round(c, 2)) for c in world_centroid],
                "threejs_centroid": [float(round(c, 2)) for c in threejs_centroid],
                "target_slice_axial": int(round(mean_z)),
                "target_slice_coronal": int(round(mean_y)),
                "target_slice_sagittal": int(round(mean_x))
            },
            "contours_2d": slice_contours_axial,
            "contours_coronal": slice_contours_coronal,
            "contours_sagittal": slice_contours_sagittal,
            "consensus_mask": consensus_mask  # numpy boolean array (Z, Y, X)
        }

    def _extract_slice_contours(self, mask_3d: np.ndarray) -> Dict[str, List[List[float]]]:
        """
        Extracts 2D boundary contours for each active axial slice (Z).
        """
        from skimage import measure
        contours_by_slice = {}
        z_indices = np.unique(np.where(mask_3d)[0])
        
        for k in z_indices:
            slice_2d = mask_3d[k, :, :].astype(float)
            contours = measure.find_contours(slice_2d, 0.5)
            slice_paths = []
            for c in contours:
                pts = [[float(pt[1]), float(pt[0])] for pt in c]
                slice_paths.append(pts)
            contours_by_slice[str(int(k))] = slice_paths

        return contours_by_slice

    def _extract_coronal_contours(self, mask_3d: np.ndarray) -> Dict[str, List[List[float]]]:
        """
        Extracts 2D boundary contours for each active coronal cut (Y).
        Coordinates match flipped coronal image: [x, (num_slices - 1) - z].
        """
        from skimage import measure
        contours_by_cut = {}
        y_indices = np.unique(np.where(mask_3d)[1])
        num_slices = mask_3d.shape[0]

        for y in y_indices:
            slice_2d = mask_3d[:, y, :].astype(float)
            contours = measure.find_contours(slice_2d, 0.5)
            cut_paths = []
            for c in contours:
                pts = [[float(pt[1]), float((num_slices - 1) - pt[0])] for pt in c]
                cut_paths.append(pts)
            contours_by_cut[str(int(y))] = cut_paths

        return contours_by_cut

    def _extract_sagittal_contours(self, mask_3d: np.ndarray) -> Dict[str, List[List[float]]]:
        """
        Extracts 2D boundary contours for each active sagittal cut (X).
        Coordinates match flipped sagittal image: [y, (num_slices - 1) - z].
        """
        from skimage import measure
        contours_by_cut = {}
        x_indices = np.unique(np.where(mask_3d)[2])
        num_slices = mask_3d.shape[0]

        for x in x_indices:
            slice_2d = mask_3d[:, :, x].astype(float)
            contours = measure.find_contours(slice_2d, 0.5)
            cut_paths = []
            for c in contours:
                pts = [[float(pt[1]), float((num_slices - 1) - pt[0])] for pt in c]
                cut_paths.append(pts)
            contours_by_cut[str(int(x))] = cut_paths

        return contours_by_cut
