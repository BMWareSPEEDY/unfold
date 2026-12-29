"""
ScanSpace / Unfold — Anatomical Segmentation Module
Wraps TotalSegmentator with Apple Silicon MPS support and extracts
the 5 core target anatomical structures:
1. Left Lung
2. Right Lung
3. Trachea & Bronchi
4. Skeletal Structure (Spine & Ribs)
5. Cardiovascular / Heart & Aorta
"""

import os
from typing import Dict, Any, List
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from .coordinates import CoordinateTransformer


class AnatomicalSegmenter:
    def __init__(self, transformer: CoordinateTransformer):
        self.transformer = transformer

    def run_totalsegmentator(
        self,
        volume_hu: np.ndarray,
        output_dir: str,
        fast_mode: bool = True
    ) -> Dict[str, str]:
        """
        Runs TotalSegmentator on the volume, saving label NIfTI masks.
        Returns a mapping of structure_name -> nifti_file_path.
        """
        os.makedirs(output_dir, exist_ok=True)
        input_nii_path = os.path.join(output_dir, "input_volume.nii.gz")

        # Convert numpy volume (slices, rows, cols) to SimpleITK image
        # SimpleITK Expects array shape (Z, Y, X)
        sitk_img = sitk.GetImageFromArray(volume_hu.astype(np.int16))
        sitk_img.SetOrigin(tuple(self.transformer.origin))
        sitk_img.SetSpacing(tuple(self.transformer.spacing))
        sitk_img.SetDirection(tuple(self.transformer.direction_matrix.flatten()))
        sitk.WriteImage(sitk_img, input_nii_path)

        seg_output_dir = os.path.join(output_dir, "segmentations")
        os.makedirs(seg_output_dir, exist_ok=True)

        # Build TotalSegmentator command
        # Using fast=True for quick reliable inference, or full resolution
        cmd_args = [
            "-i", input_nii_path,
            "-o", seg_output_dir,
            "--roi_subset",
            "lung_upper_lobe_left", "lung_lower_lobe_left",
            "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
            "trachea",
            "vertebrae_thoracic", "rib_left_1", "rib_right_1", "rib_left_2", "rib_right_2",
            "heart", "aorta"
        ]
        if fast_mode:
            cmd_args.append("--fast")

        from totalsegmentator.python_api import totalsegmentator
        print("[INFO] Invoking TotalSegmentator API...")
        totalsegmentator(
            input=input_nii_path,
            output=seg_output_dir,
            fast=fast_mode,
            roi_subset=[
                "lung_upper_lobe_left", "lung_lower_lobe_left",
                "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
                "trachea", "heart", "aorta"
            ]
        )

        # Map generated masks
        mask_files = {}
        for f in os.listdir(seg_output_dir):
            if f.endswith('.nii.gz') or f.endswith('.nii'):
                name = f.replace('.nii.gz', '').replace('.nii', '')
                mask_files[name] = os.path.join(seg_output_dir, f)

        return mask_files

    def aggregate_mvp_structures(
        self,
        volume_hu: np.ndarray,
        seg_mask_files: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        """
        Aggregates segmented lobes and regions into the 5 primary MVP structures:
        1. lung_left
        2. lung_right
        3. airways (trachea)
        4. bones (computed via high-density bone window thresholding + connected component cleanup)
        5. cardiovascular (heart + aorta)
        """
        slices, rows, cols = volume_hu.shape
        aggregated = {}

        # 1. Left Lung
        left_masks = [f for k, f in seg_mask_files.items() if "lobe_left" in k]
        mask_left = np.zeros((slices, rows, cols), dtype=bool)
        for f in left_masks:
            data = nib.load(f).get_fdata() > 0
            # NIfTI affine data may need orientation check; SimpleITK loads directly matching voxel grid
            img_data = sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
            mask_left = np.logical_or(mask_left, img_data)
        aggregated["lung_left"] = mask_left

        # 2. Right Lung
        right_masks = [f for k, f in seg_mask_files.items() if "lobe_right" in k]
        mask_right = np.zeros((slices, rows, cols), dtype=bool)
        for f in right_masks:
            img_data = sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
            mask_right = np.logical_or(mask_right, img_data)
        aggregated["lung_right"] = mask_right

        # 3. Airways (Trachea & Bronchial Tree)
        from scipy import ndimage
        if "trachea" in seg_mask_files:
            tr_base = sitk.GetArrayFromImage(sitk.ReadImage(seg_mask_files["trachea"])) > 0
            full_trachea = np.copy(tr_base)
            z_indices = np.where(tr_base)[0]
            if len(z_indices) > 0:
                top_z = int(z_indices.max())
                bot_z = int(z_indices.min())
                
                # Trace trachea upwards through the upper neck to the top of scan
                for z in range(top_z + 1, slices):
                    air_slice = (volume_hu[z, :, :] < -600) & (volume_hu[z, :, :] > -1050)
                    prev_mask = full_trachea[z - 1, :, :]
                    dilated_prev = ndimage.binary_dilation(prev_mask, iterations=3)
                    connected_air = air_slice & dilated_prev
                    labeled, num_features = ndimage.label(air_slice)
                    if num_features > 0:
                        touching_labels = np.unique(labeled[connected_air])
                        touching_labels = touching_labels[touching_labels > 0]
                        if len(touching_labels) > 0:
                            trachea_z = np.isin(labeled, touching_labels)
                            trachea_z = ndimage.binary_fill_holes(trachea_z)
                            full_trachea[z, :, :] = trachea_z

                # Trace primary bronchi downwards from carina
                for z in range(bot_z - 1, max(0, bot_z - 12), -1):
                    air_slice = (volume_hu[z, :, :] < -600) & (volume_hu[z, :, :] > -1050)
                    prev_mask = full_trachea[z + 1, :, :]
                    dilated_prev = ndimage.binary_dilation(prev_mask, iterations=2)
                    connected_air = air_slice & dilated_prev
                    labeled, num_features = ndimage.label(air_slice)
                    if num_features > 0:
                        touching_labels = np.unique(labeled[connected_air])
                        touching_labels = touching_labels[touching_labels > 0]
                        bronchi_labels = [l for l in touching_labels if np.sum(labeled == l) < 2000]
                        if len(bronchi_labels) > 0:
                            bronchi_z = np.isin(labeled, bronchi_labels)
                            full_trachea[z, :, :] = bronchi_z
                        else:
                            break

            aggregated["airways"] = full_trachea
        else:
            aggregated["airways"] = np.zeros((slices, rows, cols), dtype=bool)

        # 4. Cardiovascular (Heart and Aorta kept clean and distinct)
        cardio = np.zeros((slices, rows, cols), dtype=bool)
        for k in ["heart", "aorta"]:
            if k in seg_mask_files:
                cardio = np.logical_or(cardio, sitk.GetArrayFromImage(sitk.ReadImage(seg_mask_files[k])) > 0)
        # Apply binary morphological closing to seal internal vascular cavities and prevent hollow shell appearance
        from scipy import ndimage
        cardio = ndimage.binary_closing(cardio, structure=np.ones((3, 3, 3)))
        aggregated["cardiovascular"] = cardio

        # 5. Bones (High-density skeletal thresholding + Table/Couch Bed Removal via connected components)
        # CRITICAL: Exclude heart, aorta, and airway soft-tissue cavities that exceed 200 HU to avoid duplicating them in the bone mesh
        soft_tissue_exclude = np.copy(cardio)
        if "airways" in aggregated:
            soft_tissue_exclude = np.logical_or(soft_tissue_exclude, aggregated["airways"])
        soft_tissue_exclude = ndimage.binary_dilation(soft_tissue_exclude, iterations=2)

        raw_bone = (volume_hu > 200) & (~soft_tissue_exclude)
        labeled, num_features = ndimage.label(raw_bone)
        if num_features > 0:
            sizes = ndimage.sum(raw_bone, labeled, range(num_features + 1))
            valid_labels = []
            for l in range(1, num_features + 1):
                if sizes[l] > 500:
                    comp_y = np.where(labeled == l)[1]
                    # Scanner couch table starts at Y >= 430 in extreme posterior; skip it cleanly
                    if comp_y.min() >= 430:
                        continue
                    valid_labels.append(l)
            
            bone_mask = np.isin(labeled, valid_labels)
        else:
            bone_mask = raw_bone
        aggregated["bones"] = bone_mask

        return aggregated
