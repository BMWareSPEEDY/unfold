"""
ScanSpace / Unfold — Mesh Extraction & Optimization Module
Extracts 3D isosurfaces using Marching Cubes, aligns vertices with
physical DICOM LPS coordinates, simplifies geometry via quadric decimation,
and exports compact binary GLB files.
"""

import os
from typing import Tuple, Dict, Any, Optional
import numpy as np
from skimage import measure
import trimesh
from .coordinates import CoordinateTransformer


class MeshExtractor:
    def __init__(self, transformer: CoordinateTransformer):
        self.transformer = transformer

    def extract_mesh_from_mask(
        self,
        mask: np.ndarray,
        organ_name: str,
        target_faces: int = 150000,
        isotropic_resample: bool = True,
        smoothing_iterations: int = 1
    ) -> trimesh.Trimesh:
        """
        Extracts a high-definition, organic, non-pixelated isosurface from a 3D binary mask (Z, Y, X).
        Applies bounding-box cropped isotropic Z-resampling to eliminate anisotropic slice staircasing
        (e.g., 2.5 mm slice vs 0.703 mm in-plane), followed by sub-voxel anti-aliased Marching Cubes.
        """
        if not np.any(mask):
            raise ValueError(f"Mask for {organ_name} is empty; cannot extract surface.")

        from scipy.ndimage import zoom, gaussian_filter

        # Find tight bounding box of mask to accelerate computation
        z_idx, y_idx, x_idx = np.where(mask)
        pad = 4
        z0, z1 = max(0, int(z_idx.min()) - pad), min(mask.shape[0], int(z_idx.max()) + pad + 1)
        y0, y1 = max(0, int(y_idx.min()) - pad), min(mask.shape[1], int(y_idx.max()) + pad + 1)
        x0, x1 = max(0, int(x_idx.min()) - pad), min(mask.shape[2], int(x_idx.max()) + pad + 1)
        sub_mask = mask[z0:z1, y0:y1, x0:x1].astype(np.float32)

        dz, dy, dx = self.transformer.spacing[2], self.transformer.spacing[1], self.transformer.spacing[0]
        scale_z = float(dz / dx) if isotropic_resample and dz > dx else 1.0

        if scale_z > 1.05:
            # Upsample Z dimension to match in-plane resolution (isotropic grid)
            sub_field = zoom(sub_mask, (scale_z, 1.0, 1.0), order=1)
            # Medical anti-aliasing filter to turn discrete voxels into smooth continuous scalar field
            sub_field = gaussian_filter(sub_field, sigma=(1.8, 1.4, 1.4))
        else:
            sub_field = gaussian_filter(sub_mask, sigma=(1.2, 1.2, 1.2))

        # Marching cubes at 0.5 isosurface
        verts, faces, normals, _ = measure.marching_cubes(
            sub_field,
            level=0.5,
            gradient_direction='descent'
        )

        # Convert local sub-volume vertices back to full volume continuous voxel coordinates:
        # verts[:, 0] is Z (scaled), verts[:, 1] is Y, verts[:, 2] is X
        orig_z = (verts[:, 0] / scale_z) + z0
        orig_y = verts[:, 1] + y0
        orig_x = verts[:, 2] + x0
        voxel_coords = np.column_stack([orig_x, orig_y, orig_z])

        # Transform voxel coordinates to World LPS (mm) using 4x4 affine matrix
        ones = np.ones((voxel_coords.shape[0], 1), dtype=np.float64)
        homo_vox = np.hstack([voxel_coords, ones])
        world_verts = (self.transformer.affine @ homo_vox.T).T[:, :3]

        # Convert World LPS to Three.js centered space
        cx = world_verts[:, 0] - self.transformer.world_center[0]
        cy = world_verts[:, 1] - self.transformer.world_center[1]
        cz = world_verts[:, 2] - self.transformer.world_center[2]
        
        threejs_verts = np.column_stack([cx, cz, -cy])
        threejs_faces = faces[:, [0, 2, 1]]

        mesh = trimesh.Trimesh(
            vertices=threejs_verts,
            faces=threejs_faces,
            process=True
        )

        # Taubin smoothing: eliminates voxel stairstepping and faceted edges without volume shrinkage
        try:
            trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=12)
        except Exception:
            if smoothing_iterations > 0:
                trimesh.smoothing.filter_laplacian(mesh, lamb=0.25, iterations=smoothing_iterations)

        # Ensure consistent outward-facing surface normals
        mesh.fix_normals()

        # High-resolution decimation
        if len(mesh.faces) > target_faces:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
            mesh.fix_normals()

        mesh.metadata["organ_name"] = organ_name
        mesh.metadata["vertex_count"] = len(mesh.vertices)
        mesh.metadata["face_count"] = len(mesh.faces)
        return mesh

    def export_glb(self, mesh: trimesh.Trimesh, output_path: str) -> str:
        """Exports trimesh object to binary GLB."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        glb_data = mesh.export(file_type='glb')
        with open(output_path, 'wb') as f:
            f.write(glb_data)
        return output_path

    def validate_mesh_fidelity(
        self,
        mesh: trimesh.Trimesh,
        mask: np.ndarray
    ) -> Dict[str, Any]:
        """
        Validates that the extracted mesh aligns with the original binary mask.
        Computes bounding box alignment in physical voxel dimensions (accounting
        for 0.5-voxel boundary expansion of Marching Cubes isosurfaces) and
        calculates centroid displacement.
        """
        z_idx, y_idx, x_idx = np.where(mask)
        mask_voxel_bounds = np.array([
            [x_idx.min(), y_idx.min(), z_idx.min()],
            [x_idx.max(), y_idx.max(), z_idx.max()]
        ], dtype=float)

        # Invert Three.js mesh bounds back to World and Voxel space
        min_three, max_three = mesh.bounds[0], mesh.bounds[1]
        
        # Test 8 corners of the bounding box to find voxel extent of mesh
        corners_three = []
        for xi in [min_three[0], max_three[0]]:
            for yi in [min_three[1], max_three[1]]:
                for zi in [min_three[2], max_three[2]]:
                    corners_three.append([xi, yi, zi])
        
        corners_world = [self.transformer.threejs_to_world(*c) for c in corners_three]
        corners_vox = np.array([self.transformer.world_to_voxel(*w) for w in corners_world])
        mesh_vox_bounds = np.array([
            np.min(corners_vox, axis=0),
            np.max(corners_vox, axis=0)
        ])

        # Bounding box delta: Marching cubes adds ~0.5 voxel on each side by definition
        expected_min = mask_voxel_bounds[0] - 0.5
        expected_max = mask_voxel_bounds[1] + 0.5
        bound_error_vox = np.max([
            np.abs(mesh_vox_bounds[0] - expected_min),
            np.abs(mesh_vox_bounds[1] - expected_max)
        ])
        bound_error_mm = float(bound_error_vox * np.mean(self.transformer.spacing))

        # Centroid drift calculation
        mean_vox = np.array([np.mean(x_idx), np.mean(y_idx), np.mean(z_idx)])
        world_center = self.transformer.voxel_to_world(mean_vox[0], mean_vox[1], mean_vox[2])
        expected_threejs_centroid = self.transformer.world_to_threejs(
            world_center[0], world_center[1], world_center[2]
        )
        centroid_drift_mm = float(np.linalg.norm(mesh.centroid - expected_threejs_centroid))

        return {
            "mesh_vertices": int(len(mesh.vertices)),
            "mesh_faces": int(len(mesh.faces)),
            "is_watertight": bool(mesh.is_watertight),
            "bounding_box_error_mm": round(bound_error_mm, 4),
            "centroid_drift_mm": round(centroid_drift_mm, 4),
            "passed_tolerance": bound_error_mm < 3.0
        }
