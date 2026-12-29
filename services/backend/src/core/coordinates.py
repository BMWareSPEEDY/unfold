"""
ScanSpace / Unfold — Core Coordinates Module
Handles transformations between:
1. Voxel Indices: (i, j, k) -> (column, row, slice)
2. Patient LPS World Space: (X, Y, Z) in millimeters
3. Normalized / Centered Three.js Space: (x_3d, y_3d, z_3d)
"""

from typing import Tuple, List, Dict, Any
import numpy as np


class CoordinateTransformer:
    def __init__(
        self,
        origin: Tuple[float, float, float],
        spacing: Tuple[float, float, float],
        direction: Tuple[float, ...],
        dimensions: Tuple[int, int, int]
    ):
        """
        :param origin: (x0, y0, z0) LPS origin in mm
        :param spacing: (sx, sy, sz) voxel spacing in mm
        :param direction: 9-element rotation direction cosines or 6-element ImageOrientationPatient
        :param dimensions: (dim_x, dim_y, dim_z) (cols, rows, slices)
        """
        self.origin = np.array(origin, dtype=np.float64)
        self.spacing = np.array(spacing, dtype=np.float64)
        self.dimensions = np.array(dimensions, dtype=np.int32)
        
        # Build 3x3 direction matrix
        if len(direction) == 6:
            row_cos = np.array(direction[0:3], dtype=np.float64)
            col_cos = np.array(direction[3:6], dtype=np.float64)
            normal_cos = np.cross(row_cos, col_cos)
            self.direction_matrix = np.column_stack([row_cos, col_cos, normal_cos])
        elif len(direction) == 9:
            self.direction_matrix = np.array(direction, dtype=np.float64).reshape((3, 3))
        else:
            raise ValueError(f"Direction must have 6 or 9 elements, got {len(direction)}")

        # Construct 4x4 Affine Matrix (Voxel -> World LPS mm)
        self.affine = np.eye(4, dtype=np.float64)
        self.affine[:3, :3] = self.direction_matrix @ np.diag(self.spacing)
        self.affine[:3, 3] = self.origin
        
        # Invert for World -> Voxel
        self.inv_affine = np.linalg.inv(self.affine)
        
        # Calculate Volume Center in World Space (for 3D viewer centering)
        center_voxel = (self.dimensions - 1) / 2.0
        self.world_center = self.voxel_to_world(center_voxel[0], center_voxel[1], center_voxel[2])

    def voxel_to_world(self, i: float, j: float, k: float) -> np.ndarray:
        """Converts voxel indices (column, row, slice) to World LPS (x, y, z) in mm."""
        vec = np.array([i, j, k, 1.0], dtype=np.float64)
        return (self.affine @ vec)[:3]

    def world_to_voxel(self, x: float, y: float, z: float) -> np.ndarray:
        """Converts World LPS (x, y, z) in mm to continuous voxel indices (i, j, k)."""
        vec = np.array([x, y, z, 1.0], dtype=np.float64)
        return (self.inv_affine @ vec)[:3]

    def world_to_threejs(self, x: float, y: float, z: float) -> np.ndarray:
        """
        Converts DICOM LPS World coordinates (x: Right->Left, y: Ant->Post, z: Inf->Sup)
        to Three.js centered coordinates (X right, Y up, Z forward).
        Centered around volume midpoint.
        """
        # Center world coords
        cx, cy, cz = x - self.world_center[0], y - self.world_center[1], z - self.world_center[2]
        # In DICOM LPS: X is Left, Y is Posterior, Z is Superior (Head).
        # In Three.js: X is Right (+X = Left or Right depending on viewpoint), Y is Up (+Z is Up in DICOM, so Y_three = cz).
        # We standardise: Three.js X = cx, Three.js Y = cz (Superior), Three.js Z = -cy (Anterior)
        return np.array([cx, cz, -cy], dtype=np.float64)

    def threejs_to_world(self, x3: float, y3: float, z3: float) -> np.ndarray:
        """Inverts Three.js centered coordinate back to DICOM LPS World coordinates."""
        cx = x3
        cz = y3
        cy = -z3
        return np.array([
            cx + self.world_center[0],
            cy + self.world_center[1],
            cz + self.world_center[2]
        ], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        """Returns JSON-serializable spatial metadata dictionary."""
        return {
            "origin": self.origin.tolist(),
            "spacing": self.spacing.tolist(),
            "dimensions": self.dimensions.tolist(),
            "direction": self.direction_matrix.flatten().tolist(),
            "affine": self.affine.tolist(),
            "world_center": self.world_center.tolist()
        }
