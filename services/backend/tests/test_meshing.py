"""
ScanSpace / Unfold — Unit Tests for Mesh Extraction and Verification Gate
"""

import pytest
import numpy as np
from src.core.coordinates import CoordinateTransformer
from src.core.meshing import MeshExtractor


def test_mesh_extraction_and_centroid_drift():
    # Construct a synthetic sphere mask in a defined volume
    dims = (100, 100, 50)
    origin = (0.0, 0.0, 0.0)
    spacing = (1.0, 1.0, 2.0)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    transformer = CoordinateTransformer(origin, spacing, direction, dims)

    mask = np.zeros((dims[2], dims[1], dims[0]), dtype=bool)
    # Sphere centered at voxel (50, 50, 25) with radius 12 voxels
    cz, cy, cx = 25, 50, 50
    radius = 12
    z, y, x = np.ogrid[:dims[2], :dims[1], :dims[0]]
    dist_sq = (x - cx)**2 + (y - cy)**2 + ((z - cz) * (spacing[2]/spacing[0]))**2
    mask[dist_sq <= radius**2] = True

    extractor = MeshExtractor(transformer)
    mesh = extractor.extract_mesh_from_mask(mask, organ_name="test_sphere", target_faces=1000)

    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0

    validation = extractor.validate_mesh_fidelity(mesh, mask)
    print("Mesh validation result:", validation)
    assert validation["passed_tolerance"]
    # Even on a discretized grid, centroid drift should be under 0.5mm
    assert validation["centroid_drift_mm"] < 0.5
