"""
ScanSpace / Unfold — Unit Tests for Coordinate Transformations
Verifies affine matrix calculation, coordinate inversions, and Three.js centering.
"""

import pytest
import numpy as np
from src.core.coordinates import CoordinateTransformer


def test_coordinate_transformer_basic():
    origin = (-166.0, -171.7, -340.0)
    spacing = (0.703125, 0.703125, 2.5)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # Standard axial orientation
    dimensions = (512, 512, 133)

    transformer = CoordinateTransformer(origin, spacing, direction, dimensions)

    # 1. Test voxel (0, 0, 0) maps to exact origin
    world_origin = transformer.voxel_to_world(0, 0, 0)
    assert np.allclose(world_origin, origin, atol=1e-5)

    # 2. Test round-trip inversion (World -> Voxel -> World)
    test_vox = np.array([128.5, 256.0, 64.2])
    w = transformer.voxel_to_world(*test_vox)
    v_back = transformer.world_to_voxel(*w)
    assert np.allclose(test_vox, v_back, atol=1e-5)

    # 3. Test volume center maps to Three.js (0, 0, 0)
    center_vox = (np.array(dimensions) - 1) / 2.0
    center_world = transformer.voxel_to_world(*center_vox)
    threejs_center = transformer.world_to_threejs(*center_world)
    assert np.allclose(threejs_center, [0.0, 0.0, 0.0], atol=1e-5)

    # 4. Test Three.js round-trip inversion
    three_test = np.array([45.0, -30.0, 20.0])
    w_from_three = transformer.threejs_to_world(*three_test)
    three_back = transformer.world_to_threejs(*w_from_three)
    assert np.allclose(three_test, three_back, atol=1e-5)
