"""Perception modules for real-world and sim-to-real robustness experiments."""

from .orange_detector import (
    DetectorConfig,
    OrangeDetection2D,
    OrangeDetection3D,
    ZedStereoConfig,
    detect_oranges_2d,
    detect_oranges_stereo_3d,
    draw_stereo_debug,
    fit_circle_least_squares,
    split_stereo_frame,
)

__all__ = [
    "DetectorConfig",
    "OrangeDetection2D",
    "OrangeDetection3D",
    "ZedStereoConfig",
    "detect_oranges_2d",
    "detect_oranges_stereo_3d",
    "draw_stereo_debug",
    "fit_circle_least_squares",
    "split_stereo_frame",
]
