"""
Explainability module for deepfake detection.

Provides Grad-CAM visualization for model interpretability.
"""

from .gradcam import GradCAMExtractor, TemporalGradCAM
from .visualizer import HeatmapOverlay, TemporalVisualizer

__all__ = [
    'GradCAMExtractor',
    'TemporalGradCAM',
    'HeatmapOverlay',
    'TemporalVisualizer',
]
