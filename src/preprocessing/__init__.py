"""
Video preprocessing module for deepfake detection.

Provides frame extraction and transformation capabilities.
"""

from .video_processor import VideoFrameExtractor, FrameTransformer

__all__ = [
    'VideoFrameExtractor',
    'FrameTransformer',
]
