"""
Heatmap visualization for Grad-CAM outputs.

Provides overlay and temporal visualization capabilities.
"""

from typing import List
import numpy as np
import cv2


class HeatmapOverlay:
    """Combines heatmaps with original frames for visualization."""
    
    def __init__(self, colormap: str = "jet", alpha: float = 0.4):
        """Initialize heatmap overlay.
        
        Args:
            colormap: OpenCV colormap name (default "jet")
            alpha: Transparency for heatmap overlay (default 0.4)
        """
        self.colormap = getattr(cv2, f"COLORMAP_{colormap.upper()}", cv2.COLORMAP_JET)
        self.alpha = alpha
    
    def overlay_heatmap(
        self, 
        frame: np.ndarray, 
        heatmap: np.ndarray
    ) -> np.ndarray:
        """Overlay heatmap on frame with transparency.
        
        Args:
            frame: (H, W, 3) RGB image
            heatmap: (H, W) activation map in [0, 1]
            
        Returns:
            overlaid: (H, W, 3) RGB image with heatmap overlay
        """
        # Ensure frame is uint8
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        
        # Resize heatmap to match frame dimensions
        H, W = frame.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (W, H))
        
        # Convert heatmap to uint8 [0, 255]
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, self.colormap)
        
        # Convert BGR to RGB (OpenCV uses BGR)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend frame and heatmap
        overlaid = cv2.addWeighted(
            frame, 1 - self.alpha,
            heatmap_colored, self.alpha,
            0
        )
        
        return overlaid


class TemporalVisualizer:
    """Creates frame-by-frame visualization with activation highlighting."""
    
    def __init__(self, colormap: str = "jet", alpha: float = 0.4):
        """Initialize temporal visualizer.
        
        Args:
            colormap: OpenCV colormap name (default "jet")
            alpha: Transparency for heatmap overlay (default 0.4)
        """
        self.overlay = HeatmapOverlay(colormap, alpha)
    
    def create_video_visualization(
        self, 
        frames: np.ndarray, 
        heatmaps: np.ndarray,
        threshold_percentile: float = 70.0
    ) -> List[np.ndarray]:
        """Create visualization for all frames.
        
        Args:
            frames: (T, H, W, 3) RGB frames
            heatmaps: (T, H, W) activation maps
            threshold_percentile: Percentile for highlighting (default 70)
            
        Returns:
            visualizations: List of (H, W, 3) overlaid frames
        """
        T = frames.shape[0]
        visualizations = []
        
        for t in range(T):
            frame = frames[t]
            heatmap = heatmaps[t]
            
            # Compute threshold for this frame
            threshold = np.percentile(heatmap, threshold_percentile)
            
            # Highlight regions above threshold
            heatmap_highlighted = np.where(
                heatmap >= threshold,
                heatmap,
                0
            )
            
            # Create overlay
            overlaid = self.overlay.overlay_heatmap(frame, heatmap_highlighted)
            visualizations.append(overlaid)
        
        return visualizations
