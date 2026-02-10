"""
Video preprocessing for deepfake detection.

Handles frame extraction and transformation for model input.
"""

from typing import Optional, Tuple
import numpy as np
import cv2
import torch
from torchvision import transforms


class VideoFrameExtractor:
    """Extracts frames from video files at consistent frame rate."""
    
    def __init__(self, target_fps: int = 10, max_frames: int = 100):
        """Initialize frame extractor.
        
        Args:
            target_fps: Target frames per second for extraction
            max_frames: Maximum number of frames to extract
        """
        self.target_fps = target_fps
        self.max_frames = max_frames
    
    def extract_frames(self, video_path: str) -> np.ndarray:
        """Extract frames from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            frames: (T, H, W, C) NumPy array of RGB frames
            
        Raises:
            ValueError: If video cannot be opened or is corrupted
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if total_frames == 0 or fps == 0:
            cap.release()
            raise ValueError(f"Invalid video properties: {video_path}")
        
        # Calculate frame indices to extract
        frame_interval = max(1, int(fps / self.target_fps))
        num_frames = min(self.max_frames, total_frames // frame_interval)
        
        frames = []
        frame_count = 0
        
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract frame at target interval
            if frame_count % frame_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            
            frame_count += 1
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")
        
        return np.array(frames)


class FrameTransformer:
    """Transforms frames for model input with ImageNet normalization."""
    
    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        """Initialize frame transformer.
        
        Args:
            image_size: Target image size (square)
            mean: ImageNet normalization mean
            std: ImageNet normalization std
        """
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    
    def transform_frames(self, frames: np.ndarray) -> torch.Tensor:
        """Transform frames for model input.
        
        Args:
            frames: (T, H, W, C) NumPy array of RGB frames
            
        Returns:
            tensor: (T, C, H, W) PyTorch tensor
        """
        tensors = []
        
        for frame in frames:
            tensor = self.transform(frame)
            tensors.append(tensor)
        
        return torch.stack(tensors)
