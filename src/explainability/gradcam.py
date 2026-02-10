"""
Grad-CAM implementation for deepfake detection explainability.

Provides gradient-weighted class activation mapping for both single frames
and temporal video sequences.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn


class GradCAMExtractor:
    """Computes Grad-CAM heatmaps for single frames."""
    
    def __init__(self, model: nn.Module, target_layer: str):
        """Initialize Grad-CAM extractor.
        
        Args:
            model: PyTorch model to explain
            target_layer: Name of target convolutional layer
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer and register hooks
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                break
    
    def generate_heatmap(
        self, 
        input_tensor: torch.Tensor, 
        target_class: int
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap for single frame.
        
        Args:
            input_tensor: Input tensor (C, H, W) or (1, C, H, W)
            target_class: Target class index for gradient computation
            
        Returns:
            heatmap: (H, W) array with values in [0, 1]
        """
        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)  # (1, C, H, W)
        
        # Add temporal dimension for video model (B, T, C, H, W)
        if input_tensor.dim() == 4:
            input_tensor = input_tensor.unsqueeze(1)  # (B, 1, C, H, W)
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        target = output[:, target_class]
        target.backward()
        
        # Compute Grad-CAM
        gradients = self.gradients  # (1, C, H', W')
        activations = self.activations  # (1, C, H', W')
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1).squeeze(0)  # (H', W')
        
        # Apply ReLU (only positive contributions)
        cam = torch.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        return cam


class TemporalGradCAM:
    """Extends Grad-CAM for video sequences with temporal dimension."""
    
    def __init__(self, model: nn.Module, target_layer: str):
        """Initialize temporal Grad-CAM.
        
        Args:
            model: PyTorch model to explain
            target_layer: Name of target convolutional layer
        """
        self.model = model
        self.target_layer = target_layer
        self.extractor = GradCAMExtractor(model, target_layer)
    
    def generate_video_heatmaps(
        self, 
        video_tensor: torch.Tensor, 
        target_class: int
    ) -> np.ndarray:
        """Generate heatmaps for all frames in video.
        
        Args:
            video_tensor: (T, C, H, W) tensor where T is number of frames
            target_class: Target class index for gradient computation
            
        Returns:
            heatmaps: (T, H, W) array with temporal heatmaps
        """
        T = video_tensor.shape[0]
        heatmaps = []
        
        for t in range(T):
            frame = video_tensor[t]  # (C, H, W)
            heatmap = self.extractor.generate_heatmap(frame, target_class)
            heatmaps.append(heatmap)
        
        return np.array(heatmaps)  # (T, H, W)
