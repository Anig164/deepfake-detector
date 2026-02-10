"""
ONNX model export and validation.

Converts PyTorch models to ONNX format for efficient CPU inference.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import numpy as np


class ModelExporter:
    """Exports PyTorch models to ONNX format with validation."""
    
    def export_to_onnx(
        self,
        model: nn.Module,
        output_path: str,
        input_shape: Tuple[int, ...] = (1, 10, 3, 224, 224),
        opset_version: int = 11
    ):
        """Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export
            output_path: Path to save ONNX model
            input_shape: Input tensor shape (B, T, C, H, W)
            opset_version: ONNX opset version
        """
        # Set model to evaluation mode
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(*input_shape)
        
        # Export to ONNX with fixed shapes (simpler, more compatible)
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            # Remove dynamic_axes for compatibility
            # dynamic_axes={
            #     'input': {0: 'batch_size', 1: 'sequence_length'},
            #     'output': {0: 'batch_size'}
            # }
        )
        
        print(f"✓ Model exported to ONNX: {output_path}")
        print(f"  Note: Model exported with fixed input shape {input_shape}")
    
    def validate_onnx(
        self,
        pytorch_model: nn.Module,
        onnx_path: str,
        test_input: Optional[torch.Tensor] = None
    ) -> float:
        """Validate ONNX model against PyTorch model.
        
        Args:
            pytorch_model: Original PyTorch model
            onnx_path: Path to ONNX model
            test_input: Test input tensor (optional)
            
        Returns:
            max_diff: Maximum absolute difference between predictions
        """
        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            print("⚠️  ONNX/ONNXRuntime not installed. Skipping validation.")
            print("   Install with: pip install onnx onnxruntime")
            return -1.0
        
        # Load ONNX model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        
        # Create ONNX Runtime session
        ort_session = ort.InferenceSession(onnx_path)
        
        # Create test input if not provided
        if test_input is None:
            test_input = torch.randn(1, 10, 3, 224, 224)
        
        # PyTorch prediction
        pytorch_model.eval()
        with torch.no_grad():
            pytorch_output = pytorch_model(test_input).numpy()
        
        # ONNX prediction
        ort_inputs = {ort_session.get_inputs()[0].name: test_input.numpy()}
        onnx_output = ort_session.run(None, ort_inputs)[0]
        
        # Compare outputs
        max_diff = np.abs(pytorch_output - onnx_output).max()
        
        print(f"✓ ONNX validation complete")
        print(f"  Max difference: {max_diff:.2e}")
        
        if max_diff < 1e-5:
            print(f"  ✓ ONNX model matches PyTorch (diff < 1e-5)")
        else:
            print(f"  ⚠️  Large difference detected (diff = {max_diff:.2e})")
        
        return float(max_diff)
