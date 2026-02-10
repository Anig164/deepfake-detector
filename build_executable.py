"""
Build Standalone Executable for Deepfake Detector

This script uses PyInstaller to create a standalone executable that:
- Bundles Python interpreter
- Includes all dependencies (PyTorch, OpenCV, etc.)
- Embeds the model file
- Runs completely offline
- No installation required

Usage:
    pip install pyinstaller
    python build_executable.py
"""

import PyInstaller.__main__
import os
import sys

def build_executable():
    """Build standalone executable using PyInstaller."""
    
    print("="*80)
    print("BUILDING STANDALONE EXECUTABLE")
    print("="*80)
    
    # Check if model exists
    model_path = "models/best_deepfake_model_reproducible.pth"
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model file not found: {model_path}")
        print("Please ensure the model file exists before building.")
        sys.exit(1)
    
    print(f"\n✓ Model file found: {model_path}")
    print(f"  Size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
    
    # PyInstaller arguments
    args = [
        'deepfake_detector_app.py',  # Main script
        '--name=DeepfakeDetector',   # Executable name
        '--onefile',                  # Single executable file
        
        # Add data files
        f'--add-data={model_path}{os.pathsep}models',
        f'--add-data=models/best_deepfake_model_reproducible_metadata.json{os.pathsep}models',
        
        # Add source code directories
        f'--add-data=src/explainability{os.pathsep}src/explainability',
        f'--add-data=src/preprocessing{os.pathsep}src/preprocessing',
        f'--add-data=src/export{os.pathsep}src/export',
        
        # Hidden imports (PyInstaller might miss these)
        '--hidden-import=torch',
        '--hidden-import=torchvision',
        '--hidden-import=cv2',
        '--hidden-import=PIL',
        '--hidden-import=numpy',
        '--hidden-import=onnxruntime',
        '--hidden-import=efficientnet_pytorch',
        
        # Exclude unnecessary modules to reduce size
        '--exclude-module=matplotlib',
        '--exclude-module=pandas',
        '--exclude-module=scipy',
        '--exclude-module=jupyter',
        '--exclude-module=notebook',
        
        # Clean build
        '--clean',
        
        # Show progress
        '--log-level=INFO',
    ]
    
    print("\n" + "="*80)
    print("PYINSTALLER CONFIGURATION")
    print("="*80)
    print("\nArguments:")
    for arg in args:
        print(f"  {arg}")
    
    print("\n" + "="*80)
    print("BUILDING... (This may take 5-10 minutes)")
    print("="*80)
    
    # Run PyInstaller
    try:
        PyInstaller.__main__.run(args)
        
        print("\n" + "="*80)
        print("BUILD COMPLETE!")
        print("="*80)
        
        # Check output
        if sys.platform == "darwin":  # macOS
            exe_path = "dist/DeepfakeDetector"
        elif sys.platform == "win32":  # Windows
            exe_path = "dist/DeepfakeDetector.exe"
        else:  # Linux
            exe_path = "dist/DeepfakeDetector"
        
        if os.path.exists(exe_path):
            size_mb = os.path.getsize(exe_path) / (1024*1024)
            print(f"\n✓ Executable created: {exe_path}")
            print(f"  Size: {size_mb:.1f} MB")
            print(f"\n📦 Distribution:")
            print(f"  - Send this single file to users")
            print(f"  - No Python installation required")
            print(f"  - No dependencies required")
            print(f"  - Runs completely offline")
            print(f"  - Double-click to run!")
            
            print(f"\n🚀 To test:")
            print(f"  ./{exe_path}")
        else:
            print(f"\n⚠️  Warning: Executable not found at expected location")
            print(f"  Check the dist/ folder for output")
        
    except Exception as e:
        print(f"\n✗ Error during build: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure PyInstaller is installed: pip install pyinstaller")
        print("  2. Make sure all dependencies are installed: pip install -r requirements.txt")
        print("  3. Check that model file exists: models/best_deepfake_model_reproducible.pth")
        sys.exit(1)


if __name__ == "__main__":
    build_executable()
