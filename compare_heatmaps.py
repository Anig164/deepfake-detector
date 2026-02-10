"""
Compare Grad-CAM heatmaps between FAKE and REAL videos.

This script creates side-by-side comparisons to show the differences.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def load_and_compare(fake_dir, real_dir, output_file="comparison.png"):
    """Create side-by-side comparison of FAKE vs REAL heatmaps."""
    
    print("Creating comparison visualization...")
    
    # Load first frame from each
    fake_original = cv2.imread(f"{fake_dir}/frame_000_original.jpg")
    fake_heatmap = cv2.imread(f"{fake_dir}/frame_000_heatmap.jpg")
    real_original = cv2.imread(f"{real_dir}/frame_000_original.jpg")
    real_heatmap = cv2.imread(f"{real_dir}/frame_000_heatmap.jpg")
    
    # Convert BGR to RGB
    fake_original = cv2.cvtColor(fake_original, cv2.COLOR_BGR2RGB)
    fake_heatmap = cv2.cvtColor(fake_heatmap, cv2.COLOR_BGR2RGB)
    real_original = cv2.cvtColor(real_original, cv2.COLOR_BGR2RGB)
    real_heatmap = cv2.cvtColor(real_heatmap, cv2.COLOR_BGR2RGB)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Grad-CAM Comparison: FAKE vs REAL Video', fontsize=16, fontweight='bold')
    
    # FAKE video
    axes[0, 0].imshow(fake_original)
    axes[0, 0].set_title('FAKE Video - Original Frame', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(fake_heatmap)
    axes[0, 1].set_title('FAKE Video - Grad-CAM Heatmap\n(Red = Model Focus)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # REAL video
    axes[1, 0].imshow(real_original)
    axes[1, 0].set_title('REAL Video - Original Frame', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(real_heatmap)
    axes[1, 1].set_title('REAL Video - Grad-CAM Heatmap\n(Red = Model Focus)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Comparison saved to: {output_file}")
    
    # Also create a difference map
    create_difference_analysis(fake_dir, real_dir)


def create_difference_analysis(fake_dir, real_dir):
    """Analyze and visualize the differences in attention patterns."""
    
    print("\nAnalyzing attention patterns...")
    
    # Load all heatmaps
    fake_heatmaps = []
    real_heatmaps = []
    
    for i in range(10):
        fake_img = cv2.imread(f"{fake_dir}/frame_{i:03d}_heatmap.jpg")
        real_img = cv2.imread(f"{real_dir}/frame_{i:03d}_heatmap.jpg")
        
        if fake_img is not None and real_img is not None:
            # Extract red channel (heatmap intensity)
            fake_red = fake_img[:, :, 2].astype(float) / 255.0
            real_red = real_img[:, :, 2].astype(float) / 255.0
            
            fake_heatmaps.append(fake_red)
            real_heatmaps.append(real_red)
    
    # Average heatmaps
    fake_avg = np.mean(fake_heatmaps, axis=0)
    real_avg = np.mean(real_heatmaps, axis=0)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Average Attention Patterns Across All Frames', fontsize=14, fontweight='bold')
    
    im1 = axes[0].imshow(fake_avg, cmap='hot', vmin=0, vmax=1)
    axes[0].set_title('FAKE Video\nAverage Attention', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046)
    
    im2 = axes[1].imshow(real_avg, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title('REAL Video\nAverage Attention', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], fraction=0.046)
    
    # Difference map
    difference = np.abs(fake_avg - real_avg)
    im3 = axes[2].imshow(difference, cmap='coolwarm', vmin=0, vmax=0.5)
    axes[2].set_title('Attention Difference\n(Where model looks differently)', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2], fraction=0.046)
    
    plt.tight_layout()
    plt.savefig('attention_analysis.png', dpi=150, bbox_inches='tight')
    print(f"✓ Attention analysis saved to: attention_analysis.png")
    
    # Print statistics
    print("\n" + "="*60)
    print("ATTENTION STATISTICS")
    print("="*60)
    print(f"FAKE video - Average attention intensity: {fake_avg.mean():.4f}")
    print(f"REAL video - Average attention intensity: {real_avg.mean():.4f}")
    print(f"Difference: {abs(fake_avg.mean() - real_avg.mean()):.4f}")
    print(f"\nFAKE video - Max attention: {fake_avg.max():.4f}")
    print(f"REAL video - Max attention: {real_avg.max():.4f}")
    print(f"\nAttention pattern difference (L1): {difference.mean():.4f}")
    print("="*60)


def main():
    """Main function."""
    
    print("="*60)
    print("GRAD-CAM COMPARISON TOOL")
    print("="*60)
    
    # Check if output directories exist
    fake_dir = "output_id33_id34_0001"
    real_dir = "output_id50_0005"
    
    if not Path(fake_dir).exists():
        print(f"\n✗ Error: {fake_dir} not found")
        print("Please run the demo on a FAKE video first:")
        print("  python3 demo_gradcam.py test_videos/id33_id34_0001.mp4")
        return
    
    if not Path(real_dir).exists():
        print(f"\n✗ Error: {real_dir} not found")
        print("Please run the demo on a REAL video first:")
        print("  python3 demo_gradcam.py test_videos/id50_0005.mp4")
        return
    
    # Create comparisons
    load_and_compare(fake_dir, real_dir)
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE")
    print("="*60)
    print("\n📊 Generated files:")
    print("  1. comparison.png - Side-by-side comparison")
    print("  2. attention_analysis.png - Statistical analysis")
    print("\n💡 What to look for:")
    print("  - Red/yellow regions show where model focused")
    print("  - Compare attention patterns between FAKE and REAL")
    print("  - Difference map shows where model looks differently")
    print("\n🎓 For your research paper:")
    print("  - Use these visualizations to show explainability")
    print("  - Discuss how attention differs for fake vs real")
    print("  - Emphasize interpretability of the model")


if __name__ == "__main__":
    main()
