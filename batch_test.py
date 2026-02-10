"""
Batch testing script to evaluate model accuracy on multiple videos.

Tests the model on several FAKE and REAL videos to measure accuracy.
"""

import sys
import os
from pathlib import Path
import zipfile

sys.path.insert(0, 'src')

from complete_system import DeepfakeDetectionSystem


def extract_test_videos(num_fake=5, num_real=5):
    """Extract test videos from ZIP files."""
    
    print("="*80)
    print("EXTRACTING TEST VIDEOS")
    print("="*80)
    
    os.makedirs("test_videos", exist_ok=True)
    
    # Extract FAKE videos
    print(f"\nExtracting {num_fake} FAKE videos...")
    fake_videos = []
    with zipfile.ZipFile("Celeb_fake_face_only.zip", 'r') as zip_ref:
        all_files = [f for f in zip_ref.namelist() if f.endswith('.mp4')]
        for i, file in enumerate(all_files[:num_fake]):
            filename = os.path.basename(file)
            zip_ref.extract(file, "test_videos/")
            video_path = f"test_videos/{file}"
            fake_videos.append(video_path)
            print(f"  {i+1}. {filename}")
    
    # Extract REAL videos
    print(f"\nExtracting {num_real} REAL videos...")
    real_videos = []
    with zipfile.ZipFile("Celeb_real_face_only.zip", 'r') as zip_ref:
        all_files = [f for f in zip_ref.namelist() if f.endswith('.mp4')]
        for i, file in enumerate(all_files[:num_real]):
            filename = os.path.basename(file)
            zip_ref.extract(file, "test_videos/")
            video_path = f"test_videos/{file}"
            real_videos.append(video_path)
            print(f"  {i+1}. {filename}")
    
    print(f"\n✓ Extracted {len(fake_videos)} FAKE and {len(real_videos)} REAL videos")
    
    return fake_videos, real_videos


def test_videos(system, videos, ground_truth_label):
    """Test multiple videos and return results."""
    
    results = []
    
    for i, video_path in enumerate(videos):
        print(f"\n[{i+1}/{len(videos)}] Testing: {os.path.basename(video_path)}")
        
        try:
            result = system.analyze_video(video_path, output_dir=None)
            
            # Check if prediction is correct
            predicted_label = result['prediction']
            is_correct = (predicted_label == ground_truth_label)
            
            results.append({
                'video': os.path.basename(video_path),
                'ground_truth': ground_truth_label,
                'prediction': predicted_label,
                'confidence': result['confidence'],
                'correct': is_correct,
                'probabilities': result['probabilities']
            })
            
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            print(f"    Ground Truth: {ground_truth_label}")
            print(f"    Prediction: {predicted_label} ({result['confidence']:.1%})")
            print(f"    {status}")
            
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results.append({
                'video': os.path.basename(video_path),
                'ground_truth': ground_truth_label,
                'prediction': 'ERROR',
                'confidence': 0.0,
                'correct': False,
                'error': str(e)
            })
    
    return results


def print_summary(fake_results, real_results):
    """Print test summary and accuracy."""
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    # FAKE videos
    fake_correct = sum(1 for r in fake_results if r['correct'])
    fake_total = len(fake_results)
    fake_accuracy = (fake_correct / fake_total * 100) if fake_total > 0 else 0
    
    print(f"\n📊 FAKE Videos:")
    print(f"   Tested: {fake_total}")
    print(f"   Correct: {fake_correct}")
    print(f"   Accuracy: {fake_accuracy:.1f}%")
    
    # REAL videos
    real_correct = sum(1 for r in real_results if r['correct'])
    real_total = len(real_results)
    real_accuracy = (real_correct / real_total * 100) if real_total > 0 else 0
    
    print(f"\n📊 REAL Videos:")
    print(f"   Tested: {real_total}")
    print(f"   Correct: {real_correct}")
    print(f"   Accuracy: {real_accuracy:.1f}%")
    
    # Overall
    total_correct = fake_correct + real_correct
    total_tested = fake_total + real_total
    overall_accuracy = (total_correct / total_tested * 100) if total_tested > 0 else 0
    
    print(f"\n📊 Overall:")
    print(f"   Total Tested: {total_tested}")
    print(f"   Total Correct: {total_correct}")
    print(f"   Overall Accuracy: {overall_accuracy:.1f}%")
    
    # Detailed results
    print(f"\n" + "="*80)
    print("DETAILED RESULTS")
    print("="*80)
    
    print("\n🔴 FAKE Videos:")
    for r in fake_results:
        status = "✓" if r['correct'] else "✗"
        print(f"  {status} {r['video']}: {r['prediction']} ({r['confidence']:.1%})")
    
    print("\n🟢 REAL Videos:")
    for r in real_results:
        status = "✓" if r['correct'] else "✗"
        print(f"  {status} {r['video']}: {r['prediction']} ({r['confidence']:.1%})")
    
    # Analysis
    print(f"\n" + "="*80)
    print("ANALYSIS")
    print("="*80)
    
    if overall_accuracy < 60:
        print("\n⚠️  WARNING: Accuracy is below 60%!")
        print("   Possible issues:")
        print("   - Using only 10 frames (training used 60)")
        print("   - Different frame sampling strategy")
        print("   - Model needs more temporal context")
    elif overall_accuracy < 80:
        print("\n⚠️  Accuracy is moderate (60-80%)")
        print("   Consider:")
        print("   - Increasing number of frames extracted")
        print("   - Adjusting frame sampling rate")
    else:
        print("\n✓ Good accuracy (>80%)!")
        print("   The model is performing well on test videos.")
    
    return overall_accuracy


def main():
    """Main function."""
    
    print("="*80)
    print("BATCH TESTING: Deepfake Detection Accuracy")
    print("="*80)
    
    # Check model
    model_path = "models/best_deepfake_model_reproducible.pth"
    if not os.path.exists(model_path):
        print(f"\n✗ Error: Model file not found: {model_path}")
        return
    
    # Ask user for frame count preference
    print("\nFrame extraction options:")
    print("  1. Fast mode (10 frames) - ~2-3 seconds per video")
    print("  2. Accurate mode (60 frames) - ~10-15 seconds per video, matches training")
    
    choice = input("\nSelect mode (1 or 2, default=2): ").strip()
    max_frames = 10 if choice == "1" else 60
    
    print(f"\n✓ Using {max_frames} frames per video")
    
    # Extract test videos
    num_videos = 5
    fake_videos, real_videos = extract_test_videos(num_fake=num_videos, num_real=num_videos)
    
    # Initialize system
    print("\n" + "="*80)
    print("INITIALIZING SYSTEM")
    print("="*80)
    system = DeepfakeDetectionSystem(model_path, max_frames=max_frames)
    
    # Test FAKE videos
    print("\n" + "="*80)
    print("TESTING FAKE VIDEOS")
    print("="*80)
    fake_results = test_videos(system, fake_videos, ground_truth_label="FAKE")
    
    # Test REAL videos
    print("\n" + "="*80)
    print("TESTING REAL VIDEOS")
    print("="*80)
    real_results = test_videos(system, real_videos, ground_truth_label="REAL")
    
    # Print summary
    accuracy = print_summary(fake_results, real_results)
    
    print("\n🎉 Batch testing complete!")
    
    return accuracy


if __name__ == "__main__":
    main()
