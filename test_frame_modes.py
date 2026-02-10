"""
Test script to compare 10-frame vs 60-frame modes.

Shows the speed/accuracy trade-off between fast and accurate modes.
"""

import sys
import time
sys.path.insert(0, 'src')

from complete_system import DeepfakeDetectionSystem


def test_video_with_modes(video_path, model_path):
    """Test a video with both 10-frame and 60-frame modes."""
    
    print("="*80)
    print("COMPARING FRAME EXTRACTION MODES")
    print("="*80)
    print(f"\nVideo: {video_path}\n")
    
    results = {}
    
    # Test with 10 frames (fast mode)
    print("="*80)
    print("MODE 1: FAST (10 frames)")
    print("="*80)
    
    start_time = time.time()
    system_fast = DeepfakeDetectionSystem(model_path, max_frames=10)
    result_fast = system_fast.analyze_video(video_path, output_dir=None)
    fast_time = time.time() - start_time
    
    results['fast'] = {
        'frames': 10,
        'prediction': result_fast['prediction'],
        'confidence': result_fast['confidence'],
        'time': fast_time
    }
    
    # Test with 60 frames (accurate mode)
    print("\n" + "="*80)
    print("MODE 2: ACCURATE (60 frames)")
    print("="*80)
    
    start_time = time.time()
    system_accurate = DeepfakeDetectionSystem(model_path, max_frames=60)
    result_accurate = system_accurate.analyze_video(video_path, output_dir=None)
    accurate_time = time.time() - start_time
    
    results['accurate'] = {
        'frames': 60,
        'prediction': result_accurate['prediction'],
        'confidence': result_accurate['confidence'],
        'time': accurate_time
    }
    
    # Print comparison
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    
    print(f"\n📊 Fast Mode (10 frames):")
    print(f"   Prediction: {results['fast']['prediction']}")
    print(f"   Confidence: {results['fast']['confidence']:.2%}")
    print(f"   Time: {results['fast']['time']:.2f}s")
    
    print(f"\n📊 Accurate Mode (60 frames):")
    print(f"   Prediction: {results['accurate']['prediction']}")
    print(f"   Confidence: {results['accurate']['confidence']:.2%}")
    print(f"   Time: {results['accurate']['time']:.2f}s")
    
    print(f"\n⚡ Speed difference: {results['fast']['time'] / results['accurate']['time']:.1f}x faster")
    
    if results['fast']['prediction'] == results['accurate']['prediction']:
        print("✓ Both modes agree on prediction")
    else:
        print("⚠️  Different predictions between modes!")
    
    return results


if __name__ == "__main__":
    model_path = "models/best_deepfake_model_reproducible.pth"
    
    # Test on a FAKE video
    print("\n" + "="*80)
    print("TEST 1: FAKE VIDEO")
    print("="*80)
    test_video_with_modes(
        "test_videos/Celeb_fake_face_only/id33_id34_0001.mp4",
        model_path
    )
    
    # Test on a REAL video
    print("\n\n" + "="*80)
    print("TEST 2: REAL VIDEO")
    print("="*80)
    test_video_with_modes(
        "test_videos/Celeb_real_face_only/id50_0005.mp4",
        model_path
    )
    
    print("\n🎉 Comparison complete!")
