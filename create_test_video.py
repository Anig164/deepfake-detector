"""
Create a simple test video for Grad-CAM demo.

This generates a short video with random frames for testing purposes.
"""

import cv2
import numpy as np

def create_test_video(output_path="test_video.mp4", num_frames=30, fps=10):
    """Create a test video with random colored frames."""
    print(f"Creating test video: {output_path}")
    
    # Video properties
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Create video writer
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Generate frames
    for i in range(num_frames):
        # Create a frame with random colors and some shapes
        frame = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
        
        # Add a moving circle (simulates face-like object)
        center_x = int(width/2 + 100 * np.sin(i * 0.2))
        center_y = int(height/2 + 50 * np.cos(i * 0.2))
        cv2.circle(frame, (center_x, center_y), 80, (255, 200, 150), -1)
        
        # Add some "facial features"
        # Eyes
        cv2.circle(frame, (center_x - 25, center_y - 20), 10, (50, 50, 50), -1)
        cv2.circle(frame, (center_x + 25, center_y - 20), 10, (50, 50, 50), -1)
        
        # Mouth
        cv2.ellipse(frame, (center_x, center_y + 20), (30, 15), 0, 0, 180, (50, 50, 50), 2)
        
        # Add frame number
        cv2.putText(frame, f"Frame {i+1}/{num_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"✓ Created {num_frames} frames at {fps} FPS")
    print(f"✓ Video saved to: {output_path}")
    print(f"\nNow run:")
    print(f"  python3 demo_gradcam.py {output_path}")

if __name__ == "__main__":
    create_test_video()
