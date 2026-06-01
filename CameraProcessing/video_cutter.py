import cv2
from pathlib import Path



def cut_video(input_path: str, output_path: str, start_time: float, end_time: float):
    """
    Cut video segment between start_time and end_time.
    
    Args:
        input_path: Path to input video file
        output_path: Path for output video file
        start_time: Start time in seconds
        end_time: End time in seconds
    """
    # Open input video
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Input video: {input_path}")
    print(f"  Duration: {duration:.2f}s ({total_frames} frames at {fps:.2f} FPS)")
    print(f"  Resolution: {width}×{height}")
    print(f"\nExtracting segment:")
    print(f"  Start: {start_time:.2f}s")
    print(f"  End: {end_time:.2f}s")
    print(f"  Duration: {end_time - start_time:.2f}s")
    
    # Calculate frame numbers
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    
    # Validate times
    if start_time < 0:
        raise ValueError(f"Start time {start_time}s is negative")
    if end_time > duration:
        raise ValueError(f"End time {end_time}s exceeds video duration {duration:.2f}s")
    if start_time >= end_time:
        raise ValueError(f"Start time {start_time}s must be less than end time {end_time}s")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")
    
    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    # Extract frames
    frame_count = 0
    current_frame = start_frame
    
    while current_frame < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        out.write(frame)
        frame_count += 1
        current_frame += 1
        
        if frame_count % 30 == 0:
            progress = (current_frame - start_frame) / (end_frame - start_frame) * 100
            print(f"  Progress: {progress:.1f}% ({frame_count} frames)", end='\r')
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✓ Extracted {frame_count} frames → {output_path}")


def main():
    """Main entry point for video cutting."""



if __name__ == "__main__":
    main()



