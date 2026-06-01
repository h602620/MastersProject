import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
import math


class SplitScreenGenerator:
    """Generate split-screen videos from multiple video files (MP4, MKV, AVI, MOV)."""
    
    SUPPORTED_FORMATS = ['.mp4', '.mkv', '.avi', '.mov']
    
    def __init__(self, 
                 folder_paths: Optional[List[str]] = None,
                 file_paths: Optional[List[str]] = None,
                 output_path: Optional[str] = None,
                 output_filename: Optional[str] = None,
                 max_resolution: int = 3840,
                 sync_by_time: bool = False,
                 output_fps: Optional[float] = None,
                 match_duration: bool = False):
        """
        Initialize the split-screen generator.
        
        Args:
            folder_paths: List of folder paths containing video files
            file_paths: List of specific video file paths
            output_path: Path for output file (if None, uses first folder/file directory)
            output_filename: Name for output file (default: "split_screen.mp4")
            max_resolution: Maximum width or height for output video (default: 3840 for 4K)
            sync_by_time: If True, sync videos by timestamp instead of frame number.
                         Useful when videos have different FPS but same time range.
            output_fps: Output video FPS. If None, uses first video's FPS (default).
                       Only used when sync_by_time=True.
            match_duration: If True, scale all videos to match the first video's duration.
                           Videos will play faster/slower to match the reference duration.
        """
        self.video_files: List[Path] = []
        self.max_resolution = max_resolution
        self.sync_by_time = sync_by_time
        self.output_fps = output_fps
        self.match_duration = match_duration
        
        # Process folder paths - find all supported video formats
        if folder_paths:
            for folder in folder_paths:
                folder_path = Path(folder)
                if not folder_path.exists():
                    continue
                
                # Find all supported video files
                for ext in self.SUPPORTED_FORMATS:
                    video_files = sorted(list(folder_path.glob(f"*{ext}")))
                    self.video_files.extend(video_files)
        
        # Process specific file paths
        if file_paths:
            for file in file_paths:
                file_path = Path(file)
                if file_path.exists() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                    self.video_files.append(file_path)
        
        # Use default folder if nothing specified
        if not folder_paths and not file_paths:
            default_folder = Path(r"EndEffectorAndSourceExtractionSimulation\Simulation_data\2025-12-03_14-28-44\CameraLog")
            if default_folder.exists():
                for ext in self.SUPPORTED_FORMATS:
                    self.video_files.extend(sorted(default_folder.glob(f"*{ext}")))
        
        if not self.video_files:
            raise ValueError(f"No video files found. Supported formats: {', '.join(self.SUPPORTED_FORMATS)}")
        
        # Remove duplicates
        self.video_files = list(dict.fromkeys(self.video_files))
        
        # Setup output path
        output_path = Path(output_path) if output_path else self.video_files[0].parent
        output_path.mkdir(parents=True, exist_ok=True)
        
        output_filename = output_filename or "split_screen.mp4"
        self.output_file = output_path / output_filename
        
        sync_mode = "time-based" if sync_by_time else "frame-based"
        if match_duration:
            sync_mode += " with duration matching"
        print(f"Combining {len(self.video_files)} videos ({sync_mode}) → {self.output_file}")
        for i, vf in enumerate(self.video_files, 1):
            print(f"  {i}. {vf.name}")
    
    def _calculate_grid_layout(self, num_videos: int) -> Tuple[int, int]:
        """Calculate optimal grid layout (rows, cols)."""
        cols = math.ceil(math.sqrt(num_videos))
        rows = math.ceil(num_videos / cols)
        return rows, cols
    
    def _calculate_scaled_dimensions(self, original_width: int, original_height: int, 
                                     rows: int, cols: int) -> Tuple[int, int, int, int]:
        """
        Calculate cell and output dimensions with scaling to respect max_resolution.
        
        Returns:
            (cell_width, cell_height, output_width, output_height)
        """
        output_width = original_width * cols
        output_height = original_height * rows
        
        # Check if scaling is needed
        if output_width <= self.max_resolution and output_height <= self.max_resolution:
            return original_width, original_height, output_width, output_height
        
        # Calculate scale factor
        scale_factor = min(
            self.max_resolution / output_width,
            self.max_resolution / output_height
        )
        
        # Scale down cell dimensions (ensure even dimensions)
        cell_width = int(original_width * scale_factor)
        cell_height = int(original_height * scale_factor)
        cell_width = cell_width - (cell_width % 2)
        cell_height = cell_height - (cell_height % 2)
        
        output_width = cell_width * cols
        output_height = cell_height * rows
        
        print(f"Scaled down by {scale_factor:.2f}x to fit {self.max_resolution}p limit")
        
        return cell_width, cell_height, output_width, output_height
    
    def _get_frame_at_time(self, cap: cv2.VideoCapture, time_ms: float) -> Optional[np.ndarray]:
        """
        Get frame at specific timestamp (milliseconds).
        
        Args:
            cap: Video capture object
            time_ms: Timestamp in milliseconds
            
        Returns:
            Frame at given time, or None if failed
        """
        cap.set(cv2.CAP_PROP_POS_MSEC, time_ms)
        ret, frame = cap.read()
        return frame if ret else None
    
    def _generate_duration_matched(self, captures: List[cv2.VideoCapture],
                                   cell_width: int, cell_height: int,
                                   output_width: int, output_height: int,
                                   rows: int, cols: int, fps: float) -> int:
        """
        Generate split-screen video with all videos scaled to match first video's duration.
        
        Returns:
            Number of frames generated
        """
        # Get durations and calculate speed factors
        durations = []
        speed_factors = []
        
        for i, cap in enumerate(captures):
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            duration_ms = (frame_count / video_fps) * 1000.0 if video_fps > 0 else 0
            durations.append(duration_ms)
            
            if i == 0:
                # First video is the reference
                speed_factors.append(1.0)
            else:
                # Calculate speed factor to match first video's duration
                speed_factor = duration_ms / durations[0] if durations[0] > 0 else 1.0
                speed_factors.append(speed_factor)
        
        reference_duration_ms = durations[0]
        
        print(f"\nDuration matching:")
        for i, (dur, speed) in enumerate(zip(durations, speed_factors)):
            status = "reference" if i == 0 else f"{speed:.2f}x speed"
            print(f"  Video {i+1}: {dur/1000:.2f}s → {status}")
        print(f"Output duration: {reference_duration_ms/1000:.2f}s")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(self.output_file), fourcc, fps, (output_width, output_height))
        
        if not out.isOpened():
            raise RuntimeError(f"Could not create output video: {self.output_file}")
        
        # Generate frames at regular time intervals
        frame_idx = 0
        time_step_ms = 1000.0 / fps
        current_time_ms = 0.0
        
        while current_time_ms < reference_duration_ms:
            canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)
            
            # Get frame from each video at scaled timestamp
            all_frames_valid = True
            num_videos = len(captures)
            for idx, (cap, speed_factor) in enumerate(zip(captures, speed_factors)):
                # Scale time based on speed factor
                scaled_time_ms = current_time_ms * speed_factor
                frame = self._get_frame_at_time(cap, scaled_time_ms)
                
                if frame is None:
                    all_frames_valid = False
                    break
                
                row = idx // cols
                col = idx % cols
                num_in_row = min(cols, num_videos - row * cols)
                x_offset = ((cols - num_in_row) * cell_width) // 2

                y_start = row * cell_height
                x_start = col * cell_width + x_offset
                
                # Resize frame to cell dimensions
                frame = cv2.resize(frame, (cell_width, cell_height), interpolation=cv2.INTER_LINEAR)
                
                canvas[y_start:y_start+cell_height, x_start:x_start+cell_width] = frame
            
            if not all_frames_valid:
                break
            
            out.write(canvas)
            frame_idx += 1
            current_time_ms += time_step_ms
            
            if frame_idx % 30 == 0:
                print(f"Frame {frame_idx} (t={current_time_ms/1000:.2f}s)", end='\r')
        
        out.release()
        return frame_idx
    
    def _generate_time_based(self, captures: List[cv2.VideoCapture], 
                            cell_width: int, cell_height: int,
                            output_width: int, output_height: int,
                            rows: int, cols: int, fps: float) -> int:
        """
        Generate split-screen video synchronized by time.
        
        Returns:
            Number of frames generated
        """
        # Find shortest video duration
        durations = []
        for cap in captures:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            duration_ms = (frame_count / video_fps) * 1000.0 if video_fps > 0 else 0
            durations.append(duration_ms)
        
        min_duration_ms = min(durations)
        print(f"Video durations: {[f'{d/1000:.2f}s' for d in durations]}")
        print(f"Using shortest duration: {min_duration_ms/1000:.2f}s")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(self.output_file), fourcc, fps, (output_width, output_height))
        
        if not out.isOpened():
            raise RuntimeError(f"Could not create output video: {self.output_file}")
        
        # Generate frames at regular time intervals
        frame_idx = 0
        time_step_ms = 1000.0 / fps
        current_time_ms = 0.0
        
        while current_time_ms < min_duration_ms:
            canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)
            
            # Get frame from each video at current timestamp
            all_frames_valid = True
            num_videos = len(captures)
            for idx, cap in enumerate(captures):
                frame = self._get_frame_at_time(cap, current_time_ms)
                
                if frame is None:
                    all_frames_valid = False
                    break
                
                row = idx // cols
                col = idx % cols
                num_in_row = min(cols, num_videos - row * cols)
                x_offset = ((cols - num_in_row) * cell_width) // 2

                y_start = row * cell_height
                x_start = col * cell_width + x_offset
                
                # Resize frame to cell dimensions
                frame = cv2.resize(frame, (cell_width, cell_height), interpolation=cv2.INTER_LINEAR)
                
                canvas[y_start:y_start+cell_height, x_start:x_start+cell_width] = frame
            
            if not all_frames_valid:
                break
            
            out.write(canvas)
            frame_idx += 1
            current_time_ms += time_step_ms
            
            if frame_idx % 30 == 0:
                print(f"Frame {frame_idx} (t={current_time_ms/1000:.2f}s)", end='\r')
        
        out.release()
        return frame_idx
    
    def _generate_frame_based(self, captures: List[cv2.VideoCapture],
                             cell_width: int, cell_height: int,
                             output_width: int, output_height: int,
                             rows: int, cols: int, fps: float) -> int:
        """
        Generate split-screen video synchronized by frame number.
        
        Returns:
            Number of frames generated
        """
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(self.output_file), fourcc, fps, (output_width, output_height))
        
        if not out.isOpened():
            raise RuntimeError(f"Could not create output video: {self.output_file}")
        
        # Generate frames
        frame_idx = 0
        while True:
            frames = []
            for cap in captures:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            
            if len(frames) != len(captures):
                break
            
            # Create canvas
            canvas = np.zeros((output_height, output_width, 3), dtype=np.uint8)
            
            # Place frames in grid
            num_videos = len(frames)
            for idx, frame in enumerate(frames):
                row = idx // cols
                col = idx % cols
                num_in_row = min(cols, num_videos - row * cols)
                x_offset = ((cols - num_in_row) * cell_width) // 2

                y_start = row * cell_height
                x_start = col * cell_width + x_offset
                
                # Resize frame to cell dimensions
                frame = cv2.resize(frame, (cell_width, cell_height), interpolation=cv2.INTER_LINEAR)
                
                canvas[y_start:y_start+cell_height, x_start:x_start+cell_width] = frame
            
            out.write(canvas)
            frame_idx += 1
            
            if frame_idx % 30 == 0:
                print(f"Frame {frame_idx}", end='\r')
        
        out.release()
        return frame_idx
    
    def generate(self) -> None:
        """Generate the split-screen video."""
        # Open video captures
        captures = []
        for video_file in self.video_files:
            cap = cv2.VideoCapture(str(video_file))
            if cap.isOpened():
                captures.append(cap)
            else:
                print(f"Warning: Could not open {video_file.name}")
        
        if not captures:
            raise RuntimeError("Could not open any video files")
        
        # Get properties
        original_width = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
        first_fps = captures[0].get(cv2.CAP_PROP_FPS)
        
        # Determine output FPS
        if self.output_fps is not None:
            fps = self.output_fps
        else:
            fps = first_fps
        
        # Calculate grid layout
        rows, cols = self._calculate_grid_layout(len(captures))
        
        # Calculate scaled dimensions
        cell_width, cell_height, output_width, output_height = self._calculate_scaled_dimensions(
            original_width, original_height, rows, cols
        )
        
        print(f"Grid: {rows}×{cols}")
        print(f"Cell: {cell_width}×{cell_height}")
        print(f"Output: {output_width}×{output_height}, FPS: {fps:.2f}")
        
        # Generate based on mode
        if self.match_duration:
            frame_count = self._generate_duration_matched(captures, cell_width, cell_height,
                                                          output_width, output_height, rows, cols, fps)
        elif self.sync_by_time:
            frame_count = self._generate_time_based(captures, cell_width, cell_height, 
                                                    output_width, output_height, rows, cols, fps)
        else:
            frame_count = self._generate_frame_based(captures, cell_width, cell_height,
                                                     output_width, output_height, rows, cols, fps)
        
        # Cleanup
        for cap in captures:
            cap.release()
        
        print(f"\n✓ Generated {frame_count} frames → {self.output_file}")


