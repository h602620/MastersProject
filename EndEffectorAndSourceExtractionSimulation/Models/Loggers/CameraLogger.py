import numpy as np
import mujoco
from pathlib import Path
from datetime import datetime
import cv2
from typing import Optional
from .BaseLogger import BaseLogger 

class CameraLogger(BaseLogger):
    
    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 camera_names: Optional[list] = None,
                 interval: float = 0.002,
                 folder: str = "SimulationData",
                 width: int = 640,
                 height: int = 480,
                 save_format: str = 'mp4',
                 use_sim_time: bool = True,
                 target_fps: Optional[float] = None,
                 simulation_timestamp: Optional[str] = None,
                 visible_geom_groups: Optional[list] = None,
                 stream_to_disk: bool = True):        # ← NEW: write directly to disk
        
        super().__init__(
            model, data, interval, folder,
            simulation_timestamp=simulation_timestamp,
            logger_subfolder="CameraLog"
        )
        
        self.width          = width
        self.height         = height
        self.save_format    = save_format
        self.use_sim_time   = use_sim_time
        self.target_fps     = target_fps
        self.stream_to_disk = stream_to_disk
        self.visible_geom_groups = visible_geom_groups

        print(f"\n=== Initializing CameraLogger ===")
        print(f"Simulation timestamp: {self.simulation_timestamp}")
        print(f"Stream to disk: {stream_to_disk}")
        
        # Find cameras
        if camera_names is None:
            self.camera_names = [self.model.camera(i).name for i in range(self.model.ncam)]
        else:
            self.camera_names = camera_names

        # ── Streaming mode: VideoWriter per camera, no RAM buffer ──
        self._writers      = {}   # cam_name → cv2.VideoWriter
        self._video_paths  = {}   # cam_name → Path
        self._frame_counts = {cam: 0 for cam in self.camera_names}

        # ── Buffered mode (fallback) ──
        self.frames          = {cam: [] for cam in self.camera_names}
        self.timestamps      = {cam: [] for cam in self.camera_names}
        self.real_timestamps = {cam: [] for cam in self.camera_names}

        # Renderer
        self.renderer     = mujoco.Renderer(model, height=height, width=width)
        self.scene_option = mujoco.MjvOption()

        if visible_geom_groups is not None:
            for i in range(6):
                self.scene_option.geomgroup[i] = 0
            for g in visible_geom_groups:
                if 0 <= g < 6:
                    self.scene_option.geomgroup[g] = 1
            print(f"Visible geom groups: {visible_geom_groups}")
        else:
            for i in range(6):
                self.scene_option.geomgroup[i] = 1
            print(f"Visible geom groups: All (0-5)")

        fps = target_fps if target_fps else 1.0 / interval
        print(f"Recording {len(self.camera_names)} cameras: {self.camera_names}")
        print(f"Recording at {interval:.3f}s interval (~{fps:.1f} FPS)")

    def _get_writer(self, cam_name: str, output_folder: Path) -> cv2.VideoWriter:
        """Open a VideoWriter for a camera (streaming mode)."""
        if cam_name in self._writers:
            return self._writers[cam_name]

        output_folder.mkdir(parents=True, exist_ok=True)
        ext        = 'mp4' if self.save_format == 'mp4' else 'avi'
        video_path = output_folder / f"{cam_name}.{ext}"
        fps        = self.target_fps if self.target_fps else (1.0 / self.interval)
        fourcc     = cv2.VideoWriter_fourcc(*'mp4v') if ext == 'mp4' else cv2.VideoWriter_fourcc(*'XVID')
        writer     = cv2.VideoWriter(str(video_path), fourcc, fps, (self.width, self.height))

        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {cam_name} at {video_path}")

        self._writers[cam_name]     = writer
        self._video_paths[cam_name] = video_path
        print(f"  ✓ Opened video stream: {video_path}")
        return writer

    def reset(self, output_folder: Optional[str] = None) -> None:
        """Clear buffers and (re)open video writers if streaming."""
        # Close any open writers
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        self._video_paths.clear()
        self._frame_counts = {cam: 0 for cam in self.camera_names}

        for cam in self.camera_names:
            self.frames[cam].clear()
            self.timestamps[cam].clear()
            self.real_timestamps[cam].clear()

        self._last_sample_time = None

        # Pre-open writers if folder known
        if self.stream_to_disk and output_folder:
            folder = Path(output_folder)
            for cam in self.camera_names:
                self._get_writer(cam, folder)

        print(f"CameraLogger reset (stream_to_disk={self.stream_to_disk})")

    def set_output_folder(self, output_folder: str) -> None:
        """Set output folder and open writers (call before simulation loop)."""
        folder = Path(output_folder)
        for cam in self.camera_names:
            self._get_writer(cam, folder)

    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        current_time = sim_time if sim_time is not None else self.data.time

        if not force and self._last_sample_time is not None:
            if current_time - self._last_sample_time < self.interval:
                return

        import time
        wall_time = time.time()

        for cam_name in self.camera_names:
            try:
                self.renderer.update_scene(self.data, camera=cam_name,
                                           scene_option=self.scene_option)
                frame = self.renderer.render()

                if frame is None or frame.size == 0:
                    continue

                if self.stream_to_disk and cam_name in self._writers:
                    # ── Write directly to disk — no RAM buffer ──
                    self._writers[cam_name].write(
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    )
                    self._frame_counts[cam_name] += 1
                else:
                    # ── Fallback: buffer in RAM ──
                    self.frames[cam_name].append(frame.copy())
                    self.timestamps[cam_name].append(current_time)
                    self.real_timestamps[cam_name].append(wall_time)

            except Exception as e:
                print(f"Error capturing {cam_name}: {e}")

        self._last_sample_time = current_time

    def get_buffer(self):
        if self.stream_to_disk:
            return self._frame_counts
        return {cam: len(frames) for cam, frames in self.frames.items()}

    def get_logger_name(self) -> str:
        return "CameraLogger"

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True):
        if self.stream_to_disk:
            # Release writers — video files already on disk
            saved = {}
            for cam_name, writer in self._writers.items():
                writer.release()
                path = self._video_paths.get(cam_name, "unknown")
                print(f"  {cam_name}: {self._frame_counts[cam_name]} frames → {path}")
                saved[cam_name] = str(path)
            self._writers.clear()
            return saved

        # ── Buffered fallback (original logic) ──
        output_folder = Path(folder) if folder else self.folder
        output_folder.mkdir(parents=True, exist_ok=True)
        saved_files = {}

        for cam_name in self.camera_names:
            if not self.frames[cam_name]:
                print(f"  {cam_name}: No frames to save")
                continue
            try:
                ext        = 'mp4' if self.save_format == 'mp4' else 'avi'
                video_path = output_folder / f"{cam_name}.{ext}"
                fps        = self.target_fps if self.target_fps else (1.0 / self.interval)
                fourcc     = cv2.VideoWriter_fourcc(*'mp4v') if ext == 'mp4' else cv2.VideoWriter_fourcc(*'XVID')
                writer     = cv2.VideoWriter(str(video_path), fourcc, fps, (self.width, self.height))

                for frame in self.frames[cam_name]:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()

                saved_files[cam_name] = str(video_path)
                print(f"  {cam_name}: {len(self.frames[cam_name])} frames → {video_path}")

            except Exception as e:
                print(f"  Error saving {cam_name}: {e}")

        if not keep_buffer:
            self.reset()

        return saved_files