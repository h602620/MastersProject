import cv2
import numpy as np
import argparse
import os
import json

DEFAULT_START_TIME = 114.0   # ← single source of truth

class MaskMaker:
    def __init__(self, video_path, start_time=DEFAULT_START_TIME):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        # ── Seek to start time ─────────────────────────────────
        if start_time > 0.0:
            fps         = self.cap.get(cv2.CAP_PROP_FPS)
            start_frame = int(start_time * fps)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            print(f"Seeked to {start_time}s (frame {start_frame})")

        ret, self.frame = self.cap.read()
        if not ret:
            raise RuntimeError("Cannot read frame at requested time")
        
        self.display = self.frame.copy()
        self.points = []
        self.mask = None
        self.drawing = True
        self.window_name = "Mask Maker - Click to add points, Right-click to undo"
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.drawing:
            # Add a point
            self.points.append((x, y))
            self.update_display()
        
        elif event == cv2.EVENT_RBUTTONDOWN and self.drawing:
            # Undo last point
            if self.points:
                self.points.pop()
                self.update_display()
    
    def update_display(self):
        self.display = self.frame.copy()
        
        if len(self.points) > 0:
            # Draw points
            for i, pt in enumerate(self.points):
                cv2.circle(self.display, pt, 5, (0, 255, 0), -1)
                cv2.putText(self.display, str(i + 1), (pt[0] + 8, pt[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw lines between points
            for i in range(len(self.points) - 1):
                cv2.line(self.display, self.points[i], self.points[i + 1], (0, 255, 0), 2)
            
            # Draw closing line if more than 2 points
            if len(self.points) > 2:
                cv2.line(self.display, self.points[-1], self.points[0], (0, 255, 0), 1)
        
        # Draw instructions
        h = self.display.shape[0]
        instructions = [
            "Left-click: Add point",
            "Right-click: Undo point",
            "ENTER: Finish polygon & save",
            "R: Reset all points",
            "SPACE: Toggle mask preview",
            "N: Next frame",
            "Q: Quit without saving",
        ]
        for i, text in enumerate(instructions):
            cv2.putText(self.display, text, (10, h - 20 - i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def create_mask(self):
        """Create a binary mask from the polygon points"""
        if len(self.points) < 3:
            print("Need at least 3 points to create a mask")
            return None
        
        mask = np.zeros(self.frame.shape[:2], dtype=np.uint8)
        pts = np.array(self.points, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        return mask
    
    def show_preview(self):
        """Show the mask applied to the frame"""
        mask = self.create_mask()
        if mask is not None:
            masked = cv2.bitwise_and(self.frame, self.frame, mask=mask)
            # Blend: show masked region normally, rest darkened
            dark = (self.frame * 0.3).astype(np.uint8)
            preview = np.where(mask[:, :, np.newaxis] == 255, self.frame, dark)
            
            # Draw polygon outline
            pts = np.array(self.points, dtype=np.int32)
            cv2.polylines(preview, [pts], True, (0, 255, 0), 2)
            
            h = preview.shape[0]
            cv2.putText(preview, "MASK PREVIEW - Press SPACE to go back",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return preview
        return self.display
    
    def save_mask(self, output_dir=None):
        """Save the mask as an image and the points as JSON"""
        mask = self.create_mask()
        if mask is None:
            return
        
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(self.video_path))
        
        base_name = os.path.splitext(os.path.basename(self.video_path))[0]
        mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
        json_path = os.path.join(output_dir, f"{base_name}_mask_points.json")
        
        # Save mask image
        cv2.imwrite(mask_path, mask)
        print(f"Mask saved to: {mask_path}")
        
        # Save points as JSON for later editing
        h, w = self.frame.shape[:2]
        mask_data = {
            "video": os.path.basename(self.video_path),
            "frame_width": w,
            "frame_height": h,
            "points": self.points
        }
        with open(json_path, "w") as f:
            json.dump(mask_data, f, indent=2)
        print(f"Points saved to: {json_path}")
        
        self.mask = mask
    
    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.update_display()
        
        preview_mode = False
        
        while True:
            if preview_mode:
                cv2.imshow(self.window_name, self.show_preview())
            else:
                cv2.imshow(self.window_name, self.display)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                print("Quit without saving")
                break
            
            elif key == 13:  # ENTER
                if len(self.points) >= 3:
                    self.save_mask()
                    print("Mask saved! Press Q to quit or continue editing.")
                else:
                    print("Need at least 3 points")
            
            elif key == ord('r'):
                self.points = []
                preview_mode = False
                self.update_display()
                print("Points reset")
            
            elif key == ord(' '):
                if len(self.points) >= 3:
                    preview_mode = not preview_mode
            
            elif key == ord('n'):
                ret, frame = self.cap.read()
                if ret:
                    self.frame = frame
                    self.update_display()
                else:
                    print("End of video, rewinding...")
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, self.frame = self.cap.read()
                    self.update_display()
        
        self.cap.release()
        cv2.destroyAllWindows()
        return self.mask


def load_mask(mask_path):
    """Utility to load a previously saved mask"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot load mask: {mask_path}")
    return mask


def load_mask_from_points(json_path, frame_shape):
    """Utility to recreate mask from saved points JSON"""
    with open(json_path, "r") as f:
        data = json.load(f)
    
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    pts = np.array(data["points"], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Mask Maker for Video")
    parser.add_argument("--video", type=str,
                        default="Camera_Data\\2026-03-26-154256-SourceExtraction.mp4",
                        help="Path to video file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for mask files (default: same as video)")
    parser.add_argument("--startTime", type=float, default=DEFAULT_START_TIME,
                        help="Time in seconds to seek to before capturing the mask frame")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(script_dir, args.video) if not os.path.isabs(args.video) else args.video

    output_dir = None
    if args.output:
        output_dir = os.path.join(script_dir, args.output) if not os.path.isabs(args.output) else args.output

    maker = MaskMaker(video_path, start_time=args.startTime)   # ← pass start time
    mask  = maker.run()