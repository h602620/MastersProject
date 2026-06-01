import cv2
import numpy as np
import sys
import os
from Helpers.Callbacks import make_pick_color_hsv

# ======================================================
#               DEFAULT SETTINGS
# ======================================================
DEFAULT_VIDEO      = "..\\Camera_Data\\2026-03-25-162945-VisionExperiment.mp4"
DEFAULT_MASK       = "..\\Camera_Data\\2026-03-25-162945-VisionExperiment_mask.png"
DEFAULT_START_TIME = 250.0
DEFAULT_PAUSED     = False

DEFAULT_HMIN  = 0
DEFAULT_HMAX  = 15    # lower red range  [0  - 15 ]
DEFAULT_HMIN2 = 165   # upper red range  [165 - 180]
DEFAULT_HMAX2 = 180
DEFAULT_SMIN  = 100
DEFAULT_SMAX  = 255
DEFAULT_VMIN  = 50
DEFAULT_VMAX  = 255


def load_roi_mask(mask_path, frame_shape):
    if not os.path.isabs(mask_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        mask_path  = os.path.join(script_dir, mask_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Cannot load mask from {mask_path}")
        return None
    h, w = frame_shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    print(f"ROI mask loaded: {mask_path}")
    return mask


def setup_windows(pick_color_callback):
    """Create windows and trackbars."""
    def nothing(a): pass

    cv2.namedWindow("HSV")
    cv2.setMouseCallback("HSV", pick_color_callback)
    cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Controls", 400, 400)

    cv2.createTrackbar("Hmin1", "Controls", DEFAULT_HMIN,  180, nothing)
    cv2.createTrackbar("Hmax1", "Controls", DEFAULT_HMAX,  180, nothing)
    cv2.createTrackbar("Hmin2", "Controls", DEFAULT_HMIN2, 180, nothing)
    cv2.createTrackbar("Hmax2", "Controls", DEFAULT_HMAX2, 180, nothing)
    cv2.createTrackbar("Smin",  "Controls", DEFAULT_SMIN,  255, nothing)
    cv2.createTrackbar("Smax",  "Controls", DEFAULT_SMAX,  255, nothing)
    cv2.createTrackbar("Vmin",  "Controls", DEFAULT_VMIN,  255, nothing)
    cv2.createTrackbar("Vmax",  "Controls", DEFAULT_VMAX,  255, nothing)


def read_trackbars():
    H_min1 = cv2.getTrackbarPos("Hmin1", "Controls")
    H_max1 = cv2.getTrackbarPos("Hmax1", "Controls")
    H_min2 = cv2.getTrackbarPos("Hmin2", "Controls")
    H_max2 = cv2.getTrackbarPos("Hmax2", "Controls")
    S_min  = cv2.getTrackbarPos("Smin",  "Controls")
    S_max  = cv2.getTrackbarPos("Smax",  "Controls")
    V_min  = cv2.getTrackbarPos("Vmin",  "Controls")
    V_max  = cv2.getTrackbarPos("Vmax",  "Controls")
    S_min, S_max = min(S_min, S_max), max(S_min, S_max)
    V_min, V_max = min(V_min, V_max), max(V_min, V_max)
    return H_min1, H_max1, H_min2, H_max2, S_min, S_max, V_min, V_max


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(script_dir, DEFAULT_VIDEO)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Cannot open video"); sys.exit(1)

    ret, last_frame = cap.read()
    if not ret:
        print("Error: Cannot read frame"); sys.exit(1)

    if DEFAULT_START_TIME > 0:
        fps         = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(DEFAULT_START_TIME * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, last_frame = cap.read()
        print(f"Skipped to {DEFAULT_START_TIME}s (frame {start_frame})")

    roi_mask      = load_roi_mask(DEFAULT_MASK, last_frame.shape)
    frame_hsv     = cv2.cvtColor(last_frame, cv2.COLOR_BGR2HSV)
    frame_hsv_ref = [frame_hsv]

    setup_windows(make_pick_color_hsv(frame_hsv_ref))
    paused = DEFAULT_PAUSED

    while True:
        H_min1, H_max1, H_min2, H_max2, S_min, S_max, V_min, V_max = read_trackbars()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame       = frame.copy()
            frame_hsv        = cv2.cvtColor(last_frame, cv2.COLOR_BGR2HSV)
            frame_hsv_ref[0] = frame_hsv

        # ── Dual mask for red wrap-around ──────────────────
        mask1 = cv2.inRange(frame_hsv,
                            np.array([H_min1, S_min, V_min], dtype=np.uint8),
                            np.array([H_max1, S_max, V_max], dtype=np.uint8))
        mask2 = cv2.inRange(frame_hsv,
                            np.array([H_min2, S_min, V_min], dtype=np.uint8),
                            np.array([H_max2, S_max, V_max], dtype=np.uint8))
        mask  = cv2.bitwise_or(mask1, mask2)

        if roi_mask is not None:
            mask = cv2.bitwise_and(mask, roi_mask)

        # ── Overlay mask on frame (green) ──────────────────
        display          = last_frame.copy()
        green_overlay    = np.zeros_like(display)
        green_overlay[:] = (0, 255, 0)
        mask_3ch         = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        display          = np.where(mask_3ch > 0,
                                    cv2.addWeighted(display, 0.5, green_overlay, 0.5, 0),
                                    display)

        cv2.putText(display,
                    f"H:[{H_min1}-{H_max1}|{H_min2}-{H_max2}] S:[{S_min}-{S_max}] V:[{V_min}-{V_max}]",
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

        # ── Stack: video top, mask bottom ──────────────────
        h, w     = display.shape[:2]
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined = np.vstack([
            cv2.resize(display,  (w, h // 2)),
            cv2.resize(mask_bgr, (w, h // 2))
        ])
        cv2.imshow("HSV", combined)

        key = cv2.waitKey(10) & 0xFF
        if key == 27:
            break
        elif key in (ord('p'), ord('P')):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()