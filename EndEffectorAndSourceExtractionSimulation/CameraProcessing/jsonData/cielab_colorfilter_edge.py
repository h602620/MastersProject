import cv2
from jax.collect_profile import parser
import numpy as np
import argparse
import sys
import math
import os
import json
import time

# ======================================================
#               DEFAULT SETTINGS
# ======================================================
DEFAULTS = {
    "Lmin": 20,
    "Lmax": 80,
    "Amin": 155,
    "Amax": 195,
    "Bmin": 128,
    "Bmax": 155,
    "canny_low":  30,
    "canny_high": 90,
    "angle_tol":  20.0,
    "process_noise": 0.003,
    "measure_noise": 30.0,
    "morph_kernel_size": 10,
    "smooth_alpha": 0.15,
}

# Global variables for smoothing
prev_angle = None
smooth_angle = None
kalman_filters = None
prev_edge_angles = None  # track previous edge angles for seeding

def create_kalman_filter():
    """Create a Kalman filter for 2D point tracking with velocity"""
    kf = cv2.KalmanFilter(4, 2)  # 4 state variables (x, y, vx, vy), 2 measurements (x, y)
    
    # State transition matrix (constant velocity model)
    dt = 1.0  # Time step (1 frame)
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    
    # Measurement matrix (we only measure x, y)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    
    # Process noise covariance (how much we trust the model)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.003
    
    # Measurement noise covariance (how much we trust measurements)
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 30.0
    
    # Error covariance
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    
    return kf

def initialize_kalman_filters(hex_pts):
    """Initialize 6 Kalman filters with initial hexagon points"""
    filters = []
    for pt in hex_pts:
        kf = create_kalman_filter()
        # Set initial state [x, y, 0, 0]
        kf.statePre = np.array([[pt[0]], [pt[1]], [0], [0]], dtype=np.float32)
        kf.statePost = np.array([[pt[0]], [pt[1]], [0], [0]], dtype=np.float32)
        filters.append(kf)
    return filters

def load_roi_mask(mask_path, frame_shape):
    """Load a region-of-interest mask from file and resize to match frame"""
    if not os.path.isabs(mask_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        mask_path = os.path.join(script_dir, mask_path)
    
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Cannot load mask from {mask_path}, proceeding without mask")
        return None
    
    # Resize mask to match frame if needed
    h, w = frame_shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Ensure binary
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    print(f"ROI mask loaded from: {mask_path}")
    return mask

def combine_images(video, mask_lab, mask_filled, label1="Canny Edges", label2="LAB Filled"):
    """Combine all views into a single window with 2x2 grid"""
    h, w = video.shape[:2]
    small_h, small_w = h // 2, w // 2

    # Convert grayscale masks to BGR for stacking
    mask_lab_bgr    = cv2.cvtColor(mask_lab,    cv2.COLOR_GRAY2BGR) if len(mask_lab.shape)    == 2 else mask_lab
    mask_filled_bgr = cv2.cvtColor(mask_filled, cv2.COLOR_GRAY2BGR) if len(mask_filled.shape) == 2 else mask_filled

    mask_lab_resized    = cv2.resize(mask_lab_bgr,    (small_w, small_h))
    mask_filled_resized = cv2.resize(mask_filled_bgr, (small_w, small_h))

    cv2.putText(mask_lab_resized,    label1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(mask_filled_resized, label2, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    masks_row = np.hstack([mask_lab_resized, mask_filled_resized])

    if masks_row.shape[1] < w:
        pad_width = w - masks_row.shape[1]
        padding   = np.zeros((small_h, pad_width, 3), dtype=np.uint8)
        masks_row = np.hstack([masks_row, padding])
    elif masks_row.shape[1] > w:
        masks_row = masks_row[:, :w]

    return np.vstack([video, masks_row])

def find_contour_edge_angles(contour, angle_resolution=2):
    """
    Compute the dominant edge orientations along a contour.
    Returns a list of (angle_deg, strength) where angle_deg is in [0, 180).
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 10:
        return []

    # Compute tangent angles along the contour
    angles = []
    step = max(1, n // 200)   # sample up to ~200 tangent vectors
    for i in range(0, n, step):
        p0 = pts[(i - step) % n]
        p1 = pts[(i + step) % n]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        if dx == 0 and dy == 0:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180   # fold to [0,180)
        angles.append(ang)

    if not angles:
        return []

    # Build orientation histogram
    bins = 180 // angle_resolution
    hist = np.zeros(bins, dtype=np.float32)
    for a in angles:
        idx = int(a / angle_resolution) % bins
        hist[idx] += 1

    # Smooth histogram
    hist = np.convolve(hist, np.ones(3) / 3, mode='same')

    # Find peaks
    peaks = []
    for i in range(bins):
        if hist[i] > hist[(i-1) % bins] and hist[i] > hist[(i+1) % bins] and hist[i] > 2:
            peaks.append((i * angle_resolution, float(hist[i])))

    peaks.sort(key=lambda x: -x[1])
    return peaks


def find_hex_base_angle(contour, prev_base_angle=None, angle_tolerance=20.0):
    """
    Find the base angle of a hexagon by looking for pairs of dominant
    contour edges that are ~60 degrees apart.
    Returns the base angle in degrees, or None if not found.
    """
    peaks = find_contour_edge_angles(contour)
    if len(peaks) < 2:
        return None

    best_angle = None
    best_score = -1

    # If we have a previous angle, bias search toward it
    candidate_seeds = []
    if prev_base_angle is not None:
        candidate_seeds.append(prev_base_angle % 60)   # hex repeats every 60°

    # Try all pairs of dominant edges
    for i in range(len(peaks)):
        for j in range(i + 1, min(len(peaks), 12)):
            a1, s1 = peaks[i]
            a2, s2 = peaks[j]

            diff = abs(a1 - a2) % 180
            diff = min(diff, 180 - diff)

            # We want edges ~60° apart (hex has 3 pairs of parallel edges at 0°, 60°, 120°)
            for target in [60.0, 120.0]:
                if abs(diff - target) < angle_tolerance:
                    score = s1 + s2
                    # Boost score if consistent with previous angle
                    if prev_base_angle is not None:
                        base = a1 % 60
                        pdiff = abs((base - (prev_base_angle % 60) + 30) % 60 - 30)
                        if pdiff < angle_tolerance:
                            score *= 1.5
                    if score > best_score:
                        best_score = score
                        best_angle = a1 % 60   # normalise to one 60° sector

    return best_angle


def fit_hexagon_from_edges(contour, center, radius,
                            prev_base_angle=None, angle_tolerance=20.0):
    """
    Fit a regular hexagon using edge-direction analysis.
    Returns (hex_pts, base_angle) or (None, None).
    """
    base_angle = find_hex_base_angle(contour, prev_base_angle, angle_tolerance)

    if base_angle is None:
        # Fall back to previous angle if available
        if prev_base_angle is not None:
            base_angle = prev_base_angle % 60
        else:
            return None, None

    cx, cy = center
    hex_pts = []
    for k in range(6):
        ang = math.radians(base_angle + k * 60)
        vx = int(cx + radius * math.cos(ang))
        vy = int(cy + radius * math.sin(ang))
        hex_pts.append([vx, vy])

    return np.array(hex_pts, dtype=np.int32), base_angle


def process_frame_edge(frame, frame_lab, roi_mask, cfg):
    """
    Full pipeline for one frame.
    Returns (mask_lab, hull_mask, edges, measured_hex_pts, center, radius, base_angle)
    or (mask_lab, hull_mask, edges, None, None, None, None) if no detection.
    """
    L_min, L_max = cfg["Lmin"], cfg["Lmax"]
    A_min, A_max = cfg["Amin"], cfg["Amax"]
    B_min, B_max = cfg["Bmin"], cfg["Bmax"]

    # ── Step 1: CIELab mask ────────────────────────────────
    lower_lab = np.array([L_min, A_min, B_min], dtype=np.uint8)
    upper_lab = np.array([L_max, A_max, B_max], dtype=np.uint8)
    mask_lab  = cv2.inRange(frame_lab, lower_lab, upper_lab)
    if roi_mask is not None:
        mask_lab = cv2.bitwise_and(mask_lab, roi_mask)

    # ── Step 2: Fill + convex hull mask ───────────────────
    kernel = np.ones((cfg["morph_kernel_size"],) * 2, np.uint8)
    mask_filled = cv2.morphologyEx(mask_lab, cv2.MORPH_CLOSE, kernel)
    h, w = mask_filled.shape
    temp = np.zeros((h+2, w+2), np.uint8)
    mask_nohole = mask_filled.copy()
    cv2.floodFill(mask_nohole, temp, (0, 0), 255)
    mask_filled = mask_filled | cv2.bitwise_not(mask_nohole)
    if roi_mask is not None:
        mask_filled = cv2.bitwise_and(mask_filled, roi_mask)

    hull_mask = np.zeros_like(mask_filled)
    contours_fill, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = None
    if contours_fill:
        largest = max(contours_fill, key=cv2.contourArea)
        hull    = cv2.convexHull(largest)
        cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    # ── Step 3: Canny on greyscale inside hull ─────────────
    gray        = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_masked = cv2.bitwise_and(gray, gray, mask=hull_mask)
    edges       = cv2.Canny(gray_masked, cfg["canny_low"], cfg["canny_high"])
    if roi_mask is not None:
        edges = cv2.bitwise_and(edges, roi_mask)

    # ── Step 4: Contour from filled mask ──────────────────
    contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask_lab, hull_mask, edges, None, None, None, None

    screw_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(screw_contour) < 200:
        return mask_lab, hull_mask, edges, None, None, None, None

    (cx_f, cy_f), radius = cv2.minEnclosingCircle(screw_contour)
    cx, cy = int(cx_f), int(cy_f)

    # ── Step 5: Fit hex from Canny edge contour angles ────
    edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fit_contour = max(edge_contours, key=cv2.contourArea) if edge_contours else screw_contour

    measured_hex_pts, base_angle = fit_hexagon_from_edges(
        fit_contour,
        center=(cx, cy),
        radius=radius,
        prev_base_angle=cfg.get("prev_base_angle"),
        angle_tolerance=cfg["angle_tol"]
    )

    return mask_lab, hull_mask, edges, measured_hex_pts, (cx, cy), radius, base_angle


def main():
    parser = argparse.ArgumentParser(description="CIELab + Edge hex tracker → JSON")
    parser.add_argument("--video",  type=str, default="..\\..\\Camera_Data\\2026-03-25-162945-VisionExperiment.mp4")
    parser.add_argument("--mask",   type=str, default="..\\..\\Camera_Data\\2026-03-25-162945-VisionExperiment_mask.png")
    parser.add_argument("--output",  type=str, default=None)
    parser.add_argument("--startTime", type=float, default=0.0)
    parser.add_argument("--Lmin",  type=int,   default=DEFAULTS["Lmin"])
    parser.add_argument("--Lmax",  type=int,   default=DEFAULTS["Lmax"])
    parser.add_argument("--Amin",  type=int,   default=DEFAULTS["Amin"])
    parser.add_argument("--Amax",  type=int,   default=DEFAULTS["Amax"])
    parser.add_argument("--Bmin",  type=int,   default=DEFAULTS["Bmin"])
    parser.add_argument("--Bmax",  type=int,   default=DEFAULTS["Bmax"])
    parser.add_argument("--cannyLow",  type=int,   default=DEFAULTS["canny_low"])
    parser.add_argument("--cannyHigh", type=int,   default=DEFAULTS["canny_high"])
    parser.add_argument("--angleTol",  type=float, default=DEFAULTS["angle_tol"])
    parser.add_argument("--show",  action="store_true", help="Show live video while processing")
    parser.add_argument("--paused", action="store_true")
    args = parser.parse_args()

    cfg = {
        "Lmin": args.Lmin, "Lmax": args.Lmax,
        "Amin": args.Amin, "Amax": args.Amax,
        "Bmin": args.Bmin, "Bmax": args.Bmax,
        "canny_low":  args.cannyLow,
        "canny_high": args.cannyHigh,
        "angle_tol":  args.angleTol,
        "process_noise":    DEFAULTS["process_noise"],
        "measure_noise":    DEFAULTS["measure_noise"],
        "morph_kernel_size": DEFAULTS["morph_kernel_size"],
        "smooth_alpha":     DEFAULTS["smooth_alpha"],
        "prev_base_angle":  None,
    }

    # ── Resolve paths ──────────────────────────────────────
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    video_path   = args.video if os.path.isabs(args.video) else os.path.join(script_dir, args.video)

    if args.output:
        output_path = args.output if os.path.isabs(args.output) else os.path.join(script_dir, args.output)
    else:
        base        = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(os.path.dirname(video_path), f"{base}_edge_rotation.json")

    # ── Open video ─────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}"); sys.exit(1)

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path}")
    print(f"FPS: {fps}, Total frames: {total_frames}")

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Cannot read first frame"); sys.exit(1)

    if args.startTime > 0:
        start_frame = int(args.startTime * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, first_frame = cap.read()
        if not ret:
            print(f"Error: Cannot seek to {args.startTime}s"); sys.exit(1)
        print(f"Skipped to {args.startTime}s (frame {start_frame})")
        frame_idx = start_frame
    else:
        frame_idx = 0

    roi_mask = load_roi_mask(args.mask, first_frame.shape) if args.mask else None

    # ── Interactive trackbars (only when --show) ───────────
    if args.show:
        cv2.namedWindow("Processing")
        cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Controls", 400, 650)

        def nothing(a): pass
        def pick_color(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                lab = cv2.cvtColor(last_frame_ref[0], cv2.COLOR_BGR2Lab)[y, x]
                m = 15
                cv2.setTrackbarPos("Lmin","Controls", max(0,   int(lab[0])-m))
                cv2.setTrackbarPos("Lmax","Controls", min(255, int(lab[0])+m))
                cv2.setTrackbarPos("Amin","Controls", max(0,   int(lab[1])-m))
                cv2.setTrackbarPos("Amax","Controls", min(255, int(lab[1])+m))
                cv2.setTrackbarPos("Bmin","Controls", max(0,   int(lab[2])-m))
                cv2.setTrackbarPos("Bmax","Controls", min(255, int(lab[2])+m))
                print(f"Picked LAB: {lab}")

        cv2.setMouseCallback("Processing", pick_color)
        last_frame_ref = [first_frame]

        cv2.createTrackbar("Lmin",      "Controls", cfg["Lmin"],      255, nothing)
        cv2.createTrackbar("Lmax",      "Controls", cfg["Lmax"],      255, nothing)
        cv2.createTrackbar("Amin",      "Controls", cfg["Amin"],      255, nothing)
        cv2.createTrackbar("Amax",      "Controls", cfg["Amax"],      255, nothing)
        cv2.createTrackbar("Bmin",      "Controls", cfg["Bmin"],      255, nothing)
        cv2.createTrackbar("Bmax",      "Controls", cfg["Bmax"],      255, nothing)
        cv2.createTrackbar("CannyLow",  "Controls", cfg["canny_low"], 255, nothing)
        cv2.createTrackbar("CannyHigh", "Controls", cfg["canny_high"],255, nothing)
        cv2.createTrackbar("AngleTol",  "Controls", int(cfg["angle_tol"]), 45, nothing)

    # ── State ──────────────────────────────────────────────
    kalman_filters = None
    prev_angle     = None
    smooth_angle   = None
    results        = []
    paused         = args.paused
    start_time     = time.time()

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    while True:
        # Update cfg from trackbars if showing
        if args.show:
            cfg["Lmin"]      = cv2.getTrackbarPos("Lmin",      "Controls")
            cfg["Lmax"]      = cv2.getTrackbarPos("Lmax",      "Controls")
            cfg["Amin"]      = cv2.getTrackbarPos("Amin",      "Controls")
            cfg["Amax"]      = cv2.getTrackbarPos("Amax",      "Controls")
            cfg["Bmin"]      = cv2.getTrackbarPos("Bmin",      "Controls")
            cfg["Bmax"]      = cv2.getTrackbarPos("Bmax",      "Controls")
            cfg["canny_low"] = cv2.getTrackbarPos("CannyLow",  "Controls")
            cfg["canny_high"]= cv2.getTrackbarPos("CannyHigh", "Controls")
            cfg["angle_tol"] = float(cv2.getTrackbarPos("AngleTol", "Controls"))

        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            if args.show:
                last_frame_ref[0] = frame

        timestamp = frame_idx / fps if fps > 0 else 0.0
        frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)

        # ── Run pipeline ───────────────────────────────────
        mask_lab, hull_mask, edges, measured_hex_pts, center, radius, base_angle = \
            process_frame_edge(frame, frame_lab, roi_mask, cfg)

        frame_data = {
            "frame":           frame_idx,
            "timestamp_s":     round(timestamp, 6),
            "detected":        False,
            "raw_angle_deg":   None,
            "smooth_angle_deg":None,
            "center_px":       None,
            "radius_px":       None,
            "hex_points_px":   None,
            "base_angle_deg":  None,
        }

        if measured_hex_pts is not None:
            cfg["prev_base_angle"] = base_angle

            # Kalman
            if kalman_filters is None:
                kalman_filters = initialize_kalman_filters(measured_hex_pts)
                print("Kalman filters initialised")

            for kf in kalman_filters:
                kf.processNoiseCov     = np.eye(4, dtype=np.float32) * cfg["process_noise"]
                kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * cfg["measure_noise"]

            filtered_pts = []
            for i, kf in enumerate(kalman_filters):
                pred    = kf.predict()
                pred_pt = (pred[0][0], pred[1][0])
                best_m  = min(measured_hex_pts,
                              key=lambda m: math.hypot(m[0]-pred_pt[0], m[1]-pred_pt[1]))
                kf.correct(np.array([[np.float32(best_m[0])],
                                     [np.float32(best_m[1])]], dtype=np.float32))
                c = kf.statePost
                filtered_pts.append([int(c[0]), int(c[1])])

            hex_pts = np.array(filtered_pts, dtype=np.int32)
            cx = int(np.mean(hex_pts[:, 0]))
            cy = int(np.mean(hex_pts[:, 1]))

            # Angle
            dx = hex_pts[3][0] - hex_pts[0][0]
            dy = hex_pts[3][1] - hex_pts[0][1]
            angle_deg = (math.degrees(math.atan2(dy, dx)) + 360) % 360
            if prev_angle is not None:
                diff = (angle_deg - prev_angle + 180) % 360 - 180
                if abs(diff) > 90:
                    angle_deg = (angle_deg + 180) % 360
            prev_angle = angle_deg

            alpha = cfg["smooth_alpha"]
            if smooth_angle is None:
                smooth_angle = angle_deg
            else:
                diff = (angle_deg - smooth_angle + 180) % 360 - 180
                smooth_angle = (smooth_angle + alpha * diff) % 360

            frame_data.update({
                "detected":         True,
                "raw_angle_deg":    round(angle_deg, 4),
                "smooth_angle_deg": round(smooth_angle, 4),
                "center_px":        [cx, cy],
                "radius_px":        round(float(radius), 2),
                "hex_points_px":    hex_pts.tolist(),
                "base_angle_deg":   round(float(base_angle), 2),
            })

        else:
            if kalman_filters is not None:
                for kf in kalman_filters:
                    kf.predict()

        results.append(frame_data)

        # ── Progress ───────────────────────────────────────
        if frame_idx % 100 == 0:
            elapsed = time.time() - start_time
            pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%) - {elapsed:.1f}s elapsed")

        # ── Optional live display ──────────────────────────
        if args.show:
            display = frame.copy()
            if roi_mask is not None:
                rc, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display, rc, -1, (100, 100, 100), 2)

            if frame_data["detected"]:
                pts = np.array(frame_data["hex_points_px"], dtype=np.int32)
                for p in pts:
                    cv2.circle(display, tuple(p), 4, (0, 0, 200), -1)
                for i in range(6):
                    cv2.line(display, tuple(pts[i]), tuple(pts[(i+1) % 6]), (200, 200, 200), 1)
                cx, cy = frame_data["center_px"]
                rad = math.radians(smooth_angle)
                cv2.line(display, (cx, cy),
                         (int(cx + 60*math.cos(rad)), int(cy + 60*math.sin(rad))),
                         (0, 0, 255), 2)
                cv2.putText(display, f"Angle: {smooth_angle:.2f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display, f"Base: {frame_data['base_angle_deg']:.1f} deg",
                            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
                cv2.putText(display, "TRACKING", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display, "NO DETECTION", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            cv2.putText(edges_bgr, f"Canny [{cfg['canny_low']}-{cfg['canny_high']}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            h_d, w_d = display.shape[:2]
            small_h, small_w = h_d // 2, w_d // 2
            bot = np.hstack([
                cv2.resize(edges_bgr,                              (small_w, small_h)),
                cv2.resize(cv2.cvtColor(mask_lab, cv2.COLOR_GRAY2BGR), (small_w, small_h))
            ])
            combined = np.vstack([display, bot])
            cv2.imshow("Processing", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("Interrupted by user"); break
            elif key in (ord('p'), ord('P')):
                paused = not paused
            elif key == ord('r'):
                kalman_filters = None
                cfg["prev_base_angle"] = None
                print("Reset")

        if not paused:
            frame_idx += 1

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\nProcessed {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps)")

    # ── Save JSON ──────────────────────────────────────────
    output_data = {
        "video":        os.path.basename(video_path),
        "fps":          fps,
        "total_frames": frame_idx,
        "settings":     {k: v for k, v in cfg.items() if k != "prev_base_angle"},
        "frames":       results,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    detected_count = sum(1 for r in results if r["detected"])
    print(f"Saved {len(results)} frames ({detected_count} detected) to: {output_path}")


if __name__ == "__main__":
    main()
