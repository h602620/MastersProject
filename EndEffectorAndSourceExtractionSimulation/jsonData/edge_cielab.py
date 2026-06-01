import cv2
import numpy as np
import argparse
import sys
import math
import os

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


def main():
    global prev_angle, smooth_angle, kalman_filters, prev_edge_angles

    parser = argparse.ArgumentParser(description="LAB + Edge-based hex tracker")
    parser.add_argument("--video", type=str, default="..\\Camera_Data\\2026-03-25-162945-VisionExperiment.mp4")
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--mask", type=str,
                        default="..\\Camera_Data\\2026-03-25-162945-VisionExperiment_mask.png")
    parser.add_argument("--startTime", type=float, default=250.0)
    parser.add_argument("--Lmin", type=int, default=0)
    parser.add_argument("--Lmax", type=int, default=255)
    parser.add_argument("--Amin", type=int, default=139)
    parser.add_argument("--Amax", type=int, default=159)
    parser.add_argument("--Bmin", type=int, default=126)
    parser.add_argument("--Bmax", type=int, default=146)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_source = 0 if args.video.strip() == "0" else os.path.join(script_dir, args.video)
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: Cannot open video")
        sys.exit(1)

    ret, last_frame = cap.read()
    if not ret:
        print("Error: Cannot read initial frame")
        sys.exit(1)

    if args.startTime > 0:
        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(args.startTime * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, last_frame = cap.read()
        if not ret:
            print(f"Error: Cannot seek to {args.startTime}s")
            sys.exit(1)
        print(f"Skipped to {args.startTime}s (frame {start_frame})")

    roi_mask = None
    if args.mask:
        roi_mask = load_roi_mask(args.mask, last_frame.shape)

    frame_lab = cv2.cvtColor(last_frame, cv2.COLOR_BGR2Lab)

    # ── Mouse callback: sets both min and max around clicked pixel ──
    def pick_color(event, x, y, flags, param):
        nonlocal frame_lab, last_frame
        if event == cv2.EVENT_LBUTTONDOWN:
            h, w = last_frame.shape[:2]
            if y < h:
                lab = frame_lab[y, x]
                margin = 15
                cv2.setTrackbarPos("Lmin", "Controls", max(0,   int(lab[0]) - margin))
                cv2.setTrackbarPos("Lmax", "Controls", min(255, int(lab[0]) + margin))
                cv2.setTrackbarPos("Amin", "Controls", max(0,   int(lab[1]) - margin))
                cv2.setTrackbarPos("Amax", "Controls", min(255, int(lab[1]) + margin))
                cv2.setTrackbarPos("Bmin", "Controls", max(0,   int(lab[2]) - margin))
                cv2.setTrackbarPos("Bmax", "Controls", min(255, int(lab[2]) + margin))
                print(f"Picked LAB: {lab}  → min/max set with ±{margin}")

    cv2.namedWindow("Screw Tracker")
    cv2.setMouseCallback("Screw Tracker", pick_color)
    cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Controls", 400, 650)

    def nothing(a): pass

    cv2.createTrackbar("Lmin",         "Controls", args.Lmin, 0, nothing)
    cv2.createTrackbar("Lmax",         "Controls", args.Lmax, 255, nothing)
    cv2.createTrackbar("Amin",         "Controls", args.Amin, 139, nothing)
    cv2.createTrackbar("Amax",         "Controls", args.Amax, 251, nothing)
    cv2.createTrackbar("Bmin",         "Controls", args.Bmin, 126, nothing)
    cv2.createTrackbar("Bmax",         "Controls", args.Bmax, 146, nothing)
    cv2.createTrackbar("CannyLow",     "Controls",  30, 255, nothing)
    cv2.createTrackbar("CannyHigh",    "Controls",  90, 255, nothing)
    cv2.createTrackbar("ProcessNoise", "Controls",   3, 100, nothing)
    cv2.createTrackbar("MeasureNoise", "Controls", 100, 500, nothing)
    cv2.createTrackbar("AngleTol",     "Controls",  20,  45, nothing)

    paused = args.paused

    while True:
        L_min = cv2.getTrackbarPos("Lmin", "Controls")
        L_max = cv2.getTrackbarPos("Lmax", "Controls")
        A_min = cv2.getTrackbarPos("Amin", "Controls")
        A_max = cv2.getTrackbarPos("Amax", "Controls")
        B_min = cv2.getTrackbarPos("Bmin", "Controls")
        B_max = cv2.getTrackbarPos("Bmax", "Controls")
        canny_low     = cv2.getTrackbarPos("CannyLow",     "Controls")
        canny_high    = cv2.getTrackbarPos("CannyHigh",    "Controls")
        process_noise = cv2.getTrackbarPos("ProcessNoise", "Controls") * 0.01
        measure_noise = cv2.getTrackbarPos("MeasureNoise", "Controls") * 0.1
        angle_tol     = float(cv2.getTrackbarPos("AngleTol", "Controls"))

        L_min, L_max = min(L_min, L_max), max(L_min, L_max)
        A_min, A_max = min(A_min, A_max), max(A_min, A_max)
        B_min, B_max = min(B_min, B_max), max(B_min, B_max)

        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame = frame.copy()
            frame_lab  = cv2.cvtColor(last_frame, cv2.COLOR_BGR2Lab)

        display_frame = last_frame.copy()

        if roi_mask is not None:
            roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display_frame, roi_contours, -1, (100, 100, 100), 2)

        # ── Step 1: CIELab mask ────────────────────────────────
        lower_lab = np.array([L_min, A_min, B_min], dtype=np.uint8)
        upper_lab = np.array([L_max, A_max, B_max], dtype=np.uint8)
        mask_lab  = cv2.inRange(frame_lab, lower_lab, upper_lab)

        if roi_mask is not None:
            mask_lab = cv2.bitwise_and(mask_lab, roi_mask)

        # ── Step 2: Fill + convex hull mask ───────────────────
        kernel = np.ones((10, 10), np.uint8)
        mask_filled = cv2.morphologyEx(mask_lab, cv2.MORPH_CLOSE, kernel)
        h, w = mask_filled.shape
        temp = np.zeros((h+2, w+2), np.uint8)
        mask_nohole = mask_filled.copy()
        cv2.floodFill(mask_nohole, temp, (0, 0), 255)
        mask_filled = mask_filled | cv2.bitwise_not(mask_nohole)
        if roi_mask is not None:
            mask_filled = cv2.bitwise_and(mask_filled, roi_mask)

        # Build convex hull mask from largest contour
        hull_mask = np.zeros_like(mask_filled)
        contours_fill, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours_fill:
            largest = max(contours_fill, key=cv2.contourArea)
            hull    = cv2.convexHull(largest)
            cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

        # ── Step 3: Canny on greyscale masked by hull ─────────
        gray        = cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)
        gray_masked = cv2.bitwise_and(gray, gray, mask=hull_mask)
        edges       = cv2.Canny(gray_masked, canny_low, canny_high)

        if roi_mask is not None:
            edges = cv2.bitwise_and(edges, roi_mask)

        # ── Draw hull outline on display (magenta) ────────────
        if contours_fill:
            cv2.drawContours(display_frame, [hull], -1, (255, 0, 255), 1)

        # ── Draw Hough lines for debug (yellow) ───────────────
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=30)
        if lines is not None:
            for l in lines[:20]:
                rho, theta = l[0]
                a, b = math.cos(theta), math.sin(theta)
                x0, y0 = a * rho, b * rho
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                cv2.line(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)

        # ── Step 3: Find contour from LAB mask for hex fitting ─
        kernel = np.ones((10, 10), np.uint8)
        mask_filled = cv2.morphologyEx(mask_lab, cv2.MORPH_CLOSE, kernel)
        h, w = mask_filled.shape
        temp = np.zeros((h+2, w+2), np.uint8)
        mask_nohole = mask_filled.copy()
        cv2.floodFill(mask_nohole, temp, (0, 0), 255)
        mask_filled = mask_filled | cv2.bitwise_not(mask_nohole)
        if roi_mask is not None:
            mask_filled = cv2.bitwise_and(mask_filled, roi_mask)

        cv2.putText(display_frame,
                    f"L:[{L_min}-{L_max}] A:[{A_min}-{A_max}] B:[{B_min}-{B_max}]",
                    (10, display_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

        # ── Step 4: Get contour from filled mask ───────────────
        contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            if kalman_filters is not None:
                predicted_pts = []
                for kf in kalman_filters:
                    pred = kf.predict()
                    predicted_pts.append([int(pred[0]), int(pred[1])])
                hex_pts = np.array(predicted_pts, dtype=np.int32)
                for p in hex_pts:
                    cv2.circle(display_frame, tuple(p), 6, (0, 0, 255), -1)
                for i in range(6):
                    cv2.line(display_frame, tuple(hex_pts[i]),
                             tuple(hex_pts[(i+1) % 6]), (0, 0, 200), 1)
                cv2.putText(display_frame, "PREDICTING", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            combined = combine_images(display_frame, edges, mask_filled)
            cv2.imshow("Screw Tracker", combined)
            key = cv2.waitKey(10) & 0xFF
            if key == 27: break
            elif key in (ord('p'), ord('P')): paused = not paused
            elif key == ord('r'):
                kalman_filters = None; prev_edge_angles = None; print("Reset")
            continue

        screw_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(screw_contour) < 200:
            combined = combine_images(display_frame, edges, mask_filled)
            cv2.imshow("Screw Tracker", combined)
            cv2.waitKey(10)
            continue

        (cx_f, cy_f), radius = cv2.minEnclosingCircle(screw_contour)
        cx, cy = int(cx_f), int(cy_f)

        # ── Step 5: Fit hex using edge-based angles ────────────
        # Use the Canny edges contour tangents for angle detection
        edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fit_contour = max(edge_contours, key=cv2.contourArea) if edge_contours else screw_contour

        measured_hex_pts, base_angle = fit_hexagon_from_edges(
            fit_contour,
            center=(cx, cy),
            radius=radius,
            prev_base_angle=prev_edge_angles,
            angle_tolerance=angle_tol
        )

        if measured_hex_pts is None:
            combined = combine_images(display_frame, edges, mask_filled)
            cv2.imshow("Screw Tracker", combined)
            cv2.waitKey(10)
            continue

        prev_edge_angles = base_angle

        # Draw dominant edge directions (cyan)
        peaks = find_contour_edge_angles(fit_contour)
        for ang_deg, strength in peaks[:6]:
            rad_e = math.radians(ang_deg)
            ex = int(cx + 50 * math.cos(rad_e))
            ey = int(cy + 50 * math.sin(rad_e))
            cv2.line(display_frame, (cx, cy), (ex, ey), (255, 255, 0), 1)

        # Draw raw hex (green)
        for p in measured_hex_pts:
            cv2.circle(display_frame, tuple(p), 3, (0, 200, 0), -1)

        # ── Kalman filter ──────────────────────────────────────
        if kalman_filters is None:
            kalman_filters = initialize_kalman_filters(measured_hex_pts)
            print("Kalman filters initialised")

        for kf in kalman_filters:
            kf.processNoiseCov     = np.eye(4, dtype=np.float32) * process_noise
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise

        kalman_predictions = []
        for kf in kalman_filters:
            pred = kf.predict()
            kalman_predictions.append((pred[0][0], pred[1][0]))

        filtered_pts = []
        for i, kf in enumerate(kalman_filters):
            pred_pt = kalman_predictions[i]
            min_dist = float('inf')
            best_measure = measured_hex_pts[i % len(measured_hex_pts)]
            for m_pt in measured_hex_pts:
                dist = math.hypot(m_pt[0] - pred_pt[0], m_pt[1] - pred_pt[1])
                if dist < min_dist:
                    min_dist = dist
                    best_measure = m_pt
            measurement = np.array([[np.float32(best_measure[0])],
                                    [np.float32(best_measure[1])]])
            kf.correct(measurement)
            corrected = kf.statePost
            filtered_pts.append([int(corrected[0]), int(corrected[1])])

        hex_pts = np.array(filtered_pts, dtype=np.int32)
        cx = int(np.mean(hex_pts[:, 0]))
        cy = int(np.mean(hex_pts[:, 1]))

        # ── Angle from filtered pts ────────────────────────────
        dx = hex_pts[3][0] - hex_pts[0][0]
        dy = hex_pts[3][1] - hex_pts[0][1]
        angle_deg = (math.degrees(math.atan2(dy, dx)) + 360) % 360

        if prev_angle is not None:
            diff = (angle_deg - prev_angle + 180) % 360 - 180
            if abs(diff) > 90:
                angle_deg = (angle_deg + 180) % 360
        prev_angle = angle_deg

        alpha = 0.15
        if smooth_angle is None:
            smooth_angle = angle_deg
        else:
            diff = (angle_deg - smooth_angle + 180) % 360 - 180
            smooth_angle = (smooth_angle + alpha * diff) % 360

        # ── Draw filtered hexagon ──────────────────────────────
        for p in hex_pts:
            cv2.circle(display_frame, tuple(p), 4, (0, 0, 200), -1)
        for i in range(6):
            cv2.line(display_frame, tuple(hex_pts[i]), tuple(hex_pts[(i+1) % 6]),
                     (200, 200, 200), 1)

        rad = math.radians(smooth_angle)
        x2 = int(cx + 60 * math.cos(rad))
        y2 = int(cy + 60 * math.sin(rad))
        cv2.circle(display_frame, (cx, cy), 3, (0, 0, 0), -1)
        cv2.line(display_frame, (cx, cy), (x2, y2), (0, 0, 255), 2)
        cv2.putText(display_frame, f"Hex Angle: {smooth_angle:.2f}",
                    (cx - 50, cy - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Base: {base_angle:.1f} deg",
                    (cx - 50, cy - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
        cv2.putText(display_frame, "TRACKING", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ── Show edges window separately ───────────────────────
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cv2.putText(edges_bgr, f"Canny [{canny_low}-{canny_high}]",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Canny Edges", edges_bgr)

        combined = combine_images(display_frame, edges, mask_filled,
                                  label1="Canny Edges", label2="LAB Filled")
        cv2.imshow("Screw Tracker", combined)

        key = cv2.waitKey(10) & 0xFF
        if key == 27: break
        elif key in (ord('p'), ord('P')): paused = not paused
        elif key == ord('r'):
            kalman_filters = None; prev_edge_angles = None; print("Kalman reset")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
