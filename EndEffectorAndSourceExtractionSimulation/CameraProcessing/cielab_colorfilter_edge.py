import cv2
import numpy as np
import argparse
import sys
import math
import os
import json
import datetime

# ======================================================
#               DEFAULT SETTINGS
# ======================================================
DEFAULT_VIDEO       = "..\\Camera_Data\\2026-03-25-162945-VisionExperiment.mp4" ##2026-03-26-154256-SourceExtraction.mp4" 
DEFAULT_MASK        = "..\\Camera_Data\\2026-03-25-162945-VisionExperiment_mask.png"
DEFAULT_START_TIME  = 5.0
DEFAULT_END_TIME    = 500  # ← add this

# ── Load Joint 6 ground truth ────────────────────────────────────
_GT_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..\\jsonData\\data\\FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")
_gt_times  = np.array([], dtype=np.float64)
_gt_j6_deg = np.array([], dtype=np.float64)
_GT_OFFSET_DEG = -30.0   # GT starts 30° offset from tracker

DEFAULT_LMIN        = 0
DEFAULT_LMAX        = 255
DEFAULT_AMIN        = 135
DEFAULT_AMAX        = 255
DEFAULT_BMIN        = 131
DEFAULT_BMAX        = 255

DEFAULT_CANNY_LOW   = 30
DEFAULT_CANNY_HIGH  = 90
DEFAULT_ANGLE_TOL   = 6
DEFAULT_PROCESS_NOISE = 1
DEFAULT_MEASURE_NOISE = 300

# Global variables for smoothing
prev_angle    = None
smooth_angle  = 0.01
kalman_filters = None
prev_edge_angles = None
smooth_cx        = None
smooth_cy        = None
smooth_radius    = None



def create_kalman_filter():
    """Create a Kalman filter for 2D point tracking with velocity"""
    kf = cv2.KalmanFilter(4, 2)  # 4 state variables (x, y, vx, vy), 2 measurements (x, y)
    
    # State transition matrix (constant velocity model)
    dt = 1.0  # Time step (1 frame)
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1]
    ], dtype=np.float32)
    
    # Measurement matrix (we only measure x, y)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    
    # Initial noise — will be overridden each frame by run_kalman trackbar values
    kf.processNoiseCov     = np.eye(4, dtype=np.float32) * DEFAULT_PROCESS_NOISE * 0.01
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * DEFAULT_MEASURE_NOISE * 0.1

    # ── Initial error covariance — large = uncertain at start ──
    # Position uncertainty: ~100px²,  velocity uncertainty: ~10 (px/frame)²
    kf.errorCovPost = np.diag([100.0, 100.0, 10.0, 10.0]).astype(np.float32)
    kf.errorCovPre  = np.diag([100.0, 100.0, 10.0, 10.0]).astype(np.float32)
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
    peaks = find_contour_edge_angles(contour)
    if len(peaks) < 2:
        return None

    best_angle = None
    best_score = -1

    for i in range(len(peaks)):
        for j in range(i + 1, min(len(peaks), 12)):
            a1, s1 = peaks[i]
            a2, s2 = peaks[j]

            diff = abs(a1 - a2) % 180
            diff = min(diff, 180 - diff)

            for target in [60.0, 120.0]:
                if abs(diff - target) < angle_tolerance:
                    score = s1 + s2

                    # ── FIX: keep full angle, don't % 60 ──────
                    candidate = a1  # keep in [0, 180)

                    # Boost score if consistent with previous angle
                    if prev_base_angle is not None:
                        pdiff = abs((candidate - prev_base_angle + 90) % 180 - 90)
                        if pdiff < angle_tolerance:
                            score *= 1.5

                    if score > best_score:
                        best_score = score
                        best_angle = candidate

    return best_angle


def fit_hexagon_from_edges(contour, center, radius,
                            prev_base_angle=None, angle_tolerance=20.0):
    base_angle = find_hex_base_angle(contour, prev_base_angle, angle_tolerance)

    if base_angle is None:
        if prev_base_angle is not None:
            base_angle = prev_base_angle   # ── FIX: don't % 60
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


# ======================================================
#               PIPELINE FUNCTIONS
# ======================================================

def build_lab_mask(frame_lab, L_min, L_max, A_min, A_max, B_min, B_max, roi_mask=None):
    """Step 1 - CIELab colour filter."""
    lower = np.array([L_min, A_min, B_min], dtype=np.uint8)
    upper = np.array([L_max, A_max, B_max], dtype=np.uint8)
    mask  = cv2.inRange(frame_lab, lower, upper)
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)
    return mask


def build_hull_mask(mask_lab, roi_mask=None):
    """Step 2 - Morphological close, hole-fill, convex hull.
    Returns (mask_filled, hull_mask, hull_contour_dense, hull_poly)."""
    kernel      = np.ones((10, 10), np.uint8)
    mask_filled = cv2.morphologyEx(mask_lab, cv2.MORPH_CLOSE, kernel)

    h, w    = mask_filled.shape
    temp    = np.zeros((h + 2, w + 2), np.uint8)
    no_hole = mask_filled.copy()
    cv2.floodFill(no_hole, temp, (0, 0), 255)
    mask_filled = mask_filled | cv2.bitwise_not(no_hole)
    if roi_mask is not None:
        mask_filled = cv2.bitwise_and(mask_filled, roi_mask)

    hull_mask          = np.zeros_like(mask_filled)
    hull_poly          = None
    hull_contour_dense = None

    contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest   = max(contours, key=cv2.contourArea)
        hull_poly = cv2.convexHull(largest)
        cv2.drawContours(hull_mask, [hull_poly], -1, 255, thickness=cv2.FILLED)
        dense, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if dense:
            hull_contour_dense = max(dense, key=cv2.contourArea)

    return mask_filled, hull_mask, hull_contour_dense, hull_poly


def build_canny_edges(frame, hull_mask, canny_low, canny_high, roi_mask=None):
    """Step 3 - Canny edge detection on the hull mask boundary (not the raw frame).
    This ensures edges come from the CIELab-derived hex outline, not internal texture."""
    # Run Canny directly on the hull mask — edges will be exactly the hull boundary
    edges = cv2.Canny(hull_mask, canny_low, canny_high)
    if roi_mask is not None:
        edges = cv2.bitwise_and(edges, roi_mask)
    return edges


def get_main_contour(mask_filled):
    """Step 4 - Extract largest contour. Returns contour or None if too small."""
    contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 200:
        return None
    return best



def find_60deg_edge_pairs(edges, prev_angle=None, angle_tol=15.0):
    """
    Run Hough lines on Canny edges, find pairs of lines exactly 60° apart.
    Returns (base_angle, rho1, theta1, rho2, theta2) of best pair or None.
    """
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=15)
    if lines is None or len(lines) < 2:
        return None

    # Convert to degrees in [0, 180)
    line_data = [(l[0][0], math.degrees(l[0][1]) % 180) for l in lines]

    best        = None
    best_score  = -1

    for i in range(len(line_data)):
        for j in range(i + 1, min(len(line_data), 30)):
            rho1, a1 = line_data[i]
            rho2, a2 = line_data[j]

            diff = abs(a1 - a2) % 180
            diff = min(diff, 180 - diff)

            # Look for pairs ~60° apart (one pair of hex faces)
            if abs(diff - 60.0) < angle_tol:
                score = 1.0

                # Boost if consistent with previous angle
                if prev_angle is not None:
                    candidate = a1 % 60
                    pdiff = abs((candidate - prev_angle % 60 + 30) % 60 - 30)
                    if pdiff < angle_tol:
                        score *= 2.0

                if score > best_score:
                    best_score = score
                    best       = (a1, rho1, math.radians(a1), rho2, math.radians(a2))

    return best


def intersect_lines(rho1, theta1, rho2, theta2):
    """Find intersection point of two Hough lines."""
    A = np.array([
        [math.cos(theta1), math.sin(theta1)],
        [math.cos(theta2), math.sin(theta2)]
    ])
    b = np.array([rho1, rho2])
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det) < 1e-6:
        return None
    x = (b[0] * A[1, 1] - b[1] * A[0, 1]) / det
    y = (A[0, 0] * b[1] - A[1, 0] * b[0]) / det
    return int(x), int(y)


def run_kalman(kalman_filters, measured_hex_pts, process_noise, measure_noise):
    """Step 6 - Predict + correct Kalman filters. Each measured point is assigned once."""
    if kalman_filters is None:
        kalman_filters = initialize_kalman_filters(measured_hex_pts)
        print("Kalman filters initialised")

    for kf in kalman_filters:
        # Position states (x,y) are tightly constrained — velocity states looser
        q = process_noise * 0.01
        kf.processNoiseCov = np.diag([q, q, q * 10, q * 10]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise * 0.1

    # Predict all filters
    predictions = []
    for kf in kalman_filters:
        pred = kf.predict()
        predictions.append((float(pred[0][0]), float(pred[1][0])))

    MAX_ASSIGN_DIST = 60.0
    available   = list(range(len(measured_hex_pts)))
    assignments = {}

    for fi, pred_pt in enumerate(predictions):
        if not available:
            break
        best_idx  = min(available,
                        key=lambda mi: math.hypot(measured_hex_pts[mi][0] - pred_pt[0],
                                                   measured_hex_pts[mi][1] - pred_pt[1]))
        best_dist = math.hypot(measured_hex_pts[best_idx][0] - pred_pt[0],
                               measured_hex_pts[best_idx][1] - pred_pt[1])
        if best_dist < MAX_ASSIGN_DIST:
            assignments[fi] = best_idx
            available.remove(best_idx)

    filtered_pts = []
    for fi, kf in enumerate(kalman_filters):
        if fi in assignments:
            m = measured_hex_pts[assignments[fi]]
            kf.correct(np.array([[np.float32(m[0])],
                                  [np.float32(m[1])]], dtype=np.float32))
        else:
            # ── Damp velocity so unassigned filters don't drift ──
            kf.statePost[2] *= 0.0   # vx → 0
            kf.statePost[3] *= 0.0   # vy → 0

        c = kf.statePost
        filtered_pts.append([float(c[0][0]), float(c[1][0])])

    return kalman_filters, filtered_pts


def compute_angle(base_angle, prev_angle, smooth_angle, alpha=0.15):
    """Step 7 - Compute and smooth hex angle.
    Hex has 60° symmetry so normalise to [0, 60) and unwrap within that."""
    # Fold into [0, 60) — all rotationally equivalent hex poses
    angle_deg = base_angle % 60

    if prev_angle is not None:
        diff = (angle_deg - prev_angle + 30) % 60 - 30   # unwrap within ±30°
        angle_deg = prev_angle + diff

    if smooth_angle is None:
        smooth_angle = angle_deg
    else:
        diff = (angle_deg - smooth_angle + 30) % 60 - 30
        smooth_angle = smooth_angle + alpha * diff

    return angle_deg, smooth_angle


def estimate_hex_from_line(rho, theta, cx, cy):
    inradius = abs(rho - cx * math.cos(theta) - cy * math.sin(theta))
    if inradius < 1.0:
        return None
    return inradius / math.cos(math.radians(30))


def fit_hex(hull_contour_dense, screw_contour, cx, cy, radius,
            edges, prev_edge_angles, angle_tol):
    global smooth_cx, smooth_cy, smooth_radius

    fit_contour = hull_contour_dense if hull_contour_dense is not None else screw_contour

    # ── Centre: only update from contour centroid if enough of the hex is visible ──
    M = cv2.moments(fit_contour)
    if M["m00"] > 0:
        raw_cx = int(M["m10"] / M["m00"])
        raw_cy = int(M["m01"] / M["m00"])

        # Measure how "full" the contour is vs expected circle — if partial, trust
        # the smoothed centre more (lower alpha)
        area   = cv2.contourArea(fit_contour)
        exp_area = math.pi * radius ** 2 if radius > 0 else 1.0
        fill_ratio = min(area / exp_area, 1.0) if exp_area > 0 else 1.0
        # fill_ratio ~1 → full hex visible → trust new centroid
        # fill_ratio <0.6 → partial → stick to smoothed centre
        alpha_pos = 0.3 * fill_ratio

        if smooth_cx is None:
            smooth_cx, smooth_cy = float(raw_cx), float(raw_cy)
        else:
            smooth_cx = smooth_cx + alpha_pos * (raw_cx - smooth_cx)
            smooth_cy = smooth_cy + alpha_pos * (raw_cy - smooth_cy)

    cx, cy = int(smooth_cx) if smooth_cx is not None else cx, \
             int(smooth_cy) if smooth_cy is not None else cy

    hough_result  = None
    base_angle_deg = prev_edge_angles if prev_edge_angles is not None else 0.0

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=15)

    if lines is not None and len(lines) >= 1:
        line_data = [(l[0][0], l[0][1], math.degrees(l[0][1]) % 180) for l in lines]

        # ── Find best 60° pair ────────────────────────────────
        best_pair  = None
        best_score = -1

        for i in range(len(line_data)):
            for j in range(i + 1, min(len(line_data), 30)):
                rho1, theta1, a1 = line_data[i]
                rho2, theta2, a2 = line_data[j]

                diff = abs(a1 - a2) % 180
                diff = min(diff, 180 - diff)

                if abs(diff - 60.0) < angle_tol:
                    score = 1.0
                    if prev_edge_angles is not None:
                        candidate = a1 % 60
                        pdiff = abs((candidate - prev_edge_angles % 60 + 30) % 60 - 30)
                        if pdiff < angle_tol:
                            score *= 2.0
                    if score > best_score:
                        best_score = score
                        best_pair  = (a1, rho1, theta1, rho2, theta2)

        if best_pair is not None:
            base_angle_deg, rho1, theta1, rho2, theta2 = best_pair
            hough_result = best_pair

            # Estimate R from lines using smoothed centre
            R1 = estimate_hex_from_line(rho1, theta1, cx, cy)
            R2 = estimate_hex_from_line(rho2, theta2, cx, cy)
            estimates = [r for r in [R1, R2] if r is not None and 10 < r < max(edges.shape)]
            if estimates:
                radius = float(np.mean(estimates))

            base_angle_deg = (base_angle_deg - 30.0) % 60.0

        else:
            # Single strongest line
            rho1, theta1, a1 = line_data[0]
            hough_result = (a1, rho1, theta1, rho1, theta1)
            base_angle_deg = a1 % 60.0
            R1 = estimate_hex_from_line(rho1, theta1, cx, cy)
            if R1 is not None and 10 < R1 < max(edges.shape):
                radius = R1

    else:
        # Hull fallback
        hull = cv2.convexHull(fit_contour)
        pts  = hull.reshape(-1, 2)
        max_dist, p1, p2 = 0, pts[0], pts[0]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = np.linalg.norm(pts[i].astype(float) - pts[j].astype(float))
                if d > max_dist:
                    max_dist, p1, p2 = d, pts[i], pts[j]
        dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        base_angle_deg = math.degrees(math.atan2(dy, dx)) % 60.0
        radius = max_dist / 2.0

    # ── Smooth radius ──────────────────────────────────────────
    alpha_r = 0.2
    if smooth_radius is None:
        smooth_radius = float(radius)
    else:
        smooth_radius = smooth_radius + alpha_r * (radius - smooth_radius)
    radius = smooth_radius

    # ── Unwrap angle ───────────────────────────────────────────
    if prev_edge_angles is not None:
        diff = (base_angle_deg - prev_edge_angles + 30) % 60 - 30
        base_angle_deg = prev_edge_angles + diff

    # ── Build vertices ─────────────────────────────────────────
    hex_pts = []
    for k in range(6):
        ang = math.radians(base_angle_deg + k * 60.0)
        hex_pts.append([int(cx + radius * math.cos(ang)),
                        int(cy + radius * math.sin(ang))])

    return np.array(hex_pts, dtype=np.int32), base_angle_deg, fit_contour, hough_result



try:
    with open(_GT_JSON_PATH, "r") as _f:
        _gt_data = json.load(_f)
    _times, _j6_rad = [], []
    for entry in _gt_data:
        jp = entry.get("JointPositions", {})
        if jp.get("code") == 200 and jp.get("value"):
            _times.append(entry["TimeSeconds"])
            _j6_rad.append(jp["value"][5])
    _gt_times  = np.array(_times,  dtype=np.float64)
    _j6_rad    = np.unwrap(np.array(_j6_rad, dtype=np.float64))
    _gt_j6_deg = np.degrees(_j6_rad)
    _gt_j6_deg = _gt_j6_deg - _gt_j6_deg[0]   # start at 0
    print(f"✓ Loaded {len(_gt_times)} Joint-6 GT samples")
except Exception as e:
    print(f"⚠ Could not load GT JSON: {e}")

def get_gt_angle(t_sec):
    if len(_gt_times) == 0 or t_sec < _gt_times[0] or t_sec > _gt_times[-1]:
        return None
    return float(np.interp(t_sec, _gt_times, _gt_j6_deg))

def draw_results(display_frame, hex_pts, cx, cy,
                 smooth_angle, base_angle, fit_contour, edges, canny_low, canny_high,
                 hough_result=None, gt_angle=None):
    """Draw hexagon, angle arrow, edge directions and labels."""
    peaks = find_contour_edge_angles(fit_contour)
    for ang_deg, _ in peaks[:6]:
        rad_e = math.radians(ang_deg)
        cv2.line(display_frame, (cx, cy),
                 (int(cx + 50 * math.cos(rad_e)), int(cy + 50 * math.sin(rad_e))),
                 (255, 255, 0), 1)

    for p in hex_pts:
        cv2.circle(display_frame, tuple(p), 4, (0, 0, 200), -1)
    for i in range(6):
        cv2.line(display_frame, tuple(hex_pts[i]),
                 tuple(hex_pts[(i + 1) % 6]), (200, 200, 200), 1)

    # ── Tracker arrow (red) ──────────────────────────────────
    rad = math.radians(smooth_angle)
    cv2.circle(display_frame, (cx, cy), 3, (0, 0, 0), -1)
    cv2.line(display_frame, (cx, cy),
             (int(cx + 60 * math.cos(rad)), int(cy + 60 * math.sin(rad))),
             (0, 0, 255), 2)

    # ── GT arrow (green) — continuous, only offset applied ────
    if gt_angle is not None:
        gt_display = gt_angle + _GT_OFFSET_DEG        # continuous, no folding
        rad_gt = math.radians(gt_display)
        cv2.arrowedLine(display_frame, (cx, cy),
                        (int(cx + 70 * math.cos(rad_gt)),
                         int(cy + 70 * math.sin(rad_gt))),
                        (0, 220, 0), 2, tipLength=0.25)

        # ── Error: both signals are continuous — simple subtraction ──
        err = smooth_angle - gt_display
        cv2.putText(display_frame,
                    f"GT: {gt_display:.1f} deg  Err: {err:+.1f}",
                    (10, display_frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)

    cv2.putText(display_frame, f"Hex Angle: {smooth_angle:.2f}",
                (cx - 50, cy - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(display_frame, "TRACKING", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ── Draw Hough lines on Canny edge image ──────────────
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    h, w = edges_bgr.shape[:2]

    if hough_result is not None:
        # Draw the two matched 60°-pair lines in cyan and yellow
        _, rho1, theta1, rho2, theta2 = hough_result
        for rho, theta, color in [(rho1, theta1, (0, 255, 255)),
                                   (rho2, theta2, (0, 255, 0))]:
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            x0 = cos_t * rho
            y0 = sin_t * rho
            pt1 = (int(x0 + 1000 * (-sin_t)), int(y0 + 1000 * cos_t))
            pt2 = (int(x0 - 1000 * (-sin_t)), int(y0 - 1000 * cos_t))
            cv2.line(edges_bgr, pt1, pt2, color, 1)

        # Draw intersection point
        pt = intersect_lines(rho1, theta1, rho2, theta2)
        if pt is not None and 0 < pt[0] < w and 0 < pt[1] < h:
            cv2.circle(edges_bgr, pt, 5, (0, 0, 255), -1)
            cv2.putText(edges_bgr, "intersection", (pt[0] + 6, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    else:
        cv2.putText(edges_bgr, "No 60deg pair (fallback)", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1)

    cv2.putText(edges_bgr, f"Canny [{canny_low}-{canny_high}]",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Canny Edges", edges_bgr)


def handle_keys(paused):
    """Read keyboard input. Returns (paused, should_break, should_reset)."""
    global kalman_filters, prev_edge_angles
    key = cv2.waitKey(10) & 0xFF
    if key == 27:
        return paused, True, False
    elif key in (ord('p'), ord('P')):
        return not paused, False, False
    elif key == ord('r'):
        kalman_filters   = None
        prev_edge_angles = None
        print("Reset")
        return paused, False, True
    return paused, False, False


def keep_largest_blob(mask):
    """Remove all blobs except the largest connected component."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
    return clean


# ...existing code... (main)

def main():
    global prev_angle, smooth_angle, kalman_filters, prev_edge_angles

    parser = argparse.ArgumentParser(description="LAB + Edge-based hex tracker")
    parser.add_argument("--video",     type=str,   default=DEFAULT_VIDEO)
    parser.add_argument("--paused",    action="store_true")
    parser.add_argument("--mask",      type=str,   default=DEFAULT_MASK)
    parser.add_argument("--startTime", type=float, default=DEFAULT_START_TIME)
    parser.add_argument("--endTime",   type=float, default=DEFAULT_END_TIME)   # ← add this
    parser.add_argument("--Lmin",      type=int,   default=DEFAULT_LMIN)
    parser.add_argument("--Lmax",      type=int,   default=DEFAULT_LMAX)
    parser.add_argument("--Amin",      type=int,   default=DEFAULT_AMIN)
    parser.add_argument("--Amax",      type=int,   default=DEFAULT_AMAX)
    parser.add_argument("--Bmin",      type=int,   default=DEFAULT_BMIN)
    parser.add_argument("--Bmax",      type=int,   default=DEFAULT_BMAX)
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

    #              name              window      initial value   maximum   callback
    cv2.createTrackbar("Lmin",         "Controls", DEFAULT_LMIN,          255, nothing)
    cv2.createTrackbar("Lmax",         "Controls", DEFAULT_LMAX,          255, nothing)
    cv2.createTrackbar("Amin",         "Controls", DEFAULT_AMIN,          255, nothing)
    cv2.createTrackbar("Amax",         "Controls", DEFAULT_AMAX,          255, nothing)
    cv2.createTrackbar("Bmin",         "Controls", DEFAULT_BMIN,          255, nothing)
    cv2.createTrackbar("Bmax",         "Controls", DEFAULT_BMAX,          255, nothing)
    cv2.createTrackbar("CannyLow",     "Controls", DEFAULT_CANNY_LOW,     255, nothing)
    cv2.createTrackbar("CannyHigh",    "Controls", DEFAULT_CANNY_HIGH,    255, nothing)
    cv2.createTrackbar("ProcessNoise", "Controls", DEFAULT_PROCESS_NOISE, 100, nothing)
    cv2.createTrackbar("MeasureNoise", "Controls", DEFAULT_MEASURE_NOISE, 500, nothing)
    cv2.createTrackbar("AngleTol",     "Controls", DEFAULT_ANGLE_TOL,      45, nothing)

    paused = args.paused

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    end_frame = int(args.endTime * fps)   # ← add this
    frame_idx = int(0)   # start after seek

    # ── Results storage ────────────────────────────────────────
    results        = []
    timestamp_str  = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_json    = os.path.join(script_dir, f"hex_tracking_{timestamp_str}.json")
    output_video   = os.path.join(script_dir, f"hex_tracking_{timestamp_str}.mp4")

    # ── Video writer — initialised on first frame so we know the size ──
    video_writer = None

    while True:
        # ── Stop at end time ───────────────────────────────────
        if frame_idx >= end_frame:
            print(f"✓ Reached end time {args.endTime}s (frame {end_frame})")
            break

        # ── Read trackbars ─────────────────────────────────────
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
            rc, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display_frame, rc, -1, (100, 100, 100), 2)

        # ── Pipeline ───────────────────────────────────────────
        mask_lab = build_lab_mask(frame_lab, L_min, L_max,
                                   A_min, A_max, B_min, B_max, roi_mask)

        mask_lab = keep_largest_blob(mask_lab)   # ← remove noise blobs

        mask_filled, hull_mask, hull_contour_dense, hull_poly = \
            build_hull_mask(mask_lab, roi_mask)

        edges = build_canny_edges(last_frame, hull_mask, canny_low, canny_high, roi_mask)

        if hull_poly is not None:
            cv2.drawContours(display_frame, [hull_poly], -1, (255, 0, 255), 1)

        cv2.putText(display_frame,
                    f"L:[{L_min}-{L_max}] A:[{A_min}-{A_max}] B:[{B_min}-{B_max}]",
                    (10, display_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

        screw_contour = get_main_contour(mask_filled)

        if screw_contour is None:
            cv2.putText(display_frame, "NO CONTOUR", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            combined = combine_images(display_frame, edges, mask_filled)
            cv2.imshow("Screw Tracker", combined)
            paused, do_break, _ = handle_keys(paused)
            if do_break: break
            continue

        (cx_f, cy_f), radius = cv2.minEnclosingCircle(screw_contour)
        cx, cy = int(cx_f), int(cy_f)

        measured_hex_pts, base_angle, fit_contour, hough_result = fit_hex(
            hull_contour_dense, screw_contour,
            cx, cy, radius,
            edges,
            prev_edge_angles, angle_tol
        )

        if measured_hex_pts is None:
            cv2.putText(display_frame, "NO DETECTION", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            combined = combine_images(display_frame, edges, mask_filled)
            cv2.imshow("Screw Tracker", combined)
            paused, do_break, _ = handle_keys(paused)
            if do_break: break
            continue

        prev_edge_angles = base_angle

        kalman_filters, filtered_pts = run_kalman(
            kalman_filters, measured_hex_pts, process_noise, measure_noise
        )

        # ── Use smoothed centre ────────────────────────────────
        if smooth_cx is not None and smooth_cy is not None:
            cx, cy = int(smooth_cx), int(smooth_cy)

        # ── Fit a rigid regular hexagon to the Kalman points ──
        # Compute angle from each Kalman point to centre, unwrap within 60°
        raw_angles = []
        for pt in filtered_pts:
            dx = pt[0] - cx
            dy = pt[1] - cy
            a  = math.degrees(math.atan2(dy, dx))
            raw_angles.append(a)

        # Fold all 6 angles into the same 60° sector as the first one
        ref = raw_angles[0] % 60.0
        folded = []
        for a in raw_angles:
            af = a % 60.0
            diff = (af - ref + 30) % 60 - 30
            folded.append(ref + diff)
        base_angle = float(np.mean(folded))

        # Rebuild all 6 points as a perfect regular hexagon
        hex_pts = np.array([
            [int(cx + smooth_radius * math.cos(math.radians(base_angle + k * 60.0))),
             int(cy + smooth_radius * math.sin(math.radians(base_angle + k * 60.0)))]
            for k in range(6)
        ], dtype=np.int32)

        angle_deg, smooth_angle = compute_angle(base_angle, prev_angle, smooth_angle)
        prev_angle = angle_deg

        t_sec    = frame_idx / fps
        gt_angle = get_gt_angle(t_sec)

        draw_results(display_frame, hex_pts, cx, cy,
                     smooth_angle, base_angle, fit_contour,
                     edges, canny_low, canny_high,
                     hough_result=hough_result,
                     gt_angle=gt_angle)

        # ── Store frame result ─────────────────────────────────
        gt_display = (gt_angle + _GT_OFFSET_DEG) if gt_angle is not None else None
        results.append({
            "frame":          frame_idx,
            "time_sec":       round(t_sec, 4),
            "tracked_angle":  round(float(smooth_angle), 4),
            "base_angle":     round(float(base_angle),   4),
            "gt_angle":       round(gt_display, 4) if gt_display is not None else None,
            "error":          round(float(smooth_angle) - gt_display, 4) if gt_display is not None else None,
            "cx":             cx,
            "cy":             cy,
            "radius":         round(float(smooth_radius), 2) if smooth_radius is not None else None,
            "hex_pts":        hex_pts.tolist(),
        })

        frame_idx += 1

        combined = combine_images(display_frame, edges, mask_filled,
                                  label1="Canny Edges", label2="LAB Filled")

        # ── Initialise writer on first frame ───────────────────
        if video_writer is None:
            h_out, w_out = combined.shape[:2]
            fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(output_video, fourcc, fps, (w_out, h_out))
            print(f"Recording to {output_video}  ({w_out}x{h_out} @ {fps:.1f}fps)")

        video_writer.write(combined)

        cv2.imshow("Screw Tracker", combined)

        paused, do_break, _ = handle_keys(paused)
        if do_break:
            break

    # ── Save results on exit ───────────────────────────────────
    if video_writer is not None:
        video_writer.release()
        print(f"✓ Video saved to {output_video}")

    output = {
        "video":     args.video,
        "fps":       fps,
        "gt_offset": _GT_OFFSET_DEG,
        "settings": {
            "Lmin": L_min, "Lmax": L_max,
            "Amin": A_min, "Amax": A_max,
            "Bmin": B_min, "Bmax": B_max,
            "canny_low":     canny_low,
            "canny_high":    canny_high,
            "process_noise": process_noise,
            "measure_noise": measure_noise,
            "angle_tol":     angle_tol,
        },
        "frames": results,
    }
    with open(output_json, "w") as f:
        json.dump(output, f, indent=2)
    print(f"✓ Results saved to {output_json}  ({len(results)} frames)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
