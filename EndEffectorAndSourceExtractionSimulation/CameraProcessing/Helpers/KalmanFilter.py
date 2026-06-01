import cv2
import numpy as np
import math


def create_kalman_filter():
    kf = cv2.KalmanFilter(4, 2)
    dt = 1.0
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1]
    ], dtype=np.float32)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.003
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 30.0
    kf.errorCovPost        = np.eye(4, dtype=np.float32)
    return kf


def initialize_kalman_filters(hex_pts):
    filters = []
    for pt in hex_pts:
        kf = create_kalman_filter()
        kf.statePre  = np.array([[pt[0]], [pt[1]], [0], [0]], dtype=np.float32)
        kf.statePost = np.array([[pt[0]], [pt[1]], [0], [0]], dtype=np.float32)
        filters.append(kf)
    return filters


def run_kalman(kalman_filters, measured_hex_pts, process_noise, measure_noise):
    if kalman_filters is None:
        kalman_filters = initialize_kalman_filters(measured_hex_pts)
        print("Kalman filters initialised")

    for kf in kalman_filters:
        kf.processNoiseCov     = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise

    filtered_pts = []
    for kf in kalman_filters:
        pred    = kf.predict()
        pred_pt = (pred[0][0], pred[1][0])
        best_m  = min(measured_hex_pts,
                      key=lambda m: math.hypot(m[0] - pred_pt[0], m[1] - pred_pt[1]))
        kf.correct(np.array([[np.float32(best_m[0])],
                              [np.float32(best_m[1])]], dtype=np.float32))
        c = kf.statePost
        filtered_pts.append([int(c[0]), int(c[1])])

    return kalman_filters, filtered_pts


# ======================================================
#          HEX TRACKING FROM 60° LINE PAIRS
# ======================================================

def _line_angle(x1, y1, x2, y2):
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180


def _line_length(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def _line_midpoint(x1, y1, x2, y2):
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def intersect_lines(x1, y1, x2, y2, x3, y3, x4, y4):
    """Intersection of two lines extended to infinity. Returns (x,y) or None."""
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def estimate_hex_from_60deg_pairs(line_list, cx, cy, hull_radius, angle_tol=10.0):
    """
    For every pair of lines ~60° apart:
      - Intersect them → raw corner candidate
      - Average the two line lengths → edge length estimate
      - Edge length of a regular hex = radius → refine radius estimate

    Returns (base_angle, radius, corner_candidates) where corner_candidates
    are intersection points filtered to be near the hull boundary.
    """
    corner_candidates = []
    radius_estimates  = []
    angle_estimates   = []

    for i in range(len(line_list)):
        for j in range(i + 1, len(line_list)):
            a1   = _line_angle(*line_list[i])
            a2   = _line_angle(*line_list[j])
            diff = abs(a1 - a2) % 180
            diff = min(diff, 180 - diff)

            if abs(diff - 60.0) > angle_tol:
                continue

            # ── Intersection = hex corner candidate ────────
            pt = intersect_lines(*line_list[i], *line_list[j])
            if pt is None:
                continue

            px, py = pt

            # Filter: must be near the hull boundary
            dist_from_center = math.hypot(px - cx, py - cy)
            if abs(dist_from_center - hull_radius) > hull_radius * 0.4:
                continue

            corner_candidates.append([int(px), int(py)])

            # ── Estimate radius from edge lengths ──────────
            # For a regular hex: edge length == circumradius
            l1 = _line_length(*line_list[i])
            l2 = _line_length(*line_list[j])
            r_estimate = (l1 + l2) / 2.0
            radius_estimates.append(r_estimate)

            # ── Estimate base angle from corner angle ──────
            ang_to_corner = math.degrees(math.atan2(py - cy, px - cx)) % 360
            angle_estimates.append(ang_to_corner)

    # Best radius = median of estimates (robust to outliers)
    if radius_estimates:
        radius = float(np.median(radius_estimates))
    else:
        radius = hull_radius

    # Best base angle = circular median
    if angle_estimates:
        # Fold all angles to [0, 60) — hex has 60° symmetry
        folded = [a % 60 for a in angle_estimates]
        base_angle = float(np.median(folded))
    else:
        base_angle = 0.0

    return base_angle, radius, corner_candidates


def build_hex_vertices(cx, cy, radius, base_angle_deg):
    """
    Build 6 evenly-spaced hex vertices at base_angle + k*60°.
    Returns list of 6 [x, y] points.
    """
    pts = []
    for k in range(6):
        ang = math.radians(base_angle_deg + k * 60.0)
        pts.append([int(cx + radius * math.cos(ang)),
                    int(cy + radius * math.sin(ang))])
    return pts


def _unwrap_angle(angle_deg, prev_angle, period=60.0):
    """Unwrap angle within hex symmetry period."""
    if prev_angle is None:
        return angle_deg
    diff = (angle_deg - prev_angle + period / 2) % period - period / 2
    return prev_angle + diff


def update_hex_tracker(kalman_filters, cx, cy, hull_radius, line_list,
                        prev_angle, smooth_angle,
                        angle_tol=10.0,
                        process_noise=0.003, measure_noise=30.0, alpha=0.15):
    """
    Full hex tracking step:
      1. Find 60° line pairs → estimate radius + base angle + corner candidates
      2. Build 6 ideal vertices from center + radius + angle
      3. Kalman filter each vertex individually
      4. Smooth angle

    Returns (kalman_filters, filtered_pts, prev_angle, smooth_angle,
             corner_candidates, base_angle, radius).
    """
    base_angle, radius, corner_candidates = estimate_hex_from_60deg_pairs(
        line_list, cx, cy, hull_radius, angle_tol)

    # ── Build 6 ideal vertices ─────────────────────────────
    measured_pts = build_hex_vertices(cx, cy, radius, base_angle)

    # ── Init or update Kalman filters ─────────────────────
    if kalman_filters is None:
        kalman_filters = initialize_kalman_filters(measured_pts)
        print(f"Kalman filters initialised — radius={radius:.1f} base={base_angle:.1f}°")

    for kf in kalman_filters:
        kf.processNoiseCov     = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise

    filtered_pts = []
    for i, kf in enumerate(kalman_filters):
        pred     = kf.predict()
        measured = np.array([[np.float32(measured_pts[i][0])],
                              [np.float32(measured_pts[i][1])]], dtype=np.float32)
        kf.correct(measured)
        c = kf.statePost
        filtered_pts.append([int(c[0]), int(c[1])])

    # ── Smooth angle ───────────────────────────────────────
    angle_deg    = _unwrap_angle(base_angle, prev_angle % 60 if prev_angle else None)
    prev_angle   = angle_deg

    if smooth_angle is None:
        smooth_angle = angle_deg
    else:
        diff         = (angle_deg - smooth_angle + 30) % 60 - 30
        smooth_angle = (smooth_angle + alpha * diff) % 60

    return (kalman_filters, filtered_pts, prev_angle, smooth_angle,
            corner_candidates, base_angle, radius)


def draw_hex_tracking(display, filtered_pts, smooth_angle, cx, cy, radius):
    """Draw filtered vertices, hex outline, radius circle and angle arrow."""
    if filtered_pts is None or len(filtered_pts) < 6:
        return

    # ── Enclosing circle ───────────────────────────────────
    #cv2.circle(display, (cx, cy), int(radius), (255, 100, 0), 1)
    #cv2.circle(display, (cx, cy), 4, (255, 100, 0), -1)

    # ── Hex edges ──────────────────────────────────────────
    for i in range(6):
        pt1 = tuple(filtered_pts[i])
        pt2 = tuple(filtered_pts[(i + 1) % 6])
        cv2.line(display, pt1, pt2, (200, 200, 200), 1)

    # ── Vertices ───────────────────────────────────────────
    for i, p in enumerate(filtered_pts):
        cv2.circle(display, tuple(p), 3, (0, 200, 255), -1)
        cv2.putText(display, str(i), (p[0] + 6, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)

    # ── Angle arrow ────────────────────────────────────────
    if smooth_angle is not None:
        rad = math.radians(smooth_angle)
        tip = (int(cx + radius * math.cos(rad)),
               int(cy + radius * math.sin(rad)))
        cv2.arrowedLine(display, (cx, cy), tip, (0, 0, 255), 1, tipLength=0.2)
        cv2.putText(display, f"Hex: {smooth_angle:.1f} deg",
                    (cx - 60, cy - int(radius) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)