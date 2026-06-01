import cv2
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
    "seed_lab": [12, 149, 136],       # LAB color seed
    "lab_range": [222, 10, 10],        # LAB range [L, A, B]
    "bilateral_d": 9,                  # Bilateral filter diameter
    "sigma_color": 30,                 # Bilateral filter color sigma
    "sigma_space": 5,                 # Bilateral filter space sigma
    "process_noise": 0.00001,            # Kalman process noise
    "measure_noise": 10.0,             # Kalman measurement noise
    "morph_kernel_size": 10,           # Morphology kernel size
    "smooth_alpha": 0.03,              # Angle smoothing factor
}


def create_kalman_filter(process_noise=0.003, measure_noise=30.0):
    """Create a Kalman filter for 2D point tracking with velocity"""
    kf = cv2.KalmanFilter(4, 2)
    
    dt = 1.0
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], dtype=np.float32)
    
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    
    return kf


def initialize_kalman_filters(hex_pts, process_noise, measure_noise):
    """Initialize 6 Kalman filters with initial hexagon points"""
    filters = []
    for pt in hex_pts:
        kf = create_kalman_filter(process_noise, measure_noise)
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
    
    h, w = frame_shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    print(f"ROI mask loaded from: {mask_path}")
    return mask


def process_frame(frame_lab, picked_lab, lab_ranges, roi_mask, morph_kernel_size):
    """Process a single frame and return the filled mask and contours"""
    pl = picked_lab.astype(np.int16)
    lr = np.array(lab_ranges, dtype=np.int16)
    lower_lab = np.clip(pl - lr, 0, 255).astype(np.uint8)
    upper_lab = np.clip(pl + lr, 0, 255).astype(np.uint8)
    mask_lab = cv2.inRange(frame_lab, lower_lab, upper_lab)

    if roi_mask is not None:
        mask_lab = cv2.bitwise_and(mask_lab, roi_mask)

    kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
    mask_filled = cv2.morphologyEx(mask_lab, cv2.MORPH_CLOSE, kernel)

    mask_nohole = mask_filled.copy()
    h, w = mask_nohole.shape
    temp = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(mask_nohole, temp, (0, 0), 255)
    mask_filled = mask_filled | cv2.bitwise_not(mask_nohole)

    if roi_mask is not None:
        mask_filled = cv2.bitwise_and(mask_filled, roi_mask)

    contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mask_filled, contours


def fit_hexagon(screw_contour):
    """Fit a regular hexagon to the screw contour, return measured hex points, center, radius"""
    hull = cv2.convexHull(screw_contour)
    pts = hull.reshape(-1, 2)

    max_dist = 0
    p1 = p2 = pts[0]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = np.linalg.norm(pts[i] - pts[j])
            if d > max_dist:
                max_dist = d
                p1, p2 = pts[i], pts[j]

    (cx_f, cy_f), radius = cv2.minEnclosingCircle(hull)
    cx, cy = int(cx_f), int(cy_f)

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    hex_angle = math.atan2(dy, dx)

    R = max_dist / 2

    measured_hex_pts = []
    for k in range(6):
        ang = hex_angle + k * math.radians(60)
        vx = int(cx + R * math.cos(ang))
        vy = int(cy + R * math.sin(ang))
        measured_hex_pts.append([vx, vy])

    return np.array(measured_hex_pts, dtype=np.int32), (cx, cy), R


def update_kalman(kalman_filters, measured_hex_pts, process_noise, measure_noise):
    """Run Kalman predict + correct for all 6 filters, return filtered points"""
    for kf in kalman_filters:
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise

    kalman_predictions = []
    for kf in kalman_filters:
        pred = kf.predict()
        kalman_predictions.append((pred[0][0], pred[1][0]))

    filtered_pts = []
    for i, kf in enumerate(kalman_filters):
        pred_pt = kalman_predictions[i]

        min_dist = float('inf')
        best_measure = measured_hex_pts[i]
        for m_pt in measured_hex_pts:
            dist = np.sqrt((m_pt[0] - pred_pt[0]) ** 2 + (m_pt[1] - pred_pt[1]) ** 2)
            if dist < min_dist:
                min_dist = dist
                best_measure = m_pt

        measurement = np.array([[np.float32(best_measure[0])],
                                [np.float32(best_measure[1])]])
        kf.correct(measurement)

        corrected = kf.statePost
        fx, fy = int(corrected[0]), int(corrected[1])
        filtered_pts.append([fx, fy])

    return np.array(filtered_pts, dtype=np.int32)


def compute_angle(hex_pts, prev_angle, smooth_angle, alpha):
    """Compute smoothed angle from filtered hexagon points with wraparound handling"""
    dx = hex_pts[3][0] - hex_pts[0][0]
    dy = hex_pts[3][1] - hex_pts[0][1]
    hex_angle = math.atan2(dy, dx)

    angle_deg = (math.degrees(hex_angle) + 360) % 360
    if prev_angle is not None:
        diff = (angle_deg - prev_angle + 180) % 360 - 180
        if abs(diff) > 90:
            angle_deg = (angle_deg + 180) % 360
            diff = (angle_deg - prev_angle + 180) % 360 - 180
    new_prev = angle_deg

    if smooth_angle is None:
        new_smooth = angle_deg
    else:
        diff = (angle_deg - smooth_angle + 180) % 360 - 180
        new_smooth = (smooth_angle + alpha * diff) % 360

    return angle_deg, new_prev, new_smooth


def main():
    parser = argparse.ArgumentParser(description="Process video and extract screw rotation to JSON")
    parser.add_argument("--video", type=str,
                        default="..\\Camera_Data\\2026-03-25-162945-VisionExperiment.mp4",
                        help="Path to input MP4 video")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to output JSON file (default: <video_name>_rotation_latest.json)")
    parser.add_argument("--mask", type=str,
                        default="..\\Camera_Data\\2026-03-25-162945-VisionExperiment_mask.png",
                        help="Path to ROI mask image")
    parser.add_argument("--seedLAB", type=str, default=None,
                        help=f"LAB color seed (default: {DEFAULTS['seed_lab']})")
    parser.add_argument("--labRange", type=str, default=None,
                        help=f"LAB range (default: {DEFAULTS['lab_range']})")
    parser.add_argument("--show", action="store_true",
                        help="Show live video while processing")
    args = parser.parse_args()

    # ---- Parse settings with defaults ----
    if args.seedLAB:
        seed_lab = [int(v.strip()) for v in args.seedLAB.split(",")]
    else:
        seed_lab = DEFAULTS["seed_lab"]
    picked_lab = np.array(seed_lab, dtype=np.uint8)

    if args.labRange:
        lab_range = [int(v.strip()) for v in args.labRange.split(",")]
    else:
        lab_range = DEFAULTS["lab_range"]

    process_noise = DEFAULTS["process_noise"]
    measure_noise = DEFAULTS["measure_noise"]
    bilateral_d = DEFAULTS["bilateral_d"]
    sigma_color = DEFAULTS["sigma_color"]
    sigma_space = DEFAULTS["sigma_space"]
    morph_kernel = DEFAULTS["morph_kernel_size"]
    alpha = DEFAULTS["smooth_alpha"]

    # ---- Resolve paths ----
    script_dir = os.path.dirname(os.path.abspath(__file__))

    video_path = args.video
    if not os.path.isabs(video_path):
        video_path = os.path.join(script_dir, video_path)

    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(script_dir, output_path)
    else:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(os.path.dirname(video_path), f"{base}_rotation.json")

    # ---- Open video ----
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path}")
    print(f"FPS: {fps}, Total frames: {total_frames}")
    print(f"LAB seed: {seed_lab}, LAB range: {lab_range}")
    print(f"Output: {output_path}")

    ret, first_frame = cap.read()
    if not ret:
        print("Error: Cannot read first frame")
        sys.exit(1)

    # ---- Load mask ----
    roi_mask = None
    if args.mask:
        roi_mask = load_roi_mask(args.mask, first_frame.shape)

    # ---- Process loop ----
    kalman_filters = None
    prev_angle = None
    smooth_angle = None

    results = []
    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps if fps > 0 else 0.0

        # Apply bilateral filter
        if bilateral_d > 0:
            frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            frame_hsv = cv2.bilateralFilter(frame_hsv, bilateral_d, sigma_color, sigma_space)
            frame = cv2.cvtColor(frame_hsv, cv2.COLOR_HSV2BGR)

        frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)

        # Process mask and find contours
        mask_filled, contours = process_frame(
            frame_lab, picked_lab, lab_range, roi_mask, morph_kernel
        )

        frame_data = {
            "frame": frame_idx,
            "timestamp_s": round(timestamp, 6),
            "detected": False,
            "raw_angle_deg": None,
            "smooth_angle_deg": None,
            "center_px": None,
            "radius_px": None,
            "hex_points_px": None,
        }

        if contours:
            screw_contour = max(contours, key=cv2.contourArea)
            measured_hex_pts, (cx, cy), R = fit_hexagon(screw_contour)

            # Kalman filter
            if kalman_filters is None:
                kalman_filters = initialize_kalman_filters(
                    measured_hex_pts, process_noise, measure_noise
                )

            hex_pts = update_kalman(
                kalman_filters, measured_hex_pts, process_noise, measure_noise
            )

            cx = int(np.mean(hex_pts[:, 0]))
            cy = int(np.mean(hex_pts[:, 1]))

            angle_deg, prev_angle, smooth_angle = compute_angle(
                hex_pts, prev_angle, smooth_angle, alpha
            )

            frame_data["detected"] = True
            frame_data["raw_angle_deg"] = round(angle_deg, 4)
            frame_data["smooth_angle_deg"] = round(smooth_angle, 4)
            frame_data["center_px"] = [cx, cy]
            frame_data["radius_px"] = round(R, 2)
            frame_data["hex_points_px"] = hex_pts.tolist()

        else:
            # Kalman prediction only
            if kalman_filters is not None:
                for kf in kalman_filters:
                    kf.predict()

        results.append(frame_data)

        # Progress
        if frame_idx % 100 == 0:
            elapsed = time.time() - start_time
            pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%) - {elapsed:.1f}s elapsed")

        # Optional live display
        if args.show:
            display = frame.copy()
            if frame_data["detected"]:
                pts = np.array(frame_data["hex_points_px"], dtype=np.int32)
                for p in pts:
                    cv2.circle(display, tuple(p), 6, (0, 255, 255), -1)
                for i in range(6):
                    cv2.line(display, tuple(pts[i]), tuple(pts[(i + 1) % 6]),
                             (255, 255, 0), 2)
                cv2.putText(display, f"Angle: {frame_data['smooth_angle_deg']:.2f} deg",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Processing", display)
            if cv2.waitKey(1) & 0xFF == 27:
                print("Processing interrupted by user")
                break

        frame_idx += 1

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\nProcessed {frame_idx} frames in {elapsed:.1f}s ({frame_idx / elapsed:.1f} fps)")

    # ---- Save JSON ----
    output_data = {
        "video": os.path.basename(video_path),
        "fps": fps,
        "total_frames": frame_idx,
        "settings": {
            "seed_lab": seed_lab,
            "lab_range": lab_range,
            "bilateral_d": bilateral_d,
            "sigma_color": sigma_color,
            "sigma_space": sigma_space,
            "process_noise": process_noise,
            "measure_noise": measure_noise,
            "morph_kernel_size": morph_kernel,
            "smooth_alpha": alpha,
            "mask": args.mask,
        },
        "frames": results,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    detected_count = sum(1 for r in results if r["detected"])
    print(f"Saved {len(results)} frames ({detected_count} detected) to: {output_path}")


if __name__ == "__main__":
    main()
