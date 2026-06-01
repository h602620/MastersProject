import cv2
video_path = "C:/Users/oleau/Videos/Masters/2025-08-13 15-23-59.mkv"
output_path = "cropped_output.mp4"

# ----------------------------

# Step 1: Load first frame
# ----------------------------
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()

if not ret:
    print("Could not read video.")
    exit()

clone = frame.copy()
points = []

# ----------------------------
# Step 2: Mouse callback to pick 2 points
# ----------------------------
def select_points(event, x, y, flags, param):
    global points, frame

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        # Draw a small circle to show the click
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        cv2.imshow("Select Crop Area", frame)

cv2.imshow("Select Crop Area", frame)
cv2.setMouseCallback("Select Crop Area", select_points)

print("Click TWO points: top-left & bottom-right, then press ENTER.")

# Wait until user clicks 2 points and presses Enter
while True:
    key = cv2.waitKey(1)
    if key == 13 and len(points) == 2:  # ENTER key
        break

cv2.destroyAllWindows()

# ----------------------------
# Step 3: Determine crop rectangle
# ----------------------------
(x1, y1), (x2, y2) = points

# ensure correct order even if user clicks bottom-right first
x_min, x_max = sorted([x1, x2])
y_min, y_max = sorted([y1, y2])

crop_w = x_max - x_min
crop_h = y_max - y_min

# Ensure even dimensions
crop_w = crop_w - (crop_w % 2)
crop_h = crop_h - (crop_h % 2)
x_max = x_min + crop_w
y_max = y_min + crop_h

print("Cropping area:", x_min, y_min, crop_w, crop_h)

# ----------------------------
# Step 4: Crop entire video
# ----------------------------
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # restart video

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (crop_w, crop_h))


while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    crop = frame[y_min:y_max, x_min:x_max]

    if crop.shape[0] != crop_h or crop.shape[1] != crop_w:
        continue

    out.write(crop)

cap.release()
out.release()

print("Saved cropped video as:", output_path)
