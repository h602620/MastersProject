import cv2

def make_pick_color(frame_lab_ref):
    def pick_color(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            lab = frame_lab_ref[0][y, x]
            m   = 15
            cv2.setTrackbarPos("Lmin", "Controls", max(0,   int(lab[0]) - m))
            cv2.setTrackbarPos("Lmax", "Controls", min(255, int(lab[0]) + m))
            cv2.setTrackbarPos("Amin", "Controls", max(0,   int(lab[1]) - m))
            cv2.setTrackbarPos("Amax", "Controls", min(255, int(lab[1]) + m))
            cv2.setTrackbarPos("Bmin", "Controls", max(0,   int(lab[2]) - m))
            cv2.setTrackbarPos("Bmax", "Controls", min(255, int(lab[2]) + m))
            print(f"Picked LAB: {lab}")
    return pick_color


def make_pick_color_hsv(frame_hsv_ref):
    def pick_color(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            hsv = frame_hsv_ref[0][y, x]
            m   = 15
            cv2.setTrackbarPos("Hmin", "Controls", max(0,   int(hsv[0]) - m))
            cv2.setTrackbarPos("Hmax", "Controls", min(180, int(hsv[0]) + m))
            cv2.setTrackbarPos("Smin", "Controls", max(0,   int(hsv[1]) - m))
            cv2.setTrackbarPos("Smax", "Controls", min(255, int(hsv[1]) + m))
            cv2.setTrackbarPos("Vmin", "Controls", max(0,   int(hsv[2]) - m))
            cv2.setTrackbarPos("Vmax", "Controls", min(255, int(hsv[2]) + m))
            print(f"Picked HSV: {hsv}")
    return pick_color