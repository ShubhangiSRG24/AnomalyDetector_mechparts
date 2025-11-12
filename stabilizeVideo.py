import cv2
import numpy as np

# ——— 1) Estimate and smooth your camera motion ———

cap = cv2.VideoCapture("250715.avi")
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# store [dx, dy, da] between each pair of frames
transforms = np.zeros((n_frames - 1, 3), np.float32)

ret, prev = cap.read()
prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

for i in range(n_frames - 1):
    ret, curr = cap.read()
    if not ret:
        break
    curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

    # a) find feature points in previous frame
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30
    )

    # b) track them into current frame
    curr_pts, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
    # filter only valid points
    idx = st.flatten() == 1
    prev_pts = prev_pts[idx]
    curr_pts = curr_pts[idx]

    # c) estimate 2×3 affine transform
    m, _ = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
    dx = m[0, 2]
    dy = m[1, 2]
    da = np.arctan2(m[1, 0], m[0, 0])

    transforms[i] = [dx, dy, da]
    prev_gray = curr_gray

cap.release()

# d) build cumulative trajectory and smooth it
trajectory = np.cumsum(transforms, axis=0)
window = 30
smoothed = np.copy(trajectory)
for j in range(3):
    smoothed[:, j] = np.convolve(
        trajectory[:, j], np.ones(window) / window, mode="same"
    )

# e) compute the difference—these are the smoothed per-frame transforms
diff = smoothed - trajectory
smooth_transforms = transforms + diff

# Apply the stabilized transforms to each frame

cap = cv2.VideoCapture("250715.avi")
fourcc = cv2.VideoWriter_fourcc(*"XVID")
out = cv2.VideoWriter("stabilized.avi", fourcc, fps, (w, h))

# reset accumulators
dx = dy = da = 0.0
for i in range(n_frames - 1):
    ret, frame = cap.read()
    if not ret:
        break

    # accumulate the smoothed motion
    dx += smooth_transforms[i, 0]
    dy += smooth_transforms[i, 1]
    da += smooth_transforms[i, 2]

    # rebuild full 2×3 matrix
    m = np.array(
        [[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32
    )

    stabilized = cv2.warpAffine(frame, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    out.write(stabilized)

cap.release()
out.release()
