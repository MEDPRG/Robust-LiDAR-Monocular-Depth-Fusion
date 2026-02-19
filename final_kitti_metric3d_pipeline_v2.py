"""
Improvement of final_kitti_metric3d_pipeline_v1.py

Final project pipeline combining:
  1) KITTI LiDAR ground-plane detection + clustering
  2) LiDAR–Metric3D depth fusion
  3) ONLINE depth-scale adaptation (a,b) using NON-GROUND LiDAR↔Metric3D correspondences
     - robust RANSAC fit on a subset (fit split)
     - per-frame hold-out evaluation (eval split)
     - temporal gating: EMA update is frozen on "bad" frames
     - fallback: log-depth robust fit or median-ratio fit when RANSAC is unstable
  4) ONLINE camera–LiDAR "extrinsic refinement" diagnostics (R,t) using matched object centroids
     - robust matching with distance + size gates
     - update gating (min inlier ratio, max transform magnitude)
     - per-frame step clamping (prevents crazy jumps)
     - NOTE: We log R,t as diagnostics; we do NOT overwrite KITTI calibration.

Outputs:
  out_dir/
    depth_maps/   *_clusters_depth.png   (assignment-style)
    overlays/     *_fusion.png (+ optional *_fusion_m3d_aligned.png)
    logs/         depth_alignment_log.csv, extrinsic_refinement_log.csv
    plots/        depth_alignment_*_over_time.png, extrinsic_*_over_time.png
                 + depth_alignment_scatter_before_after.png (NEW)

Run:
  python final_kitti_metric3d_pipeline_upgraded.py \
    --drive_root 2011_09_26_drive_0005_sync \
    --calib_root 2011_09_26_calib \
    --metric3d_dir metric3d_depth_cam3 \
    --out_dir fusion_vis \
    --max_frames 200 \
    --save_aligned_overlay

If you want to tune stability:
  --depth_min_z 3 --depth_max_z 50
  --depth_min_pairs 4000
  --depth_bad_rmse 10
  --extr_max_rot_mag_deg 5 --extr_max_trans_mag_m 2
"""

import os
import argparse
import glob
import csv
import math

import numpy as np
import cv2 as cv
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor, LinearRegression

import matplotlib.pyplot as plt


# -------------------------
# CONFIG DEFAULTS
# -------------------------

DEFAULT_DRIVE_ROOT = "2011_09_26_drive_0005_sync"
DEFAULT_CALIB_ROOT = "2011_09_26_calib"
DEFAULT_METRIC3D_DIR = "metric3d_depth_cam3"
DEFAULT_OUT_DIR = "fusion_vis"

DEFAULT_CAM_ID = 3
DEFAULT_METRIC3D_DEPTH_SCALE = 200.0  # Metric3D: depth_uint16 = depth_m * 200

# LiDAR processing params (for plane detection ROI)
ROI_X_MIN, ROI_X_MAX = 1.5, 35.0
ROI_Y_MAX = 10.0
ROI_Z_MIN, ROI_Z_MAX = -3.0, 1.0

RANSAC_ITERS = 900
RANSAC_DIST_THRESH = 0.18
RANSAC_MIN_INLIERS = 800

# clustering
LIDAR_DBSCAN_EPS = 0.8
LIDAR_DBSCAN_MIN_SAMPLES = 20

M3D_DBSCAN_EPS = 1.0
M3D_DBSCAN_MIN_SAMPLES = 30

CLUSTER_MIN_POINTS = 50
CLUSTER_MAX_POINTS = 20000

# --- Online depth alignment (a,b) ---
DEPTH_RANSAC_RESIDUAL_THRESH = 1.0   # meters (tune: 0.5~2.0)
DEPTH_MIN_PAIRS = 5000               # need enough correspondences
DEPTH_EMA_ALPHA = 0.95               # higher = smoother (0.9~0.99)

# depth gating for correspondences (IMPORTANT)
DEPTH_MIN_Z = 3.0                    # ignore too close (noise/occlusion)
DEPTH_MAX_Z = 50.0                   # ignore very far (Metric3D often drifts)

# gating for when to accept the fit and update EMA
DEPTH_MIN_INLIER_RATIO = 0.25
DEPTH_MIN_SLOPE = 0.01
DEPTH_MAX_SLOPE = 5.0
DEPTH_MAX_ABS_BIAS = 50.0

# per-frame temporal sanity gating (freeze EMA on "bad" frames)
DEPTH_BAD_ABSREL = 0.35              # if held-out AbsRel worse than this -> freeze update
DEPTH_BAD_RMSE = 12.0                # meters; if held-out RMSE worse than this -> freeze update

# train/test split for per-frame holdout evaluation
DEPTH_FIT_FRAC = 0.5                 # fit on subset, eval on remaining subset

# fallback for depth alignment
DEPTH_FALLBACK_MIN_PAIRS = 800       # minimum for fallback fit
DEPTH_USE_LOG_FIT = True             # robust log-depth linearization fallback

# --- Online extrinsic refinement DIAGNOSTICS (R,t) on centroids ---
EXTR_RANSAC_ITERS = 500
EXTR_INLIER_THRESH = 1.0             # meters
EXTR_MIN_PAIRS = 4                   # require more than 3 for stability
EXTR_EMA_ALPHA = 0.95

# extrinsic matching gating
EXTR_MIN_INLIER_RATIO = 0.5          # require good consensus
EXTR_MAX_MATCH_DIST = 5.0            # centroid distance gate (m)
EXTR_SIZE_SIM_RATIO = 3.0            # allow at most 3x size mismatch (loose)

# additionally gate the *magnitude* of estimated transform (diagnostics should be small)
EXTR_MAX_ROT_MAG_DEG = 5.0           # reject if |R_hat| too large
EXTR_MAX_TRANS_MAG_M = 2.0           # reject if ||t_hat|| too large

# per-frame step clamping to avoid jumps
EXTR_MAX_ROT_STEP_DEG = 3.0          # max rotation update per frame (deg)
EXTR_MAX_TRANS_STEP_M = 1.0          # max translation update per frame (m)

# Metric3D backprojection
M3D_BACKPROJECT_STRIDE = 4


# -------------------------
# KITTI CALIB HELPERS
# -------------------------

def read_calib_file(path: str):
    """Read KITTI calib text into dict[str, np.ndarray]."""
    data = {}
    with open(path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.strip().split(":", 1)
            try:
                data[key] = np.array([float(x) for x in value.strip().split()], dtype=np.float64)
            except ValueError:
                continue
    return data


def make_4x4(rt3x4: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = rt3x4
    return M


def make_Rrect_4x4(R3: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R3
    return M


def load_calibration_raw(calib_root: str, cam_id: int = 3):
    """
    Load KITTI raw calibration:
      - calib_cam_to_cam.txt: P_rect_0X, R_rect_00
      - calib_velo_to_cam.txt: R, T  (velodyne->cam0)
    Returns:
      P_rect (3x4), R_rect_4 (4x4), T_velo_to_cam (4x4), K (3x3)
    """
    cam_calib_path = os.path.join(calib_root, "calib_cam_to_cam.txt")
    velo_calib_path = os.path.join(calib_root, "calib_velo_to_cam.txt")

    cam = read_calib_file(cam_calib_path)
    P_rect = cam[f"P_rect_0{cam_id}"].reshape(3, 4)
    R_key = "R_rect_00" if "R_rect_00" in cam else "R_rect"
    R_rect = cam[R_key].reshape(3, 3)

    velo = read_calib_file(velo_calib_path)
    R = velo["R"].reshape(3, 3)
    T = velo["T"].reshape(3)
    Tr = np.hstack([R, T[:, None]])  # 3x4

    T_velo_to_cam = make_4x4(Tr)
    R_rect_4 = make_Rrect_4x4(R_rect)
    K = P_rect[:3, :3].copy()
    return P_rect, R_rect_4, T_velo_to_cam, K


# -------------------------
# LIDAR DATA HELPERS
# -------------------------

def load_velodyne_points(bin_path: str) -> np.ndarray:
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return pts[:, :3]  # xyz only


def roi_filter(points: np.ndarray):
    """ROI for ground candidates (LiDAR frame)."""
    mask = (points[:, 0] > ROI_X_MIN) & (points[:, 0] < ROI_X_MAX)
    mask &= (points[:, 2] > ROI_Z_MIN) & (points[:, 2] < ROI_Z_MAX)
    mask &= (np.abs(points[:, 1]) < ROI_Y_MAX)
    return points[mask], mask


def ransac_plane(points: np.ndarray,
                 n_iters: int = RANSAC_ITERS,
                 dist_thresh: float = RANSAC_DIST_THRESH,
                 min_inliers: int = RANSAC_MIN_INLIERS,
                 random_state: int = 0):
    """RANSAC plane fit: n^T x + d = 0"""
    rng = np.random.default_rng(random_state)
    M = points.shape[0]
    if M < 3:
        return None, None, np.zeros(M, dtype=bool)

    best_plane = None
    best_inliers = None
    best_count = 0

    for _ in range(n_iters):
        idx = rng.choice(M, 3, replace=False)
        p0, p1, p2 = points[idx]
        v1 = p1 - p0
        v2 = p2 - p0
        n = np.cross(v1, v2)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-6:
            continue
        n = n / n_norm
        if n[2] < 0:
            n = -n
        d = -np.dot(n, p0)

        dist = np.abs(points @ n + d)
        inlier_mask = dist < dist_thresh
        count = int(inlier_mask.sum())
        if count > best_count:
            best_count = count
            best_inliers = inlier_mask
            best_plane = (n.copy(), float(d))

    if best_plane is None or best_inliers is None:
        return None, None, np.zeros(M, dtype=bool)

    # refine with SVD on inliers
    in_pts = points[best_inliers]
    if in_pts.shape[0] >= 3:
        centroid = in_pts.mean(axis=0)
        X = in_pts - centroid
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        n_ref = Vt[-1, :]
        if n_ref[2] < 0:
            n_ref = -n_ref
        d_ref = -np.dot(n_ref, centroid)
        dist_ref = np.abs(points @ n_ref + d_ref)
        inlier_mask_ref = dist_ref < dist_thresh
        return n_ref, float(d_ref), inlier_mask_ref

    n_best, d_best = best_plane
    return n_best, d_best, best_inliers


def project_lidar_to_cam_and_image(points_velo: np.ndarray,
                                   P_rect: np.ndarray,
                                   R_rect_4: np.ndarray,
                                   T_velo_to_cam: np.ndarray,
                                   img_shape):
    """
    Project LiDAR points to rectified camera and image plane.
    Returns:
      uv (N2,2), depth (N2,), pts_cam (N2,3), valid_mask (N,), inside_mask (N_valid,)
    """
    H, W = img_shape[:2]
    N = points_velo.shape[0]
    pts_h = np.hstack([points_velo.astype(np.float64), np.ones((N, 1), dtype=np.float64)])  # N,4

    pts_cam = (T_velo_to_cam @ pts_h.T)        # 4xN
    pts_cam = (R_rect_4 @ pts_cam)             # 4xN
    pts_cam = pts_cam[:3, :].T                 # N,3

    Z = pts_cam[:, 2]
    valid = Z > 0.1

    pts_cam_v = pts_cam[valid]
    Z_v = Z[valid]

    pts_cam_h = np.hstack([pts_cam_v, np.ones((pts_cam_v.shape[0], 1), dtype=np.float64)])
    pts_img = (P_rect @ pts_cam_h.T).T  # Nv,3
    u = pts_img[:, 0] / pts_img[:, 2]
    v = pts_img[:, 1] / pts_img[:, 2]

    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, Z2, pts_cam2 = u[inside], v[inside], Z_v[inside], pts_cam_v[inside]

    uv = np.stack([u, v], axis=1).astype(np.float32)
    Z2 = Z2.astype(np.float32)
    pts_cam2 = pts_cam2.astype(np.float32)
    return uv, Z2, pts_cam2, valid, inside


# -------------------------
# METRIC3D HELPERS
# -------------------------

def load_metric3d_depth(path: str, depth_scale: float) -> np.ndarray:
    d = cv.imread(path, cv.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(f"Cannot read Metric3D depth PNG: {path}")
    if d.ndim == 3:
        d = d[:, :, 0]
    return d.astype(np.float32) / float(depth_scale)


def backproject_depth_to_3d(depth_m: np.ndarray, K: np.ndarray, stride: int = 4, max_depth: float = 80.0):
    """Back-project depth map to 3D camera frame (subsampled)."""
    H, W = depth_m.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    xx, yy = np.meshgrid(xs, ys)

    z = depth_m[yy, xx]
    mask = (z > 0.1) & (z < max_depth) & np.isfinite(z)

    x = (xx.astype(np.float32) - cx) * z / fx
    y = (yy.astype(np.float32) - cy) * z / fy

    pts_cam = np.stack([x[mask], y[mask], z[mask]], axis=1).astype(np.float32)
    uv = np.stack([xx[mask], yy[mask]], axis=1).astype(np.float32)
    return pts_cam, uv


# -------------------------
# CLUSTERING & MATCHING
# -------------------------

def cluster_points_dbscan(points: np.ndarray, eps: float, min_samples: int):
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=int)
    db = DBSCAN(eps=eps, min_samples=min_samples)
    return db.fit_predict(points)


def filter_clusters_by_size(points: np.ndarray, labels: np.ndarray, min_pts: int, max_pts: int):
    unique_labels = [l for l in np.unique(labels) if l != -1]
    keep_ids = []
    for l in unique_labels:
        count = int((labels == l).sum())
        if min_pts <= count <= max_pts:
            keep_ids.append(l)

    if not keep_ids:
        return points, np.full_like(labels, -1), {}

    mask_keep = np.isin(labels, keep_ids)
    pts_f = points[mask_keep]
    labels_f = labels[mask_keep]

    mapping = {}
    new_labels = np.full_like(labels_f, -1)
    current = 0
    for l in sorted(keep_ids):
        idx = labels_f == l
        if idx.sum() == 0:
            continue
        new_labels[idx] = current
        mapping[l] = current
        current += 1

    return pts_f, new_labels, mapping


def compute_cluster_centroids_and_sizes(points: np.ndarray, labels: np.ndarray):
    centroids = []
    sizes = []
    for l in sorted(np.unique(labels)):
        if l < 0:
            continue
        mask = labels == l
        n = int(mask.sum())
        if n == 0:
            continue
        centroids.append(points[mask].mean(axis=0))
        sizes.append(n)
    if not centroids:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.stack(centroids, axis=0).astype(np.float32), np.array(sizes, dtype=np.int32)


def match_centroids_with_size_gate(c_lidar: np.ndarray, s_lidar: np.ndarray,
                                  c_m3d: np.ndarray, s_m3d: np.ndarray,
                                  max_dist: float, size_sim_ratio: float):
    """
    Greedy 1-1 matching:
      - nearest centroid
      - distance gate
      - size similarity gate
    """
    if c_lidar.shape[0] == 0 or c_m3d.shape[0] == 0:
        return []

    matches = []
    used_m = set()

    for i, p in enumerate(c_lidar):
        d = np.linalg.norm(c_m3d - p[None, :], axis=1)
        order = np.argsort(d)
        for j in order:
            if int(j) in used_m:
                continue
            if float(d[j]) > max_dist:
                break
            a = float(s_lidar[i])
            b = float(s_m3d[int(j)])
            ratio = max(a / (b + 1e-9), b / (a + 1e-9))
            if ratio <= size_sim_ratio:
                matches.append((i, int(j)))
                used_m.add(int(j))
                break
    return matches


# -------------------------
# ONLINE DEPTH ALIGNMENT
# -------------------------

def fit_depth_affine_ransac(d_m3d: np.ndarray, d_lidar: np.ndarray,
                            residual_thresh: float, min_pairs: int):
    """
    Fit d_lidar ≈ a*d_m3d + b robustly with RANSAC.
    Returns (a,b,inlier_mask) or (None,None,None)
    """
    if d_m3d.size < min_pairs:
        return None, None, None

    X = d_m3d.reshape(-1, 1)
    y = d_lidar.reshape(-1, 1)

    base = LinearRegression(fit_intercept=True)
    ransac = RANSACRegressor(
        estimator=base,
        residual_threshold=float(residual_thresh),
        min_samples=0.5,
        max_trials=200,
        random_state=0
    )
    try:
        ransac.fit(X, y.ravel())
        a = float(ransac.estimator_.coef_[0])
        b = float(ransac.estimator_.intercept_)
        inliers = ransac.inlier_mask_
        if not np.isfinite(a) or not np.isfinite(b):
            return None, None, None
        return a, b, inliers
    except Exception:
        return None, None, None


def fit_depth_affine_log_fallback(d_m3d: np.ndarray, d_lidar: np.ndarray):
    """
    Fallback: fit in log space to reduce influence of far-depth outliers.
      log(d_lidar) ≈ alpha*log(d_m3d) + beta
    Convert back to affine by local linearization around median depth.
    """
    eps = 1e-6
    x = np.log(np.clip(d_m3d, eps, None))
    y = np.log(np.clip(d_lidar, eps, None))
    if x.size < 10:
        return None, None

    lo, hi = np.percentile(x, [5, 95])
    mask = (x >= lo) & (x <= hi) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return None, None

    X = np.stack([x[mask], np.ones(mask.sum())], axis=1)
    theta, *_ = np.linalg.lstsq(X, y[mask], rcond=None)
    alpha, beta = float(theta[0]), float(theta[1])

    dm = float(np.median(d_m3d[mask]))
    dl = float(np.median(d_lidar[mask]))
    if dm <= eps:
        return None, None

    a = math.exp(beta) * (dm ** (alpha - 1.0))
    b = dl - a * dm
    if not (np.isfinite(a) and np.isfinite(b)):
        return None, None
    return float(a), float(b)


def fit_depth_affine_median_ratio_fallback(d_m3d: np.ndarray, d_lidar: np.ndarray):
    """
    Very robust fallback:
      a = median(d_lidar / d_m3d), b = 0
    """
    eps = 1e-6
    ratio = d_lidar / np.clip(d_m3d, eps, None)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size < 10:
        return None, None
    a = float(np.median(ratio))
    b = 0.0
    return a, b


def ema_update(prev, new, alpha: float):
    if prev is None:
        return float(new)
    return float(alpha) * float(prev) + (1.0 - float(alpha)) * float(new)


def absrel_rmse(pred: np.ndarray, gt: np.ndarray):
    diff = pred - gt
    absrel = float(np.mean(np.abs(diff) / (gt + 1e-8)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return absrel, rmse


# -------------------------
# ONLINE EXTRINSIC DIAGNOSTICS (R,t)
# -------------------------

def umeyama_rigid(src: np.ndarray, dst: np.ndarray):
    """R,t minimizing || dst - (R*src + t) ||."""
    assert src.shape == dst.shape
    N = src.shape[0]
    if N < 3:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d

    S = (Y.T @ X) / float(N)
    U, _, Vt = np.linalg.svd(S)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    t = mu_d - R @ mu_s
    return R.astype(np.float64), t.astype(np.float64)


def ransac_rigid_transform(src_pts: np.ndarray, dst_pts: np.ndarray, n_iters: int, inlier_thresh: float):
    """RANSAC on centroid pairs to estimate rigid transform (R,t)."""
    N = src_pts.shape[0]
    if N < 3:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.zeros(N, dtype=bool)

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(N, dtype=bool)
    best_count = 0
    best_R = np.eye(3, dtype=np.float64)
    best_t = np.zeros(3, dtype=np.float64)

    for _ in range(n_iters):
        idx = rng.choice(N, 3, replace=False)
        R, t = umeyama_rigid(src_pts[idx], dst_pts[idx])

        pred = (src_pts @ R.T) + t[None, :]
        dist = np.linalg.norm(dst_pts - pred, axis=1)
        inliers = dist < float(inlier_thresh)
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_R = R
            best_t = t

    if best_count >= 3:
        R, t = umeyama_rigid(src_pts[best_inliers], dst_pts[best_inliers])
        return R, t, best_inliers

    return best_R, best_t, best_inliers


def rotation_angle_deg(R: np.ndarray) -> float:
    cosang = (np.trace(R) - 1.0) / 2.0
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    return q


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
    return R


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)

    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / (np.linalg.norm(q) + 1e-12)

    theta0 = math.acos(dot)
    sin0 = math.sin(theta0)
    theta = theta0 * t
    s0 = math.sin(theta0 - theta) / sin0
    s1 = math.sin(theta) / sin0
    return s0 * q0 + s1 * q1


def clamp_transform_step(R_new: np.ndarray, t_new: np.ndarray, max_rot_deg: float, max_trans_m: float):
    """Clamp (R_new,t_new) as an increment step (diagnostic update)."""
    ang = rotation_angle_deg(R_new)
    if ang > max_rot_deg and ang > 1e-6:
        qI = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        qn = rotmat_to_quat(R_new)
        frac = max_rot_deg / ang
        q = slerp(qI, qn, frac)
        R_new = quat_to_rotmat(q)

    tn = float(np.linalg.norm(t_new))
    if tn > max_trans_m and tn > 1e-9:
        t_new = (max_trans_m / tn) * t_new

    return R_new, t_new


def smooth_Rt(prev_R, prev_t, new_R, new_t, alpha: float):
    """EMA smoothing in quaternion for rotation, EMA for translation."""
    if prev_R is None:
        return new_R, new_t
    q0 = rotmat_to_quat(prev_R)
    q1 = rotmat_to_quat(new_R)
    q = slerp(q0, q1, 1.0 - float(alpha))
    R = quat_to_rotmat(q)
    t = float(alpha) * prev_t + (1.0 - float(alpha)) * new_t
    return R, t


# -------------------------
# VISUALISATION HELPERS
# -------------------------

def make_lidar_overlay(rgb: np.ndarray, uv: np.ndarray, depth: np.ndarray, max_points: int = 8000):
    """Draw points on RGB, colored by depth."""
    h, w, _ = rgb.shape
    img = rgb.copy()

    mask = (
        (uv[:, 0] >= 0) & (uv[:, 0] < w) &
        (uv[:, 1] >= 0) & (uv[:, 1] < h) &
        np.isfinite(depth) & (depth > 0)
    )
    uv = uv[mask]
    depth = depth[mask]

    if uv.shape[0] == 0:
        return img

    if uv.shape[0] > max_points:
        idx = np.random.choice(uv.shape[0], max_points, replace=False)
        uv = uv[idx]
        depth = depth[idx]

    d_norm = np.clip((depth - depth.min()) / (depth.max() - depth.min() + 1e-6), 0, 1)
    cmap = cv.applyColorMap((d_norm * 255).astype(np.uint8), cv.COLORMAP_JET).reshape(-1, 3)

    for (u, v), color in zip(uv.astype(int), cmap):
        cv.circle(img, (u, v), 1, tuple(int(c) for c in color), -1)

    return img


def make_cluster_depth_image(img_shape, uv: np.ndarray, depth: np.ndarray, labels: np.ndarray):
    """2D black image of clustered LiDAR points, encoded by depth."""
    H, W = img_shape[:2]
    canvas = np.zeros((H, W), dtype=np.uint8)

    if labels is None or labels.size == 0:
        return canvas
    mask = labels >= 0
    if mask.sum() == 0:
        return canvas

    uv2 = uv[mask]
    depth2 = depth[mask]

    depth2 = np.clip(depth2, 0, np.percentile(depth2, 98))
    d_norm = (depth2 - depth2.min()) / (depth2.max() - depth2.min() + 1e-6)
    gray = (255.0 * (1.0 - d_norm)).astype(np.uint8)

    for (u, v), g in zip(uv2.astype(int), gray):
        if 0 <= u < W and 0 <= v < H:
            cv.circle(canvas, (u, v), 1, int(g), -1)

    return canvas


def plot_before_after_alignment_scatter(
    d_m3d_raw: np.ndarray,
    d_lidar: np.ndarray,
    a_ema: float,
    b_ema: float,
    out_path: str,
    max_points: int = 120000
):
    """
    Creates a 2-panel scatter plot:
      Left:  LiDAR depth vs raw Metric3D depth
      Right: LiDAR depth vs aligned Metric3D depth (a_ema*x + b_ema)
    Adds y=x reference line.
    """

    if d_m3d_raw.size == 0 or d_lidar.size == 0:
        return
    if d_m3d_raw.shape != d_lidar.shape:
        return

    # subsample
    N = d_m3d_raw.size
    if N > max_points:
        idx = np.random.choice(N, max_points, replace=False)
        x_raw = d_m3d_raw[idx]
        y = d_lidar[idx]
    else:
        x_raw = d_m3d_raw
        y = d_lidar

    x_al = a_ema * x_raw + b_ema

    def lims(arr_x, arr_y):
        v = np.concatenate([arr_x, arr_y], axis=0)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 0.0, 1.0
        lo, hi = np.percentile(v, [1, 99])
        lo = max(0.0, float(lo))
        hi = float(hi)
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        return lo, hi

    lo1, hi1 = lims(x_raw, y)
    lo2, hi2 = lims(x_al, y)

    plt.figure(figsize=(10, 4))

    ax1 = plt.subplot(1, 2, 1)
    ax1.scatter(x_raw, y, s=1, alpha=0.25)
    ax1.plot([lo1, hi1], [lo1, hi1])
    ax1.set_title("Before alignment")
    ax1.set_xlabel("Metric3D depth (m)")
    ax1.set_ylabel("LiDAR depth (m)")
    ax1.set_xlim(lo1, hi1)
    ax1.set_ylim(lo1, hi1)
    ax1.grid(True)

    ax2 = plt.subplot(1, 2, 2)
    ax2.scatter(x_al, y, s=1, alpha=0.25)
    ax2.plot([lo2, hi2], [lo2, hi2])
    ax2.set_title("After alignment")
    ax2.set_xlabel("Aligned Metric3D depth (m)")
    ax2.set_ylabel("LiDAR depth (m)")
    ax2.set_xlim(lo2, hi2)
    ax2.set_ylim(lo2, hi2)
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# -------------------------
# MAIN PIPELINE
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Upgraded KITTI LiDAR + Metric3D pipeline (ground plane, clustering, robust online depth + extrinsic diagnostics)."
    )
    parser.add_argument("--drive_root", type=str, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--calib_root", type=str, default=DEFAULT_CALIB_ROOT)
    parser.add_argument("--metric3d_dir", type=str, default=DEFAULT_METRIC3D_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cam_id", type=int, default=DEFAULT_CAM_ID)
    parser.add_argument("--metric3d_scale", type=float, default=DEFAULT_METRIC3D_DEPTH_SCALE)
    parser.add_argument("--max_frames", type=int, default=-1)
    parser.add_argument("--save_aligned_overlay", action="store_true",
                        help="Also save overlay colored by aligned Metric3D depth at LiDAR pixels.")

    # useful overrides
    parser.add_argument("--depth_min_z", type=float, default=DEPTH_MIN_Z)
    parser.add_argument("--depth_max_z", type=float, default=DEPTH_MAX_Z)
    parser.add_argument("--depth_fit_frac", type=float, default=DEPTH_FIT_FRAC)
    parser.add_argument("--depth_min_pairs", type=int, default=DEPTH_MIN_PAIRS)
    parser.add_argument("--depth_bad_absrel", type=float, default=DEPTH_BAD_ABSREL)
    parser.add_argument("--depth_bad_rmse", type=float, default=DEPTH_BAD_RMSE)

    parser.add_argument("--extr_max_rot_mag_deg", type=float, default=EXTR_MAX_ROT_MAG_DEG)
    parser.add_argument("--extr_max_trans_mag_m", type=float, default=EXTR_MAX_TRANS_MAG_M)
    args = parser.parse_args()

    # dirs
    img_dir = os.path.join(args.drive_root, f"image_0{args.cam_id}", "data")
    velo_dir = os.path.join(args.drive_root, "velodyne_points", "data")

    os.makedirs(args.out_dir, exist_ok=True)
    depth_out_dir = os.path.join(args.out_dir, "depth_maps")
    overlay_out_dir = os.path.join(args.out_dir, "overlays")
    logs_dir = os.path.join(args.out_dir, "logs")
    plots_dir = os.path.join(args.out_dir, "plots")
    os.makedirs(depth_out_dir, exist_ok=True)
    os.makedirs(overlay_out_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # load calib
    P_rect, R_rect_4, T_velo_to_cam, K = load_calibration_raw(args.calib_root, args.cam_id)

    # collect depth files
    depth_files = sorted(
        glob.glob(os.path.join(args.metric3d_dir, "*_depth.png")) +
        glob.glob(os.path.join(args.metric3d_dir, "*_d.png"))
    )
    if not depth_files:
        print(f"No Metric3D depth PNGs found in {args.metric3d_dir}")
        return

    if args.max_frames > 0:
        depth_files = depth_files[: args.max_frames]

    print(f"Found {len(depth_files)} Metric3D depth frames.")

    rng = np.random.default_rng(0)

    # Logs
    depth_fit_log = []
    extr_log = []
    global_eval_pairs = []  # held-out only (dL, dM_raw)

    # Online states
    a_ema = None
    b_ema = None
    R_ema = None
    t_ema = None

    for depth_path in tqdm(depth_files, desc="Processing frames"):
        base = os.path.basename(depth_path)
        frame_id = base.split("_")[0]

        rgb_path = os.path.join(img_dir, f"{frame_id}.png")
        velo_path = os.path.join(velo_dir, f"{frame_id}.bin")
        if not (os.path.exists(rgb_path) and os.path.exists(velo_path)):
            continue

        # load
        rgb_bgr = cv.imread(rgb_path, cv.IMREAD_COLOR)
        if rgb_bgr is None:
            continue
        rgb = cv.cvtColor(rgb_bgr, cv.COLOR_BGR2RGB)

        lidar_xyz = load_velodyne_points(velo_path)
        m3d_depth = load_metric3d_depth(depth_path, args.metric3d_scale)

        # project LiDAR
        uv_all, depth_lidar_all, pts_cam_all, valid_mask, inside_mask = project_lidar_to_cam_and_image(
            lidar_xyz, P_rect, R_rect_4, T_velo_to_cam, rgb.shape
        )
        if uv_all.shape[0] == 0:
            continue

        u_int = uv_all[:, 0].astype(int)
        v_int = uv_all[:, 1].astype(int)
        depth_m3d_at_lidar = m3d_depth[v_int, u_int].astype(np.float32)

        # ---------- ground segmentation in LiDAR frame ----------
        ground_cand, roi_mask = roi_filter(lidar_xyz)
        if ground_cand.shape[0] < 3:
            continue

        _, _, inliers_ground = ransac_plane(
            ground_cand, n_iters=RANSAC_ITERS,
            dist_thresh=RANSAC_DIST_THRESH,
            min_inliers=RANSAC_MIN_INLIERS
        )
        full_mask_ground = np.zeros(lidar_xyz.shape[0], dtype=bool)
        full_mask_ground[roi_mask] = inliers_ground
        non_ground_mask = ~full_mask_ground

        # align non-ground mask to projected points indices
        valid_indices = np.where(valid_mask)[0][inside_mask]
        non_ground_mask_proj = non_ground_mask[valid_indices]

        # ---------- ONLINE DEPTH ALIGNMENT (non-ground only) ----------
        dL = depth_lidar_all[non_ground_mask_proj]
        dM = depth_m3d_at_lidar[non_ground_mask_proj]

        # depth range gating
        valid_pairs = (
            np.isfinite(dM) & np.isfinite(dL) &
            (dM > args.depth_min_z) & (dM < args.depth_max_z) &
            (dL > args.depth_min_z) & (dL < args.depth_max_z)
        )

        num_pairs = int(valid_pairs.sum())
        a_hat, b_hat = None, None
        inlier_ratio_fit = 0.0
        absrel_eval = np.nan
        rmse_eval = np.nan
        updated_ema = 0
        used_fallback = 0
        freeze_reason = ""

        if num_pairs >= max(10, args.depth_min_pairs):
            idx_all = np.where(valid_pairs)[0]
            rng.shuffle(idx_all)

            n_fit = int(max(1, round(args.depth_fit_frac * idx_all.size)))
            fit_idx = idx_all[:n_fit]
            eval_idx = idx_all[n_fit:] if n_fit < idx_all.size else idx_all[:0]

            # primary: RANSAC affine
            a_hat, b_hat, inliers_fit = fit_depth_affine_ransac(
                d_m3d=dM[fit_idx],
                d_lidar=dL[fit_idx],
                residual_thresh=DEPTH_RANSAC_RESIDUAL_THRESH,
                min_pairs=min(args.depth_min_pairs, fit_idx.size)
            )

            if inliers_fit is not None and inliers_fit.size > 0:
                inlier_ratio_fit = float(np.mean(inliers_fit))

            # hold-out eval (and collect global held-out pairs)
            if (a_hat is not None) and (eval_idx.size > 0):
                pred = a_hat * dM[eval_idx] + b_hat
                absrel_eval, rmse_eval = absrel_rmse(pred, dL[eval_idx])
                global_eval_pairs.append(np.stack([dL[eval_idx], dM[eval_idx]], axis=1))

            # sanity check
            sane_primary = (
                (a_hat is not None) and (b_hat is not None) and
                (inlier_ratio_fit >= DEPTH_MIN_INLIER_RATIO) and
                (DEPTH_MIN_SLOPE <= a_hat <= DEPTH_MAX_SLOPE) and
                (abs(b_hat) <= DEPTH_MAX_ABS_BIAS)
            )

            # temporal (hold-out) gating
            bad_holdout = False
            if np.isfinite(absrel_eval) and (absrel_eval > args.depth_bad_absrel):
                bad_holdout = True
                freeze_reason = f"bad_absrel({absrel_eval:.3f})"
            if np.isfinite(rmse_eval) and (rmse_eval > args.depth_bad_rmse):
                bad_holdout = True
                freeze_reason = f"bad_rmse({rmse_eval:.2f})"

            # fallback if primary is unstable
            if (not sane_primary) and (fit_idx.size >= DEPTH_FALLBACK_MIN_PAIRS):
                a_fb, b_fb = (None, None)

                if DEPTH_USE_LOG_FIT:
                    a_fb, b_fb = fit_depth_affine_log_fallback(dM[fit_idx], dL[fit_idx])

                if a_fb is None:
                    a_fb, b_fb = fit_depth_affine_median_ratio_fallback(dM[fit_idx], dL[fit_idx])

                if (a_fb is not None) and (b_fb is not None):
                    a_hat, b_hat = a_fb, b_fb
                    used_fallback = 1
                    if eval_idx.size > 0:
                        pred = a_hat * dM[eval_idx] + b_hat
                        absrel_eval, rmse_eval = absrel_rmse(pred, dL[eval_idx])

                sane_primary = (
                    (a_hat is not None) and (b_hat is not None) and
                    (DEPTH_MIN_SLOPE <= a_hat <= DEPTH_MAX_SLOPE) and
                    (abs(b_hat) <= DEPTH_MAX_ABS_BIAS)
                )

            # EMA update
            if sane_primary and (not bad_holdout):
                a_ema = ema_update(a_ema, a_hat, DEPTH_EMA_ALPHA)
                b_ema = ema_update(b_ema, b_hat, DEPTH_EMA_ALPHA)
                updated_ema = 1
            else:
                updated_ema = 0

        depth_fit_log.append([
            frame_id,
            a_hat if a_hat is not None else np.nan,
            b_hat if b_hat is not None else np.nan,
            a_ema if a_ema is not None else np.nan,
            b_ema if b_ema is not None else np.nan,
            inlier_ratio_fit,
            num_pairs,
            absrel_eval,
            rmse_eval,
            updated_ema,
            used_fallback,
            freeze_reason
        ])

        # Apply aligned depth map if we have EMA
        if a_ema is not None and b_ema is not None:
            m3d_depth_aligned = a_ema * m3d_depth + b_ema
            m3d_depth_aligned = np.clip(m3d_depth_aligned, 0.0, 300.0).astype(np.float32)
        else:
            m3d_depth_aligned = m3d_depth

        # ---------- LiDAR non-ground points (camera frame) ----------
        uv_non_ground = uv_all[non_ground_mask_proj]
        depth_non_ground = depth_lidar_all[non_ground_mask_proj]
        pts_cam_non_ground = pts_cam_all[non_ground_mask_proj]

        # ---------- cluster LiDAR non-ground ----------
        lidar_labels = cluster_points_dbscan(pts_cam_non_ground, LIDAR_DBSCAN_EPS, LIDAR_DBSCAN_MIN_SAMPLES)

        # filter clusters by size and remap labels
        unique_labels = [l for l in np.unique(lidar_labels) if l != -1]
        keep_mask = np.zeros_like(lidar_labels, dtype=bool)
        remapped_labels = np.full_like(lidar_labels, -1)
        new_id = 0
        for l in unique_labels:
            idx = (lidar_labels == l)
            count = int(idx.sum())
            if CLUSTER_MIN_POINTS <= count <= CLUSTER_MAX_POINTS:
                keep_mask |= idx
                remapped_labels[idx] = new_id
                new_id += 1

        pts_lidar_clust = pts_cam_non_ground[keep_mask]
        uv_lidar_clust = uv_non_ground[keep_mask]
        depth_lidar_clust = depth_non_ground[keep_mask]
        lidar_labels_f = remapped_labels[keep_mask]

        # assignment output: black depth map
        depth_img = make_cluster_depth_image(rgb.shape, uv_lidar_clust, depth_lidar_clust, lidar_labels_f)
        cv.imwrite(os.path.join(depth_out_dir, f"{frame_id}_clusters_depth.png"), depth_img)

        # ---------- Metric3D 3D cloud from ALIGNED depth ----------
        m3d_pts_cam, _ = backproject_depth_to_3d(
            m3d_depth_aligned, K, stride=M3D_BACKPROJECT_STRIDE, max_depth=args.depth_max_z
        )
        m3d_labels = cluster_points_dbscan(m3d_pts_cam, M3D_DBSCAN_EPS, M3D_DBSCAN_MIN_SAMPLES)
        m3d_pts_clust, m3d_labels_f, _ = filter_clusters_by_size(
            m3d_pts_cam, m3d_labels, CLUSTER_MIN_POINTS, CLUSTER_MAX_POINTS
        )

        # ---------- centroids + sizes ----------
        c_lidar, s_lidar = compute_cluster_centroids_and_sizes(pts_lidar_clust, lidar_labels_f)
        c_m3d, s_m3d = compute_cluster_centroids_and_sizes(m3d_pts_clust, m3d_labels_f)

        matches = match_centroids_with_size_gate(
            c_lidar, s_lidar, c_m3d, s_m3d,
            max_dist=EXTR_MAX_MATCH_DIST,
            size_sim_ratio=EXTR_SIZE_SIM_RATIO
        )

        num_matches = len(matches)
        num_inliers = 0
        rot_hat_deg = 0.0
        rot_ema_deg = np.nan
        t_hat = np.zeros(3, dtype=np.float64)
        updated_extr = 0
        extr_gate_reason = ""

        # ---------- online extrinsic diagnostics ----------
        if num_matches >= EXTR_MIN_PAIRS:
            src = np.stack([c_lidar[i] for (i, _) in matches], axis=0).astype(np.float64)
            dst = np.stack([c_m3d[j] for (_, j) in matches], axis=0).astype(np.float64)

            R_hat, t_hat, inliers_mask = ransac_rigid_transform(
                src, dst, n_iters=EXTR_RANSAC_ITERS, inlier_thresh=EXTR_INLIER_THRESH
            )
            num_inliers = int(inliers_mask.sum())
            inlier_ratio_extr = num_inliers / max(1, num_matches)

            rot_hat_deg = rotation_angle_deg(R_hat)
            trans_hat = float(np.linalg.norm(t_hat))

            ok_consensus = (num_inliers >= 3) and (inlier_ratio_extr >= EXTR_MIN_INLIER_RATIO)
            ok_magnitude = (rot_hat_deg <= args.extr_max_rot_mag_deg) and (trans_hat <= args.extr_max_trans_mag_m)

            if not ok_consensus:
                extr_gate_reason = f"low_inliers({num_inliers}/{num_matches})"
            elif not ok_magnitude:
                extr_gate_reason = f"too_big(rot={rot_hat_deg:.1f},t={trans_hat:.2f})"

            if ok_consensus and ok_magnitude:
                R_step, t_step = clamp_transform_step(
                    R_hat, t_hat, EXTR_MAX_ROT_STEP_DEG, EXTR_MAX_TRANS_STEP_M
                )

                if R_ema is None:
                    R_ema = R_step
                    t_ema = t_step
                else:
                    R_ema, t_ema = smooth_Rt(R_ema, t_ema, R_step, t_step, EXTR_EMA_ALPHA)

                updated_extr = 1

        if R_ema is not None:
            rot_ema_deg = rotation_angle_deg(R_ema)

        extr_log.append([
            frame_id,
            num_matches,
            num_inliers,
            rot_hat_deg,
            float(t_hat[0]), float(t_hat[1]), float(t_hat[2]),
            rot_ema_deg,
            float(t_ema[0]) if t_ema is not None else np.nan,
            float(t_ema[1]) if t_ema is not None else np.nan,
            float(t_ema[2]) if t_ema is not None else np.nan,
            updated_extr,
            extr_gate_reason
        ])

        # ---------- overlays ----------
        overlay = make_lidar_overlay(rgb, uv_all, depth_lidar_all)
        cv.imwrite(os.path.join(overlay_out_dir, f"{frame_id}_fusion.png"),
                   cv.cvtColor(overlay, cv.COLOR_RGB2BGR))

        if args.save_aligned_overlay and (a_ema is not None) and (b_ema is not None):
            depth_m3d_pix = m3d_depth_aligned[v_int, u_int]
            overlay2 = make_lidar_overlay(rgb, uv_all, depth_m3d_pix)
            cv.imwrite(os.path.join(overlay_out_dir, f"{frame_id}_fusion_m3d_aligned.png"),
                       cv.cvtColor(overlay2, cv.COLOR_RGB2BGR))

    # -------------------------
    # SAVE LOGS
    # -------------------------

    depth_csv = os.path.join(logs_dir, "depth_alignment_log.csv")
    with open(depth_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "frame_id",
            "a_hat", "b_hat", "a_ema", "b_ema",
            "inlier_ratio_fit",
            "num_pairs_used",
            "absrel_eval", "rmse_eval",
            "updated_ema",
            "used_fallback",
            "freeze_reason"
        ])
        w.writerows(depth_fit_log)

    extr_csv = os.path.join(logs_dir, "extrinsic_refinement_log.csv")
    with open(extr_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "frame_id",
            "num_matches", "num_inliers",
            "rot_hat_deg", "tx_hat", "ty_hat", "tz_hat",
            "rot_ema_deg", "tx_ema", "ty_ema", "tz_ema",
            "updated_extr",
            "gate_reason"
        ])
        w.writerows(extr_log)

    # -------------------------
    # GLOBAL EVAL METRICS (held-out only)
    # -------------------------
    if global_eval_pairs:
        all_pairs = np.concatenate(global_eval_pairs, axis=0)
        d_lidar = all_pairs[:, 0]
        d_m3d = all_pairs[:, 1]

        absrel0, rmse0 = absrel_rmse(d_m3d, d_lidar)

        if a_ema is not None and b_ema is not None:
            d_m3d_al = a_ema * d_m3d + b_ema
            absrel1, rmse1 = absrel_rmse(d_m3d_al, d_lidar)
        else:
            absrel1, rmse1 = np.nan, np.nan

        print("\n========== GLOBAL HELD-OUT EVAL (non-ground, gated range) ==========")
        print(f"Num eval pairs: {all_pairs.shape[0]}")
        print(f"Raw Metric3D:  AbsRel = {absrel0:.4f}, RMSE = {rmse0:.4f} m")
        if a_ema is not None and b_ema is not None:
            print(f"Aligned (EMA): AbsRel = {absrel1:.4f}, RMSE = {rmse1:.4f} m")
            print(f"Final EMA params: a_ema={a_ema:.6f}, b_ema={b_ema:.6f}")

            # NEW: before/after scatter plot
            scatter_path = os.path.join(plots_dir, "depth_alignment_scatter_before_after.png")
            plot_before_after_alignment_scatter(
                d_m3d_raw=d_m3d,
                d_lidar=d_lidar,
                a_ema=float(a_ema),
                b_ema=float(b_ema),
                out_path=scatter_path,
                max_points=120000
            )
            print(f"Saved alignment scatter plot -> {scatter_path}")
        else:
            print("Aligned (EMA): not available (EMA never updated).")
        print("===================================================================\n")
    else:
        print("\nNo held-out eval correspondences collected (check gating / depth_min_pairs).")

    # -------------------------
    # PLOTS
    # -------------------------

    if len(depth_fit_log) > 0:
        a_hat_arr = np.array([r[1] for r in depth_fit_log], dtype=np.float64)
        b_hat_arr = np.array([r[2] for r in depth_fit_log], dtype=np.float64)
        a_ema_arr = np.array([r[3] for r in depth_fit_log], dtype=np.float64)
        b_ema_arr = np.array([r[4] for r in depth_fit_log], dtype=np.float64)
        absrel_eval_arr = np.array([r[7] for r in depth_fit_log], dtype=np.float64)
        rmse_eval_arr = np.array([r[8] for r in depth_fit_log], dtype=np.float64)

        plt.figure()
        plt.plot(a_hat_arr, label="a_hat")
        plt.plot(a_ema_arr, label="a_ema")
        plt.title("Online depth alignment slope a (non-ground, hold-out eval, gated updates)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "depth_alignment_a_over_time.png"), dpi=150)
        plt.close()

        plt.figure()
        plt.plot(b_hat_arr, label="b_hat")
        plt.plot(b_ema_arr, label="b_ema")
        plt.title("Online depth alignment bias b (non-ground, hold-out eval, gated updates)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "depth_alignment_b_over_time.png"), dpi=150)
        plt.close()

        plt.figure()
        plt.plot(absrel_eval_arr, label="AbsRel_eval")
        plt.title("Per-frame held-out AbsRel (aligned with a_hat,b_hat)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "depth_alignment_absrel_eval_over_time.png"), dpi=150)
        plt.close()

        plt.figure()
        plt.plot(rmse_eval_arr, label="RMSE_eval")
        plt.title("Per-frame held-out RMSE (aligned with a_hat,b_hat)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "depth_alignment_rmse_eval_over_time.png"), dpi=150)
        plt.close()

    if len(extr_log) > 0:
        rot_hat = np.array([r[3] for r in extr_log], dtype=np.float64)
        rot_ema = np.array([r[7] for r in extr_log], dtype=np.float64)

        tx_hat = np.array([r[4] for r in extr_log], dtype=np.float64)
        ty_hat = np.array([r[5] for r in extr_log], dtype=np.float64)
        tz_hat = np.array([r[6] for r in extr_log], dtype=np.float64)

        tx_ema = np.array([r[8] for r in extr_log], dtype=np.float64)
        ty_ema = np.array([r[9] for r in extr_log], dtype=np.float64)
        tz_ema = np.array([r[10] for r in extr_log], dtype=np.float64)

        plt.figure()
        plt.plot(rot_hat, label="rot_hat_deg")
        plt.plot(rot_ema, label="rot_ema_deg")
        plt.title("Extrinsic diagnostics: rotation magnitude (deg)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "extrinsic_rotation_over_time.png"), dpi=150)
        plt.close()

        plt.figure()
        plt.plot(tx_hat, label="tx_hat")
        plt.plot(ty_hat, label="ty_hat")
        plt.plot(tz_hat, label="tz_hat")
        plt.plot(tx_ema, label="tx_ema")
        plt.plot(ty_ema, label="ty_ema")
        plt.plot(tz_ema, label="tz_ema")
        plt.title("Extrinsic diagnostics: translation (m)")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(plots_dir, "extrinsic_translation_over_time.png"), dpi=150)
        plt.close()

    print("\nDone.")
    print(f"Saved depth maps  -> {depth_out_dir}")
    print(f"Saved overlays    -> {overlay_out_dir}")
    print(f"Saved logs        -> {logs_dir}")
    print(f"Saved plots       -> {plots_dir}")


if __name__ == "__main__":
    main()
