"""
Final project pipeline combining:
  1) KITTI LiDAR ground-plane detection + clustering (assignment)
  2) LiDAR–Metric3D depth fusion & simple 3D translation estimation 

Per frame we:
  - Load RGB image, LiDAR point cloud, Metric3D depth PNG
  - LiDAR:
      * ROI filtering
      * RANSAC ground-plane segmentation
      * Separate ground / non-ground
      * Cluster non-ground points with DBSCAN
      * Filter clusters by [min_pts, max_pts]
      * Project clustered points to image and create:
          - 2D black depth map of clusters (intensity encodes depth)
          - RGB overlay with depth-coloured LiDAR points
  - Metric3D:
      * Load depth map, convert to meters
      * Back-project a subset of pixels to 3D (camera frame)
      * Cluster Metric3D 3D points with DBSCAN
  - Fusion:
      * Compute LiDAR vs Metric3D depth correspondence at LiDAR pixels
      * Compute global AbsRel / RMSE statistics across frames
        – before and after linear scale+shift alignment
      * For each frame:
          - Match LiDAR & Metric3D clusters via nearest-centroid
          - Estimate a 3D translation by RANSAC on centroid pairs
          - Save CSV of per-cluster centroids and translation residuals
          - Save an RGB overlay of LiDAR points

Run from Final_project folder, e.g.:
  python final_kitti_metric3d_pipeline.py \
      --drive_root 2011_09_26_drive_0005_sync \
      --calib_root 2011_09_26_calib \
      --metric3d_dir metric3d_depth_cam3
"""

import os
import argparse
import glob
import csv

import numpy as np
import cv2 as cv
from tqdm import tqdm
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt


# -------------------------
# CONFIG DEFAULTS
# -------------------------

DEFAULT_DRIVE_ROOT = "2011_09_26_drive_0005_sync"
DEFAULT_CALIB_ROOT = "2011_09_26_calib"

# directory that contains Metric3D depth PNGs for cam3, named e.g. 0000000000_depth.png
DEFAULT_METRIC3D_DIR = "metric3d_depth_cam3"

# where to save all visualisations / CSVs
DEFAULT_OUT_DIR = "final_kitti_metric3d_pipeline_v1_results"

DEFAULT_CAM_ID = 3
DEFAULT_METRIC3D_DEPTH_SCALE = 200.0  # Metric3D: depth_uint16 = depth_m * 200

# LiDAR processing params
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

# RANSAC for 3D translation on centroids
TRANS_RANSAC_ITERS = 500
TRANS_INLIER_THRESH = 1.0  # meters


# -------------------------
# KITTI CALIB HELPERS
# -------------------------

def read_calib_file(path):
    """Read KITTI calib text into dict[str, np.ndarray]."""
    data = {}
    with open(path, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.strip().split(":", 1)
            try:
                data[key] = np.array([float(x) for x in value.strip().split()])
            except ValueError:
                # skip non-numeric stuff like calib_time
                continue
    return data


def make_4x4(rt3x4):
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = rt3x4
    return M


def make_Rrect_4x4(R3):
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R3
    return M


def load_calibration_raw(calib_root, cam_id=3):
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

def load_velodyne_points(bin_path):
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return pts[:, :3]  # xyz only


def roi_filter(points):
    """
    Basic ROI to keep ground candidates (in LiDAR frame).
    This matches the assignment idea of ROI clipping.
    """
    mask = (points[:, 0] > ROI_X_MIN) & (points[:, 0] < ROI_X_MAX)
    mask &= (points[:, 2] > ROI_Z_MIN) & (points[:, 2] < ROI_Z_MAX)
    mask &= (np.abs(points[:, 1]) < ROI_Y_MAX)
    return points[mask], mask


def ransac_plane(points, n_iters=RANSAC_ITERS,
                 dist_thresh=RANSAC_DIST_THRESH,
                 min_inliers=RANSAC_MIN_INLIERS,
                 random_state=0):
    """
    RANSAC plane fit in LiDAR frame.
    Returns:
      n (3,), d (scalar), inlier_mask (M,)
      plane eq: n^T x + d = 0
    """
    rng = np.random.default_rng(random_state)
    M = points.shape[0]
    if M < 3:
        raise ValueError("Not enough points to fit plane")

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
        # enforce "up" direction with positive z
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

    if best_plane is None:
        return None, None, np.zeros(M, dtype=bool)

    n_best, d_best = best_plane

    # refine with SVD on inliers
    if best_inliers.sum() >= 3:
        in_pts = points[best_inliers]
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

    return n_best, d_best, best_inliers


def project_lidar_to_cam_and_image(points_velo, P_rect, R_rect_4,
                                   T_velo_to_cam, img_shape):
    """
    Project LiDAR points to rectified camera and image plane.
    Returns:
      uv (N,2), depth (N,), pts_cam (N,3), valid_mask (N,), inside_mask (N_valid,)
    """
    H, W = img_shape[:2]
    N = points_velo.shape[0]
    pts_h = np.hstack([points_velo, np.ones((N, 1))])  # N,4

    pts_cam = (T_velo_to_cam @ pts_h.T)        # 4xN
    pts_cam = (R_rect_4 @ pts_cam)             # 4xN
    pts_cam = pts_cam[:3, :].T                 # N,3

    Z = pts_cam[:, 2]
    valid = Z > 0.1

    pts_cam = pts_cam[valid]
    Z = Z[valid]

    pts_cam_h = np.hstack([pts_cam, np.ones((pts_cam.shape[0], 1))])
    pts_img = (P_rect @ pts_cam_h.T).T  # N,3
    u = pts_img[:, 0] / pts_img[:, 2]
    v = pts_img[:, 1] / pts_img[:, 2]

    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, Z, pts_cam = u[inside], v[inside], Z[inside], pts_cam[inside]

    uv = np.stack([u, v], axis=1)
    return uv, Z, pts_cam, valid, inside


# -------------------------
# METRIC3D HELPERS
# -------------------------

def load_metric3d_depth(path, depth_scale):
    d = cv.imread(path, cv.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(f"Cannot read Metric3D depth PNG: {path}")

    if d.ndim == 3:
        d = d[:, :, 0]
    depth_m = d.astype(np.float32) / depth_scale
    return depth_m


def backproject_depth_to_3d(depth_m, K, stride=4, max_depth=80.0):
    """
    Back-project depth map to 3D camera frame.
    We subsample pixels by 'stride' to limit point count.
    Returns: pts_cam (M,3), uv (M,2)
    """
    H, W = depth_m.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    xx, yy = np.meshgrid(xs, ys)
    z = depth_m[yy, xx]
    mask = (z > 0.1) & (z < max_depth)

    x = (xx.astype(np.float32) - cx) * z / fx
    y = (yy.astype(np.float32) - cy) * z / fy

    pts_cam = np.stack([x[mask], y[mask], z[mask]], axis=1)
    uv = np.stack([xx[mask], yy[mask]], axis=1).astype(np.float32)
    return pts_cam, uv


# -------------------------
# CLUSTERING & MATCHING
# -------------------------

def cluster_points_dbscan(points, eps, min_samples):
    """
    Run DBSCAN on 3D points.
    Returns labels (M,), where -1 = noise.
    """
    if points.shape[0] == 0:
        return np.zeros((0,), dtype=int)
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(points)
    return labels


def filter_clusters_by_size(points, labels, min_pts, max_pts):
    """
    Keep clusters whose size lies in [min_pts, max_pts].
    Returns filtered points, labels, and mapping old->new cluster ids.
    """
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

    # remap labels to consecutive 0..K-1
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


def compute_cluster_centroids(points, labels):
    """
    Compute centroids for each cluster label >= 0.
    Returns: centroids (K,3), label_list
    """
    centroids = []
    label_list = []
    for l in sorted(np.unique(labels)):
        if l < 0:
            continue
        mask = labels == l
        if mask.sum() == 0:
            continue
        centroids.append(points[mask].mean(axis=0))
        label_list.append(l)
    if not centroids:
        return np.zeros((0, 3)), []
    return np.stack(centroids, axis=0), label_list


def match_centroids(c_lidar, c_m3d, max_dist=3.0):
    """
    Simple nearest-neighbour matching between LiDAR and Metric3D centroids.
    Returns list of index pairs (i_lidar, i_m3d).
    """
    if c_lidar.shape[0] == 0 or c_m3d.shape[0] == 0:
        return []

    matches = []
    for i, p in enumerate(c_lidar):
        diff = c_m3d - p[None, :]
        d = np.linalg.norm(diff, axis=1)
        j = int(np.argmin(d))
        if d[j] < max_dist:
            matches.append((i, j))
    return matches


def ransac_translation_3d(src_pts, tgt_pts, n_iters=TRANS_RANSAC_ITERS,
                          inlier_thresh=TRANS_INLIER_THRESH):
    """
    Estimate translation t such that tgt ≈ src + t
    using RANSAC on centroid pairs.
    src_pts, tgt_pts: (N,3)
    """
    N = src_pts.shape[0]
    if N == 0:
        return np.zeros(3), np.zeros(0, dtype=bool)

    rng = np.random.default_rng(0)
    best_t = np.zeros(3)
    best_inliers = np.zeros(N, dtype=bool)
    best_count = 0

    for _ in range(n_iters):
        if N >= 3:
            idx = rng.choice(N, 3, replace=False)
        else:
            idx = np.arange(N)
        t = (tgt_pts[idx] - src_pts[idx]).mean(axis=0)
        diff = tgt_pts - (src_pts + t[None, :])
        dist = np.linalg.norm(diff, axis=1)
        inliers = dist < inlier_thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_t = t
            best_inliers = inliers

    if best_count > 0:
        t = (tgt_pts[best_inliers] - src_pts[best_inliers]).mean(axis=0)
        return t, best_inliers
    else:
        return best_t, best_inliers


# -------------------------
# VISUALISATION HELPERS
# -------------------------

def make_lidar_overlay(rgb, uv, depth, max_points=8000):
    """
    Draw LiDAR points on RGB, coloured by depth.
    """
    h, w, _ = rgb.shape
    img = rgb.copy()

    mask = (
        (uv[:, 0] >= 0) & (uv[:, 0] < w) &
        (uv[:, 1] >= 0) & (uv[:, 1] < h) &
        (depth > 0)
    )
    uv = uv[mask]
    depth = depth[mask]

    if uv.shape[0] == 0:
        return img

    if uv.shape[0] > max_points:
        idx = np.random.choice(uv.shape[0], max_points, replace=False)
        uv = uv[idx]
        depth = depth[idx]

    d_norm = np.clip((depth - depth.min()) /
                     (depth.max() - depth.min() + 1e-6), 0, 1)
    cmap = cv.applyColorMap((d_norm * 255).astype(np.uint8), cv.COLORMAP_JET)
    cmap = cmap.reshape(-1, 3)

    for (u, v), color in zip(uv.astype(int), cmap):
        cv.circle(img, (u, v), 1, tuple(int(c) for c in color), -1)

    return img


def make_cluster_depth_image(img_shape, uv, depth, labels):
    """
    2D black image of clustered LiDAR points, encoded by depth.
    This is the 'depth map of detected clusters' required by assignment.
    """
    H, W = img_shape[:2]
    canvas = np.zeros((H, W), dtype=np.uint8)
    mask = labels >= 0
    if mask.sum() == 0:
        return canvas

    uv = uv[mask]
    depth = depth[mask]

    depth = np.clip(depth, 0, np.percentile(depth, 98))
    d_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    gray = (255.0 * (1.0 - d_norm)).astype(np.uint8)  # near = bright

    for (u, v), g in zip(uv.astype(int), gray):
        if 0 <= u < W and 0 <= v < H:
            cv.circle(canvas, (u, v), 1, int(g), -1)
    return canvas


# -------------------------
# DEPTH METRICS
# -------------------------

def compute_depth_metrics(all_pairs, plot_path=None):
    """
    all_pairs: (N,2) -> [d_lidar, d_m3d]
    Returns: a, b for linear fit LiDAR ≈ a * Metric3D + b
    Prints metrics before and after alignment and optionally
    saves a before/after alignment scatter plot.
    """
    d_lidar = all_pairs[:, 0]
    d_m3d = all_pairs[:, 1]

    # linear fit
    a, b = np.polyfit(d_m3d, d_lidar, 1)

    diff = d_m3d - d_lidar
    absrel = np.mean(np.abs(diff) / (d_lidar + 1e-8))
    rmse = np.sqrt(np.mean(diff ** 2))

    # after alignment
    d_m3d_aligned = a * d_m3d + b
    diff_aligned = d_m3d_aligned - d_lidar
    absrel_aligned = np.mean(np.abs(diff_aligned) / (d_lidar + 1e-8))
    rmse_aligned = np.sqrt(np.mean(diff_aligned ** 2))

    print("\n========== LiDAR vs Metric3D depth statistics ==========")
    print(f"Num pairs: {all_pairs.shape[0]}")
    print(f"Linear fit (LiDAR ≈ a * Metric3D + b): a = {a:.4f}, b = {b:.4f} m")
    print(f"Before alignment:  AbsRel = {absrel:.4f},  RMSE = {rmse:.4f} m")
    print(f"After  alignment:  AbsRel = {absrel_aligned:.4f}, "
          f"RMSE = {rmse_aligned:.4f} m")
    print("=========================================================\n")

    if plot_path is not None:
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.scatter(d_m3d, d_lidar, s=1)
        xs = np.linspace(d_m3d.min(), d_m3d.max(), 100)
        plt.plot(xs, a * xs + b, 'r')
        plt.xlabel("Metric3D depth (m)")
        plt.ylabel("LiDAR depth (m)")
        plt.title("Before alignment")

        plt.subplot(1, 2, 2)
        plt.scatter(d_m3d_aligned, d_lidar, s=1)
        xs2 = np.linspace(d_lidar.min(), d_lidar.max(), 100)
        plt.plot(xs2, xs2, 'g')
        plt.xlabel("Aligned Metric3D depth (m)")
        plt.ylabel("LiDAR depth (m)")
        plt.title("After alignment")

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()

    return a, b


# -------------------------
# MAIN PIPELINE
# -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Final KITTI LiDAR + Metric3D pipeline "
                    "(ground plane, clustering, fusion)."
    )
    parser.add_argument("--drive_root", type=str, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--calib_root", type=str, default=DEFAULT_CALIB_ROOT)
    parser.add_argument("--metric3d_dir", type=str, default=DEFAULT_METRIC3D_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cam_id", type=int, default=DEFAULT_CAM_ID)
    parser.add_argument("--metric3d_scale", type=float,
                        default=DEFAULT_METRIC3D_DEPTH_SCALE)
    parser.add_argument("--max_frames", type=int, default=-1)
    args = parser.parse_args()

    img_dir = os.path.join(args.drive_root, f"image_0{args.cam_id}", "data")
    velo_dir = os.path.join(args.drive_root, "velodyne_points", "data")
    os.makedirs(args.out_dir, exist_ok=True)
    depth_out_dir = os.path.join(args.out_dir, "depth_maps")
    overlay_out_dir = os.path.join(args.out_dir, "overlays")
    os.makedirs(depth_out_dir, exist_ok=True)
    os.makedirs(overlay_out_dir, exist_ok=True)

    # CSV paths
    summary_csv_path = os.path.join(args.out_dir, "frame_summary.csv")
    cluster_csv_path = os.path.join(args.out_dir, "cluster_centroids.csv")

    # load KITTI calibration
    P_rect, R_rect_4, T_velo_to_cam, K = load_calibration_raw(
        args.calib_root, args.cam_id
    )

    # collect Metric3D depth files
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

    all_pairs = []

    # open CSVs
    with open(summary_csv_path, "w", newline="") as sf, \
            open(cluster_csv_path, "w", newline="") as cf:

        summary_writer = csv.writer(sf)
        cluster_writer = csv.writer(cf)

        summary_writer.writerow([
            "frame_id",
            "num_pts_total",
            "num_pts_roi",
            "num_ground_inliers",
            "num_non_ground",
            "num_clusters_kept",
            "min_cluster_size",
            "max_cluster_size",
            "mean_cluster_size"
        ])

        cluster_writer.writerow([
            "frame_id",
            "pair_index",
            "lidar_cluster_index",
            "metric3d_cluster_index",
            "lidar_cx", "lidar_cy", "lidar_cz",
            "m3d_cx", "m3d_cy", "m3d_cz",
            "delta_x", "delta_y", "delta_z",
            "tx_est", "ty_est", "tz_est",
            "is_inlier"
        ])

        for depth_path in tqdm(depth_files, desc="Processing frames"):
            base = os.path.basename(depth_path)
            frame_id = base.split("_")[0]  # 0000000123_depth -> 0000000123

            rgb_path = os.path.join(img_dir, f"{frame_id}.png")
            velo_path = os.path.join(velo_dir, f"{frame_id}.bin")
            if not (os.path.exists(rgb_path) and os.path.exists(velo_path)):
                continue

            # --- load data ---
            rgb = cv.imread(rgb_path, cv.IMREAD_COLOR)
            rgb = cv.cvtColor(rgb, cv.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]

            lidar_xyz = load_velodyne_points(velo_path)
            m3d_depth = load_metric3d_depth(depth_path, args.metric3d_scale)

            # --- ground plane segmentation in LiDAR frame ---
            ground_cand, roi_mask = roi_filter(lidar_xyz)
            if ground_cand.shape[0] < 3:
                continue

            n_lidar, d_lidar, inliers_ground = ransac_plane(
                ground_cand, n_iters=RANSAC_ITERS,
                dist_thresh=RANSAC_DIST_THRESH,
                min_inliers=RANSAC_MIN_INLIERS
            )
            if n_lidar is None:
                continue

            # expand ground / non-ground to all ROI points
            full_mask_ground = np.zeros(lidar_xyz.shape[0], dtype=bool)
            full_mask_ground[roi_mask] = inliers_ground

            non_ground_mask = ~full_mask_ground
            non_ground_pts = lidar_xyz[non_ground_mask]

            # --- project LiDAR to camera & image ---
            uv_all, depth_all, pts_cam_all, valid_mask, inside_mask = \
                project_lidar_to_cam_and_image(
                    lidar_xyz, P_rect, R_rect_4, T_velo_to_cam, rgb.shape
                )

            # align masks with uv_all
            valid_indices = np.where(valid_mask)[0][inside_mask]
            non_ground_mask_proj = non_ground_mask[valid_indices]

            uv_non_ground = uv_all[non_ground_mask_proj]
            depth_non_ground = depth_all[non_ground_mask_proj]
            pts_cam_non_ground = pts_cam_all[non_ground_mask_proj]

            # --- cluster non-ground LiDAR points in 3D (camera frame) ---
            lidar_labels = cluster_points_dbscan(
                pts_cam_non_ground, LIDAR_DBSCAN_EPS, LIDAR_DBSCAN_MIN_SAMPLES
            )

            # Filter clusters by size and remap labels so that
            # uv, depth, and labels all have the SAME length.
            unique_labels = [l for l in np.unique(lidar_labels) if l != -1]
            keep_mask = np.zeros_like(lidar_labels, dtype=bool)
            remapped_labels = np.full_like(lidar_labels, -1)

            new_id = 0
            for l in sorted(unique_labels):
                idx = (lidar_labels == l)
                count = int(idx.sum())
                if CLUSTER_MIN_POINTS <= count <= CLUSTER_MAX_POINTS:
                    keep_mask |= idx
                    remapped_labels[idx] = new_id
                    new_id += 1

            # points / uv / depth AFTER size filtering
            pts_lidar_clust = pts_cam_non_ground[keep_mask]
            uv_lidar_clust = uv_non_ground[keep_mask]
            depth_lidar_clust = depth_non_ground[keep_mask]
            lidar_labels_f = remapped_labels[keep_mask]

            # cluster stats for summary CSV
            if pts_lidar_clust.shape[0] > 0:
                kept_labels = [l for l in np.unique(lidar_labels_f) if l >= 0]
                cluster_sizes = [
                    int((lidar_labels_f == l).sum()) for l in kept_labels
                ]
                num_clusters_kept = len(cluster_sizes)
                min_cluster_size = int(np.min(cluster_sizes))
                max_cluster_size = int(np.max(cluster_sizes))
                mean_cluster_size = float(np.mean(cluster_sizes))
            else:
                num_clusters_kept = 0
                min_cluster_size = max_cluster_size = mean_cluster_size = 0.0

            # --- 2D black depth map of detected clusters ---
            depth_img = make_cluster_depth_image(
                img_shape=rgb.shape,
                uv=uv_lidar_clust,
                depth=depth_lidar_clust,
                labels=lidar_labels_f
            )
            cv.imwrite(
                os.path.join(depth_out_dir, f"{frame_id}_clusters_depth.png"),
                depth_img
            )

            # --- Metric3D 3D point cloud (camera frame) ---
            m3d_pts_cam, _ = backproject_depth_to_3d(m3d_depth, K, stride=4)

            m3d_labels = cluster_points_dbscan(
                m3d_pts_cam, M3D_DBSCAN_EPS, M3D_DBSCAN_MIN_SAMPLES
            )
            m3d_pts_clust, m3d_labels_f, _ = filter_clusters_by_size(
                m3d_pts_cam, m3d_labels,
                CLUSTER_MIN_POINTS, CLUSTER_MAX_POINTS
            )

            # --- cluster centroids & translation estimation ---
            c_lidar, _ = compute_cluster_centroids(
                pts_lidar_clust, lidar_labels_f
            )
            c_m3d, _ = compute_cluster_centroids(
                m3d_pts_clust, m3d_labels_f
            )

            matches = match_centroids(c_lidar, c_m3d, max_dist=5.0)
            t_est = np.zeros(3)
            inliers = np.zeros(len(matches), dtype=bool)

            if matches:
                src = np.stack([c_lidar[i] for (i, _) in matches], axis=0)
                tgt = np.stack([c_m3d[j] for (_, j) in matches], axis=0)
                t_est, inliers = ransac_translation_3d(src, tgt)
                num_in = int(inliers.sum())
                print(
                    f"[frame {frame_id}] matched {len(matches)} clusters, "
                    f"inliers for translation: {num_in}, t = {t_est}"
                )

                # per-cluster centroid CSV rows
                for m_idx, (i_lid, j_m3d) in enumerate(matches):
                    c_lid = src[m_idx]
                    c_m = tgt[m_idx]
                    delta = c_m - c_lid
                    cluster_writer.writerow([
                        frame_id,
                        m_idx,
                        i_lid,
                        j_m3d,
                        c_lid[0], c_lid[1], c_lid[2],
                        c_m[0], c_m[1], c_m[2],
                        delta[0], delta[1], delta[2],
                        t_est[0], t_est[1], t_est[2],
                        int(inliers[m_idx])
                    ])

            # --- LiDAR vs Metric3D depth pairs (for metrics) ---
            # sample Metric3D depth at all LiDAR pixels
            u_int = uv_all[:, 0].astype(int)
            v_int = uv_all[:, 1].astype(int)
            depth_m3d_at_lidar = m3d_depth[v_int, u_int]
            valid_pairs = depth_m3d_at_lidar > 0
            if valid_pairs.sum() > 0:
                pairs = np.stack(
                    [depth_all[valid_pairs],
                     depth_m3d_at_lidar[valid_pairs]],
                    axis=1
                )
                all_pairs.append(pairs)

            # --- RGB overlay of LiDAR points (depth coloured) ---
            overlay = make_lidar_overlay(rgb, uv_all, depth_all)
            cv.imwrite(
                os.path.join(overlay_out_dir, f"{frame_id}_fusion.png"),
                cv.cvtColor(overlay, cv.COLOR_RGB2BGR)
            )

            # --- frame-level summary CSV row ---
            summary_writer.writerow([
                frame_id,
                int(lidar_xyz.shape[0]),
                int(ground_cand.shape[0]),
                int(inliers_ground.sum()),
                int(non_ground_pts.shape[0]),
                int(num_clusters_kept),
                int(min_cluster_size),
                int(max_cluster_size),
                float(mean_cluster_size),
            ])

    # global depth metrics
    if all_pairs:
        all_pairs = np.concatenate(all_pairs, axis=0)
        compute_depth_metrics(
            all_pairs,
            plot_path=os.path.join(args.out_dir, "depth_alignment.png")
        )
    else:
        print("No valid LiDAR–Metric3D depth correspondences found.")


if __name__ == "__main__":
    main()
