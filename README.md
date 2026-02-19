# 🚗 Robust LiDAR--Monocular Depth Fusion

## Online Depth-Scale Adaptation on KITTI

> Correcting monocular depth scale & bias using sparse LiDAR supervision
> --- without retraining.

------------------------------------------------------------------------

## 🧠 Motivation

Monocular depth estimation networks (e.g., Metric3D) generate dense
depth maps but suffer from:

-   Scale ambiguity\
-   Systematic bias\
-   Domain shift\
-   Temporal instability

LiDAR sensors provide sparse but metrically accurate depth.

💡 **Core Idea:**\
Use sparse LiDAR correspondences to continuously correct monocular depth
scale and bias in a robust, online manner --- without retraining the
network.

------------------------------------------------------------------------

# 🏗 System Overview

This project implements a complete **LiDAR--Monocular depth fusion
pipeline** evaluated on the KITTI raw dataset.

Two pipelines are implemented:

------------------------------------------------------------------------

# 1️⃣ Baseline: Global Affine Depth Alignment

For each frame:

-   ROI filtering of LiDAR points\
-   Ground-plane detection using RANSAC\
-   Separation of ground / non-ground\
-   DBSCAN clustering of non-ground points\
-   Projection of LiDAR points into camera frame\
-   Sampling Metric3D depth at LiDAR pixel locations\
-   Global affine fit:

d_LiDAR ≈ a · d_Metric3D + b

## 📊 Baseline Results

  Metric     Before Alignment   After Alignment
  ---------- ------------------ -----------------
  AbsRel     3.81               **0.14**
  RMSE (m)   68.8               **5.16**

✔ Large error reduction\
❌ No outlier robustness\
❌ No temporal consistency

------------------------------------------------------------------------

# 2️⃣ Upgraded: Online Depth-Scale Adaptation 🔥

The upgraded pipeline introduces robust and temporally stable online
correction.

## ✅ Key Improvements

-   Non-ground correspondences only\
-   Per-frame robust RANSAC affine fitting\
-   Train/validation split per frame\
-   Held-out evaluation gating\
-   Exponential Moving Average (EMA) smoothing\
-   Log-depth fallback fitting\
-   Median-ratio fallback\
-   Online extrinsic refinement diagnostics

Online model:

d_aligned = a_EMA · d_Metric3D + b_EMA

------------------------------------------------------------------------

## 📊 Upgraded Performance

  Metric     Raw Metric3D   Aligned (EMA)
  ---------- -------------- ---------------
  AbsRel     3.58           **0.131**
  RMSE (m)   25.83          **5.67**

Final learned parameters:

a_EMA = 0.221158\
b_EMA = -0.351732

✔ Robust to outliers\
✔ Temporally stable\
✔ No retraining required\
✔ Suitable for real-time deployment

------------------------------------------------------------------------

# 🔬 Technical Components

## 🟢 Geometry & Segmentation

-   KITTI calibration loading\
-   LiDAR → camera projection\
-   RANSAC ground plane detection\
-   SVD plane refinement\
-   DBSCAN object clustering

## 🟢 Robust Depth Alignment

-   RANSAC affine fitting\
-   Train/validation split\
-   Held-out AbsRel & RMSE evaluation\
-   Gated EMA updates\
-   Log-depth fallback\
-   Median-ratio fallback

## 🟢 Extrinsic Refinement Diagnostics (Not applied)

-   Centroid matching with distance & size gates\
-   RANSAC rigid transform (Umeyama)\
-   Rotation magnitude monitoring\
-   Translation monitoring\
-   Step clamping\
-   Quaternion smoothing

⚠️ Calibration parameters are never overwritten --- diagnostics only.

------------------------------------------------------------------------

# 📂 Project Structure

fusion_vis/ ├── depth_maps/ ├── overlays/ ├── logs/ ├── plots/ └──
final_kitti_metric3d_pipeline_upgraded.py

------------------------------------------------------------------------

# ▶️ Installation

pip install numpy opencv-python scikit-learn matplotlib tqdm

------------------------------------------------------------------------

# ▶️ How to Run

python final_kitti_metric3d_pipeline_upgraded.py\
--drive_root 2011_09_26_drive_0005_sync\
--calib_root 2011_09_26_calib\
--metric3d_dir metric3d_depth_cam3\
--out_dir fusion_vis\
--max_frames 200\
--save_aligned_overlay

------------------------------------------------------------------------

# 🎯 Key Insight

Most monocular depth errors originate from:

**Scale and bias mismatch --- not geometric structure errors.**

Sparse LiDAR supervision combined with robust estimation and temporal
filtering is sufficient to correct them.

------------------------------------------------------------------------

# 👤 Author

Mohammed El Amine Hoceini\
MSc Autonomous Systems -- ELTE University\
Computer Vision • Sensor Fusion • Autonomous Systems
