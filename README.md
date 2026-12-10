# 3D Reconstruction from Stereo Images

**Author:** Anushka Jain  
**Institution:** Dr. Vishwanath Karad MIT World Peace University, Pune, India  

## Overview
A classical computer vision pipeline built in **Python**, **NumPy**, and **OpenCV** that reconstructs sparse and dense 3D scene geometry from calibrated stereo image pairs using epipolar geometry, triangulation, stereo rectification, and disparity-to-depth estimation.

## Reconstruction Pipeline

1. **Normalized Eight-Point Algorithm & Fundamental Matrix ($F$):**
   - Normalizes pixel coordinates via similarity transform $T$ for numerical stability.
   - Solves the homogeneous linear system via Singular Value Decomposition (SVD) and enforces the $\text{rank}(F) = 2$ constraint by zeroing the smallest singular value, followed by non-linear refinement.
2. **Essential Matrix ($E$) & Camera Projection Matrices:**
   - Computes $E = K_2^\top F K_1$ using known camera intrinsics $K_1, K_2$ to capture relative camera rotation and translation.
3. **Epipolar Correspondence Matching:**
   - Projects keypoints from Image 1 onto epipolar lines $l = F \mathbf{x}_1$ in Image 2 and locates optimal correspondences via Sum of Squared Differences (SSD) patch matching.
4. **Linear Triangulation & Reprojection Verification:**
   - Recovers 3D coordinates $\mathbf{X} \in \mathbb{R}^3$ via homogeneous SVD triangulation across projection matrices $P_1, P_2$ and verifies reprojection error on the source image.
5. **Stereo Rectification, Disparity & Metric Depth Estimation:**
   - Aligns epipolar lines horizontally, computes stereo disparity maps, converts disparity into metric depth ($Z$), and renders the reconstructed 3D geometry in **Matplotlib** and **Open3D**.

## Results & Visualisations

| Epipolar Lines | Epipolar Correspondences |
| :---: | :---: |
| ![Epipolar Lines](assets/epipolar_lines.png) | ![Epipolar Correspondences](assets/epipolar_correspondences.png) |

| Reprojection Verification | Multi-Angle Sparse 3D Point Cloud |
| :---: | :---: |
| ![Reprojection on Image 1](assets/reprojection.png) | ![3D Reconstruction Views](assets/point_cloud_views.png) |

| Rectified Stereo Pair | Disparity & Metric Depth Map |
| :---: | :---: |
| ![Rectified Images](assets/rectified_images.png) | ![Disparity Map](assets/disparity_map.png) |

| Metric Depth ($Z$) | Open3D Point Cloud Render |
| :---: | :---: |
| ![Depth Map](assets/depth_map.png) | ![Open3D Render](assets/open3d_render.png) |

## Tech Stack
- **Language:** Python 3
- **Core Libraries:** NumPy, OpenCV (`cv2`), Matplotlib, Open3D

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd 3D-Reconstruction-from-Stereo-Images
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy opencv-python matplotlib open3d
   ```

3. **Run the pipeline:**
   ```bash
   python main.py
   ```
   *(Update `main.py` with your main script filename if named differently.)*

## Future Improvements
- Replacing patch-based SSD matching with learned or scale-invariant feature descriptors (SIFT/ORB) for wider baseline pairs.
- Multi-view bundle adjustment refinement and dense Multi-View Stereo (MVS) / neural radiance field reconstruction.

## License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
