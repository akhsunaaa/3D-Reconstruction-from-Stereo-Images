# 3D Reconstruction from Stereo Images <img src = "https://count.getloli.com/@3D-Reconstruction-from-Stereo-Im?theme=3d-num&padding=7&offset=0&align=bottom&scale=0.4&pixelated=1&darkmode=0">

**Author:** Anushka Jain  
**Institution:** Dr. Vishwanath Karad MIT World Peace University, Pune, India

## Overview

A classical computer vision pipeline built using **Python**, **NumPy**, **SciPy**, and **OpenCV** to reconstruct sparse and dense 3D scene geometry from calibrated stereo image pairs.

Using the Middlebury MVS Temple dataset, the project explores fundamental concepts in stereo vision, including epipolar geometry, feature correspondence, camera projection, triangulation, stereo rectification, and disparity-based depth estimation.

The pipeline progresses from sparse 3D point reconstruction to dense depth estimation and 3D scene visualisation using Matplotlib and Open3D.

## Reconstruction Pipeline

1. **Normalized Eight-Point Algorithm & Fundamental Matrix ($F$):**
   - Normalizes pixel coordinates using similarity transformation matrices ($T$) for numerical stability.
   - Constructs and solves the homogeneous linear system using Singular Value Decomposition (SVD).
   - Enforces the $\text{rank}(F) = 2$ constraint by setting the smallest singular value to zero.
   - Refines the estimated Fundamental Matrix using Powell optimization.

2. **Essential Matrix ($E$) & Camera Projection Matrices:**
   - Computes $E = K_2^\top F K_1$ using camera intrinsic matrices $K_1$ and $K_2$.
   - Extracts the relative camera rotation and translation from the Essential Matrix.
   - Constructs camera projection matrices for subsequent triangulation.

3. **Epipolar Correspondence Matching:**
   - Projects keypoints from Image 1 onto corresponding epipolar lines $l = F\mathbf{x}_1$ in Image 2.
   - Searches for matching image patches along the epipolar lines.
   - Identifies candidate correspondences using Sum of Squared Differences (SSD) patch matching.

4. **Linear Triangulation & Reprojection Verification:**
   - Recovers 3D coordinates $\mathbf{X} \in \mathbb{R}^3$ through homogeneous SVD triangulation using projection matrices $P_1$ and $P_2$.
   - Projects reconstructed 3D points back into the image plane.
   - Verifies reconstruction accuracy through reprojection.

5. **Stereo Rectification, Disparity & Depth Estimation:**
   - Rectifies the stereo image pair to align corresponding epipolar lines horizontally.
   - Computes dense disparity maps using stereo block matching.
   - Estimates depth from disparity using the stereo depth relationship.
   - Generates and visualises dense 3D geometry using Matplotlib and Open3D.

   **Note:** Metric depth estimation currently uses scaled camera parameter placeholders. Physically accurate depth reconstruction requires calibrated camera intrinsics and the actual stereo baseline.

## Results & Visualisations

### Epipolar Geometry

| Epipolar Lines | Epipolar Correspondences |
|:---:|:---:|
| ![Epipolar Lines](assets/epipolar_lines.png) | ![Epipolar Correspondences](assets/epipolar_correspondences.png) |

### Sparse 3D Reconstruction

| Reprojection Verification | Multi-Angle Sparse 3D Point Cloud |
|:---:|:---:|
| ![Reprojection on Image 1](assets/reprojection.png) | ![3D Reconstruction Views](assets/3d_reconstruction_views.png) |

### Stereo Rectification & Disparity

| Rectified Stereo Pair | Disparity Map |
|:---:|:---:|
| ![Rectified Images](assets/rectified_images.png) | ![Disparity Map](assets/disparity_map.png) |

### Dense Depth & Reconstruction

| Depth Map | Dense 3D Point Cloud |
|:---:|:---:|
| ![Depth Map](assets/depth_map.png) | ![Dense 3D Point Cloud](assets/dense_point_cloud.png) |

### Surface Reconstruction

| Open3D Surface Mesh |
|:---:|
| ![Open3D Render](assets/open3d_render.png) |

## Tech Stack

- **Language:** Python 3
- **Numerical Computing:** NumPy, SciPy
- **Computer Vision:** OpenCV (`cv2`)
- **Optimisation:** SciPy (Powell optimization)
- **Visualisation:** Matplotlib
- **3D Processing & Rendering:** Open3D

## Dataset

**Middlebury Multi-View Stereo (MVS) – Temple Dataset**

The project uses stereo imagery from the Temple dataset to explore geometric reconstruction and stereo depth estimation.

Dataset reference: [Middlebury Stereo Vision](https://vision.middlebury.edu/)

## Project Structure

```text
3D-Reconstruction-from-Stereo-Images/
│
├── assets/                   # Reconstruction visualisations
├── data/                     # Stereo image dataset
├── 3D Reconstruction from 2D Images.pdf
├── main.py                   # Main reconstruction pipeline
├── requirements.txt          # Python dependencies
├── README.md
└── LICENSE
```

## Setup & Usage

### Prerequisites

- Python 3
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/akhsunaaa/3D-Reconstruction-from-Stereo-Images.git

cd 3D-Reconstruction-from-Stereo-Images
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

```bash
python main.py
```

## Future Improvements

- Incorporating actual calibrated focal length ($K_1[1,1]$) and physical stereo baseline ($\|c_1-c_2\|$) instead of scaled placeholders for metric depth estimation.
- Exploring more robust feature descriptors such as SIFT and ORB to improve correspondence matching across wider-baseline stereo pairs.
- Implementing multi-view bundle adjustment for improved camera pose and 3D point refinement.
- Exploring dense Multi-View Stereo (MVS) and neural reconstruction approaches such as Neural Radiance Fields (NeRF).

## Documentation

For a detailed explanation of the mathematical foundations, implementation, and experimental results, refer to the project report:

[**3D Reconstruction from 2D Images – Project Report**](3D%20Reconstruction%20from%202D%20Images.pdf)

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
