import os
import zipfile
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from mpl_toolkits.mplot3d import Axes3D
import open3d as o3d


'''
Part 1 : Sparse reconstruction
    1. Imports and Setup
    2. Load Data
    3. Refine Fundamental Matrix
    4. Compute Fundamental Matrix (Eight-Point Algorithm)
    5. Epipolar Correspondence Matching
    6. Compute Essential Matrix
    7. Generate Candidate Camera Projection Matrices
    8. Triangulate 3D Points
    9. Visualize Reconstructed 3D Points
    10. Execution
'''



# with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#     zip_ref.extractall(extract_dir)
# os.chdir(extract_dir)

# print("Files extracted to:", os.getcwd())

# Load images and correspondence data
data = np.load("./data/some_corresp.npz")
pts1, pts2 = data['pts1'], data['pts2']
temple_coords = np.load("./data/temple_coords.npz")["pts1"]
intrinsics = np.load("./data/intrinsics.npz")
K1, K2 = intrinsics['K1'], intrinsics['K2']
M = max(640, 480)

im1 = cv2.imread("./data/im1.png")
im2 = cv2.imread("./data/im2.png")


def refineF(F, pts1, pts2):
    def objective(f):
        F = f.reshape(3, 3)
        ones = np.ones((pts1.shape[0], 1))
        pts1_h = np.hstack((pts1, ones))
        pts2_h = np.hstack((pts2, ones))
        Fx1 = F @ pts1_h.T
        Ftx2 = F.T @ pts2_h.T
        x2Fx1 = np.sum(pts2_h * Fx1.T, axis=1)
        dists = x2Fx1**2 / (Fx1[0]**2 + Fx1[1]**2 + Ftx2[0]**2 + Ftx2[1]**2)
        return np.sum(dists)
    return minimize(objective, F.flatten(), method='Powell').x.reshape(3, 3)


# Implementing the 8 Point Algorithm to compute the fundamental matrix F from 2D point correspondences

def eight_point(pts1, pts2, M):
    T = np.array([[1/M, 0, 0],
                  [0, 1/M, 0],
                  [0, 0, 1]])
    pts1_h = np.hstack((pts1, np.ones((pts1.shape[0], 1))))
    pts2_h = np.hstack((pts2, np.ones((pts2.shape[0], 1))))
    pts1_norm = (T @ pts1_h.T).T
    pts2_norm = (T @ pts2_h.T).T

    A = np.array([
        [x1*x2, x1*y2, x1, y1*x2, y1*y2, y1, x2, y2, 1]
        for (x1, y1, _), (x2, y2, _) in zip(pts1_norm, pts2_norm)
    ])

    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    U, S, Vt = np.linalg.svd(F)
    S[2] = 0  # Set the last singular value to zero
    F_rank2 = U @ np.diag(S) @ Vt
    F_refined = refineF(F_rank2, pts1_norm[:, :2], pts2_norm[:, :2])
    F_final = T.T @ F_refined @ T
    print("Estimated Fundamental Matrix:\n", F_final)
    return F_final

F = eight_point(pts1, pts2, M)


# Epipolar line visualization
def draw_epipolar_lines(im1, im2, F, pts1, sample_count=10):
    import random
    im1_copy = im1.copy()
    im2_copy = im2.copy()
    pts1 = pts1.astype(int)
    h, w = im2.shape[:2]
    
    indices = random.sample(range(len(pts1)), sample_count)
    selected_pts = pts1[indices]
    
    for (x, y) in selected_pts:
        l = F @ np.array([x, y, 1])
        a, b, c = l
        x0, x1 = 0, w
        y0 = int((-c - a * x0) / b)
        y1 = int((-c - a * x1) / b)
        
        im1_copy = cv2.circle(im1_copy, (x, y), 5, (0, 255, 0), -1)
        im2_copy = cv2.line(im2_copy, (x0, y0), (x1, y1), (0, 0, 255), 1)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(cv2.cvtColor(im1_copy, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Selected Points in Image 1")
    axs[1].imshow(cv2.cvtColor(im2_copy, cv2.COLOR_BGR2RGB))
    axs[1].set_title("Epipolar Lines in Image 2")
    plt.tight_layout()
    plt.show()
draw_epipolar_lines(im1, im2, F, temple_coords)


# Epipolar Correspondence: For each point in im1, uses the epipolar constraint to search for the matching point in im2, comparing patches using Sum of Squared Differences (SSD).

def epipolar_correspondances(im1, im2, F, pts1, window_size=5):
    im1_gray = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    im2_gray = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    pts2 = []
    
    for (x1, y1) in pts1:
        l = F @ np.array([x1, y1, 1])
        patch1 = im1_gray[int(y1) - window_size:int(y1) + window_size + 1,
                          int(x1) - window_size:int(x1) + window_size + 1]
        best_match = (0, 0)  # Default value to avoid None
        min_ssd = float('inf')
        
        for y2 in range(int(y1 - 10), int(y1 + 10)):
            a, b, c = l
            if abs(a) < 1e-5: continue
            x2 = int(round(-(b*y2 + c) / a))
            
            if (x2 - window_size < 0 or y2 - window_size < 0 or
                x2 + window_size >= im2_gray.shape[1] or y2 + window_size >= im2_gray.shape[0]):
                continue
            
            patch2 = im2_gray[y2 - window_size:y2 + window_size + 1,
                              x2 - window_size:x2 + window_size + 1]
            
            ssd = np.sum((patch1 - patch2) ** 2)
            if ssd < min_ssd:
                min_ssd = ssd
                best_match = (x2, y2)
                
        pts2.append(best_match)
    return np.array(pts2)

matched_pts2 = epipolar_correspondances(im1, im2, F, temple_coords)

# Match Visualization
print("Matched Points Shape:\n", matched_pts2.shape)
def show_correspondances(im1, im2, pts1, pts2):
    im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB)
    im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2RGB)
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = im1
    canvas[:h2, w1:] = im2
    
    for (x1, y1), (x2, y2) in zip(pts1, pts2):
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2 + w1), int(y2))
        color = tuple(np.random.randint(0, 255, size=3).tolist())
        cv2.circle(canvas, pt1, 4, color, -1)
        cv2.circle(canvas, pt2, 4, color, -1)
        cv2.line(canvas, pt1, pt2, color, 1)
        
    plt.figure(figsize=(12, 6))
    plt.imshow(canvas)
    plt.axis('off')
    plt.title("Epipolar Correspondences")
    plt.show()
    
show_correspondances(im1, im2, temple_coords, matched_pts2)


# Calculating the Essential Matrix E from the Fundamental Matrix F and the camera intrinsics K1, K2

def essential_matrix(F, K1, K2):
    E = K2.T @ F @ K1
    print("Estimated Essential Matrix:\n", E)
    return E

E = essential_matrix(F, K1, K2)


# Deriving 4 possible extrinsic matrices (rotation and translation) from the essential matrix E.
# Only one gives the correct 3D configuration.

def camera2(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U *= -1
    if np.linalg.det(Vt) < 0: Vt *= -1
    W = np.array([[0, -1, 0],
                  [1, 0, 0],
                  [0, 0, 1]])
    return np.stack([
        np.hstack((U @ W @ Vt, U[:, 2:3])),
        np.hstack((U @ W @ Vt, -U[:, 2:3])),
        np.hstack((U @ W.T @ Vt, U[:, 2:3])),
        np.hstack((U @ W.T @ Vt, -U[:, 2:3]))
    ], axis=1)
    
    
# Converts 2D correspondences and projection matrices into 3D world coordinates using linear triangulation.

def triangulate(pts1, pts2, P1, P2):
    pts3d = []
    for i in range(len(pts1)):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]
        A = np.array([x1 * P1[2] - P1[0],
                      y1 * P1[2] - P1[1],
                      x2 * P2[2] - P2[0],
                      y2 * P2[2] - P2[1]
                      ])
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1] / Vt[-1][3]
        pts3d.append(X[:3])
    return np.array(pts3d)

P1 = K1 @ np.hstack((np.eye(3), np.zeros((3, 1))))
M2s = camera2(E)

for i in range(4):
    P2 = K2 @ M2s[:, :, i]
    pts3d = triangulate(temple_coords, matched_pts2, P1, P2)
    if np.all(pts3d[:, 2] > 0):
        best_P2 = P2
        best_pts3d = pts3d
        print(f"P2 found at index {i}")
        break
    
np.savez("extrinsics.npz", M2=best_P2)


# Reprojection visualisation

def show_reprojection_error(P, pts3d, original_pts, image, title = "Reprojection Error"):
    proj = P @ np.hstack((pts3d, np.ones((pts3d.shape[0], 1)))).T
    proj /= proj[2]
    proj = proj[:2].T
    
    image = image.copy()
    for (x1, y1), (x2, y2) in zip(original_pts, proj):
        x2, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.circle(image, (x1, y1), 3, (0, 255, 0), -1)
        cv2.circle(image, (x2, y2), 3, (255, 0, 0), -1)
        cv2.line(image, (x1, y1), (x2, y2), (0, 255, 255), 1)
        
    plt.figure(figsize=(10, 5))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()
    
show_reprojection_error(P1, best_pts3d, temple_coords, im1, "Reprojection on Image 1")


# Visulaising the reconstructed 3D points from three different camera angles (0, 45, 90)

def plot_3d_views(points3d):
    fig = plt.figure(figsize=(15, 5))
    for i, angle in enumerate([0, 45, 90]):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        ax.scatter(points3d[:, 0], points3d[:, 1], points3d[:, 2], c='b', s=1, marker='o', alpha = 0.8)
        ax.view_init(elev=10, azim=angle)
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')
        ax.set_zlabel('Z-axis')
        ax.set_title(f'View Angle: {angle}\u00b0')
    plt.suptitle('3D Reconstruction Views')
    plt.tight_layout()
    plt.show()
    
plot_3d_views(best_pts3d)

'''
Part 2: Dense Reconstruction
    1. Load Intrinsics and Extrinsics
    2. Stereo Rectification
    3. Compute Disparity Map (Block Matching with SSD)
    4. Visualize Disparity Map
    5. Compute Depth Map from Disparity
    6. Visualize Depth Map
    7. Generate 3D Point Cloud from Depth
    8. Visualize Dense 3D Point Cloud
    9. Export Point Cloud to .ply File
    10. Download Point Cloud File
'''


# Load intrinsics and extrinsics
intrinsics = np.load("./data/intrinsics.npz")
K1, K2 = intrinsics['K1'], intrinsics['K2']
R1 = np.eye(3)
t1 = np.zeros((3, 1))
M2 = np.load("extrinsics.npz")["M2"]
R2, t2 = M2[:, :3], M2[:, 3:]

def rectify_pair(K1, K2, R1, R2, t1, t2):
    R1_rect, R2_rect, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(cameraMatrix1=K1, distCoeffs1=None, cameraMatrix2=K2, distCoeffs2=None, imageSize = (640, 480), R=R2 @ R1.T, T=(t2 - t1).reshape(3), flags = cv2.CALIB_ZERO_DISPARITY, alpha=0)
    
    return K1, K2, R1_rect, R2_rect, t1, t2

K1r, K2r, R1r, R2r, t1r, t2r = rectify_pair(K1, K2, R1, R2, t1, t2)
np.savez("rectify.npz", K1=K1r, K2=K2r, R1=R1r, R2=R2r, t1=t1r, t2=t2r)
print("Rectification completed and saved to rectify.npz")

# Load Images
im1 = cv2.imread("./data/im1.png")
im2 = cv2.imread("./data/im2.png")

# Visualize Rectified Images Side by Side
# Generate rectification maps

map1x, map1y = cv2.initUndistortRectifyMap(K1, None, R1r, K1r, (640, 480), cv2.CV_32FC1)
map2x, map2y = cv2.initUndistortRectifyMap(K2, None, R2r, K2r, (640, 480), cv2.CV_32FC1)

# Remap the original images
im1_rect = cv2.remap(im1, map1x, map1y, cv2.INTER_LINEAR)
im2_rect = cv2.remap(im2, map2x, map2y, cv2.INTER_LINEAR)

concat_rectified = np.hstack((im1_rect, im2_rect))
plt.figure(figsize=(12, 6))
plt.imshow(cv2.cvtColor(concat_rectified, cv2.COLOR_BGR2RGB))
plt.title("Rectified Images")
plt.axhline(y=120, color='yellow', linestyle='--')
plt.axhline(y=240, color='cyan', linestyle='--')
plt.axhline(y=360, color='magenta', linestyle='--')
plt.axis('off')
plt.show()


# Displaying disparity map where brighter pixels indicate closer objects

def get_disparity(im1, im2, max_disp, win_size):
    im1_gray = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    im2_gray = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)
    h, w = im1_gray.shape
    dispM = np.zeros((h, w), dtype=np.float32)
    half = win_size // 2
    
    for y in range(half, h - half):
        for x in range(half + max_disp, w - half):
            best_offset = 0
            min_ssd = float('inf')
            patch1 = im1_gray[y - half:y + half + 1, x - half:x + half + 1]
            
            for d in range(max_disp):
                x2 = x - d
                if x2 - half < 0: continue
                patch2 = im2_gray[y - half:y + half + 1, x2 - half:x2 + half + 1]
                ssd = np.sum((patch1 - patch2) ** 2)
                if ssd < min_ssd:
                    min_ssd = ssd
                    best_offset = d
            dispM[y, x] = best_offset
    return dispM

# Disparity map parameters
max_disp = 40
win_size = 9

# Compute and visualise disparity map
dispM = get_disparity(im1_rect, im2_rect, max_disp, win_size)
plt.figure(figsize=(10, 5))
plt.imshow(dispM, cmap='copper')
plt.colorbar(label='Disparity')
plt.title("Disparity Map")
plt.axis('off')
plt.show()


# Visulaizing the depth at each pixel - warm colors indicate closer objects, cool colors indicate farther objects

# Assume calibrated values
focal_length = 1.0  # Focal length in pixels
baseline = 0.1  # Baseline in meters

# Avoid division by zero
dispM[dispM == 0] = 0.1

h, w = dispM.shape
x, y = np.meshgrid(np.arange(w), np.arange(h))

Z = (focal_length * baseline) / dispM
X = (x - w / 2) * Z / focal_length
Y = (y - h / 2) * Z / focal_length

points_3D = np.stack((X, Y, Z), axis = 2)
print("3D Points Shape:\n", points_3D.shape)

# Visualize depth map
plt.figure(figsize=(10, 5))
plt.imshow(Z, cmap='magma')
plt.colorbar(label='Depth (meters)')
plt.title("Depth Map (Z)")
plt.axis('off')
plt.show()


# 3D Point Cloud Visualization

# Visualize the 3D point cloud
step = 5  # Step size for downsampling
x_vals = X[::step, ::step].flatten()
y_vals = Y[::step, ::step].flatten()
z_vals = Z[::step, ::step].flatten()

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(x_vals, y_vals, z_vals, c=z_vals, cmap='viridis', s=1)
ax.set_title("3D Point Cloud")
ax.set_xlabel("X-axis")
ax.set_ylabel("Y-axis")
ax.set_zlabel("Z-axis")
plt.colorbar(sc, label='Depth (meters)')
plt.show()


# Saving 3D reconstruction in ply format

def save_ply(filename, points_3D, image):
    """
    Save 3D point cloud in PLY format with RGB colors.
    
    :param filename: Output filename (e.g., 'dense_reconstruction.ply')
    :param points_3D: 3D points (H, W, 3)
    :param image: Corresponding RGB image (H, W, 3)
    """
    # Ensure both are the same size
    if points_3D.shape[:2] != image.shape[:2]:
        raise ValueError("Mismatch between 3D points and image shape.")
    
    # Reshape for easy writing
    h, w = points_3D.shape[:2]
    points = points_3D.reshape(-1, 3)
    colors = image.reshape(-1, 3)

    # Filter out invalid points (e.g., nan or inf)
    valid = np.all(np.isfinite(points), axis=1)
    points = points[valid]
    colors = colors[valid]

    # Write to PLY file
    with open(filename, 'w') as f:
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write(f'element vertex {len(points)}\n')
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        f.write('property uchar red\n')
        f.write('property uchar green\n')
        f.write('property uchar blue\n')
        f.write('end_header\n')
        for p, c in zip(points, colors):
            f.write(f'{p[0]} {p[1]} {p[2]} {int(c[2])} {int(c[1])} {int(c[0])}\n')  # BGR to RGB


# Save the point cloud to a PLY file
im1_resized = cv2.resize(im1, (points_3D.shape[1], points_3D.shape[0]))
save_ply("dense_reconstruction.ply", points_3D, im1_resized)
print("Dense reconstruction saved to dense_reconstruction.ply")


# Download the PLY file (for VSCode users)
if os.path.exists("dense_reconstruction.ply"):
    print("Dense reconstruction PLY file is ready for download.")
else:
    print("Error: PLY file not found.")
    
    
# Load your .ply point cloud
pcd = o3d.io.read_point_cloud("dense_reconstruction.ply")

# Clean the cloud a bit (optional but recommended)
pcd = pcd.voxel_down_sample(voxel_size=0.005)
pcd.estimate_normals()

# Generate surface mesh using Poisson reconstruction
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)

# Save as .ply or .obj (Blender-friendly format)
o3d.io.write_triangle_mesh("reconstructed_mesh.obj", mesh)

o3d.visualization.draw_geometries([mesh])
