import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import cv2
import pandas as pd
import argparse
import yaml
import datetime

def decompose_projection_matrix(p):
    '''
    Shortcut to use cv2.decomposeProjectionMatrix(), which only returns k, r, t, and divides
    t by the scale, then returns it as a vector with shape (3,) (non-homogeneous)
    
    Arguments:
    p -- projection matrix to be decomposed
    
    Returns:
    k, r, t -- intrinsic matrix, rotation matrix, and 3D translation vector
    
    '''

    # Free implementation provided! You may use this function as is.
    k, r, t, _, _, _, _ = cv2.decomposeProjectionMatrix(p)
    t = (t / t[3])[:3]
    
    return k, r, t

def compute_left_disparity_map(img_left, img_right, matcher='bm', rgb=False, verbose=False):
    '''
    Takes a left and right stereo pair of images and computes the disparity map for the left
    image. Pass rgb=True if the images are RGB.
    
    Arguments:
    img_left -- image from left camera
    img_right -- image from right camera
    
    Optional Arguments:
    matcher -- (str) can be 'bm' for StereoBM or 'sgbm' for StereoSGBM matching
    rgb -- (bool) set to True if passing RGB images as input
    verbose -- (bool) set to True to report matching type and time to compute
    
    Returns:
    disp_left -- disparity map for the left camera image
    
    '''
    # Free implementation provided! You may use this function as is.

    # Feel free to read OpenCV documentation and tweak these values. These work well
    sad_window = 6
    num_disparities = sad_window*16
    block_size = 11
    matcher_name = matcher
    
    if matcher_name == 'bm':
        matcher = cv2.StereoBM_create(numDisparities=num_disparities,
                                      blockSize=block_size
                                     )
        
    elif matcher_name == 'sgbm':
        matcher = cv2.StereoSGBM_create(numDisparities=num_disparities,
                                        minDisparity=0,
                                        blockSize=block_size,
                                        P1 = 8 * 3 * sad_window ** 2,
                                        P2 = 32 * 3 * sad_window ** 2,
                                        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
                                       )
    if rgb:
        img_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        img_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    start = datetime.datetime.now()
    disp_left = matcher.compute(img_left, img_right).astype(np.float32)/16
    end = datetime.datetime.now()
    if verbose:
        print(f'Time to compute disparity map using Stereo{matcher_name.upper()}:', end-start)
    
    return disp_left


def calc_depth_map(disp_left, k_left, t_left, t_right, rectified=True):
    '''
    Calculate depth map using a disparity map, intrinsic camera matrix, and translation vectors
    from camera extrinsic matrices (to calculate baseline). Note that default behavior is for
    rectified projection matrix for right camera. If using a regular projection matrix, pass
    rectified=False to avoid issues.
    
    Arguments:
    disp_left -- disparity map of left camera
    k_left -- intrinsic matrix for left camera
    t_left -- translation vector for left camera
    t_right -- translation vector for right camera
    
    Optional Arguments:
    rectified -- (bool) set to False if t_right is not from rectified projection matrix
    
    Returns:
    depth_map -- calculated depth map for left camera
    
    '''
    if rectified:
        baseline = abs(t_right[0] - t_left[0])
    else:
        baseline = np.linalg.norm(t_right - t_left)
    
    f = k_left[0, 0]
    offset = np.where(disp_left <= 0, 0.1, disp_left)
    depth_map = (f * baseline) / offset
    
    return depth_map

def stereo_2_depth(img_left, img_right, P0, P1, matcher='bm', rgb=False, verbose=False, 
                   rectified=True):
    '''
    Takes stereo pair of images and returns a depth map for the left camera. If your projection
    matrices are not rectified, set rectified=False.
    
    Arguments:
    img_left -- image of left camera
    img_right -- image of right camera
    P0 -- Projection matrix for the left camera
    P1 -- Projection matrix for the right camera
    
    Optional Arguments:
    matcher -- (str) can be 'bm' for StereoBM or 'sgbm' for StereoSGBM
    rgb -- (bool) set to True if images passed are RGB. Default is False
    verbose -- (bool) set to True to report computation time and method
    rectified -- (bool) set to False if P1 not rectified to P0. Default is True
    
    Returns:
    depth -- depth map for left camera
    
    '''
    disp_left = compute_left_disparity_map(img_left, img_right, matcher=matcher, rgb=rgb, verbose=verbose)
    k_0, r_0, t_0 = decompose_projection_matrix(P0)
    k_1, r_1, t_1 = decompose_projection_matrix(P1)
    depth = calc_depth_map(disp_left, k_0, t_0, t_1, rectified=rectified)
    return depth


def extract_features(image, detector='orb', mask=None):
    """
    Extract features from image using the specified detector.
    """
    if detector.lower() == 'orb':
        # Use ORB with better parameters
        feature_detector = cv2.ORB_create(
            nfeatures=2000,  # Increased from default
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
        )
    else:
        # Fallback to SIFT
        feature_detector = cv2.SIFT_create(
            nfeatures=2000,
            nOctaveLayers=3,
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6
        )
    
    # Detect keypoints
    keypoints = feature_detector.detect(image, mask)
    
    # Sort keypoints by response and keep the strongest ones
    keypoints = sorted(keypoints, key=lambda x: x.response, reverse=True)[:2000]
    
    # Compute descriptors
    keypoints, descriptors = feature_detector.compute(image, keypoints)
    
    return keypoints, descriptors

def match_features(des1, des2, matching='flann', detector='orb', sort=True, k=2):
    """
    Match features between two images.
    """
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []

    if matching.lower() == 'flann':
        if detector.lower() == 'orb':
            # For ORB binary descriptors
            FLANN_INDEX_LSH = 6
            index_params = dict(
                algorithm=FLANN_INDEX_LSH,
                table_number=6,
                key_size=12,
                multi_probe_level=1
            )
        else:
            # For SIFT float descriptors
            FLANN_INDEX_KDTREE = 1
            index_params = dict(
                algorithm=FLANN_INDEX_KDTREE,
                trees=5
            )
        
        search_params = dict(checks=100)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        # Brute Force matching
        if detector.lower() == 'orb':
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    # Convert descriptors to appropriate format
    des1 = np.float32(des1) if detector.lower() != 'orb' else des1
    des2 = np.float32(des2) if detector.lower() != 'orb' else des2

    # Perform kNN matching
    try:
        matches = matcher.knnMatch(des1, des2, k=2)
    except Exception:
        return []

    # Apply ratio test
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.6 * n.distance:  # Stricter ratio test
                good_matches.append(m)

    if sort and good_matches:
        good_matches = sorted(good_matches, key=lambda x: x.distance)

    return good_matches

def filter_matches_distance(matches, dist_threshold=0.6):
    """
    Further filter matches by distance.
    """
    if not matches:
        return []
        
    # Get the minimum and maximum distances
    min_dist = min(m.distance for m in matches)
    max_dist = max(m.distance for m in matches)
    
    # Use adaptive threshold if max_dist is too small
    if max_dist > 0:
        threshold = max(2 * min_dist, dist_threshold * max_dist)
    else:
        threshold = dist_threshold
        
    # Filter matches
    good_matches = [m for m in matches if m.distance <= threshold]
    
    return good_matches


def estimate_motion(matches, kp1, kp2, k, depth1=None, max_depth=3000):
    """
    Estimate motion between two frames using PnP.
    """
    # Convert keypoints to numpy arrays
    image1_points = np.float32([kp1[m.queryIdx].pt for m in matches])
    image2_points = np.float32([kp2[m.trainIdx].pt for m in matches])

    # Get 3D points from depth map
    object_points = []
    image1_points_filtered = []
    image2_points_filtered = []

    for i, (u1, v1) in enumerate(image1_points):
        u1, v1 = int(u1), int(v1)
        if 0 <= v1 < depth1.shape[0] and 0 <= u1 < depth1.shape[1]:
            z = depth1[v1, u1]
            if 0 < z < max_depth:  # Filter out invalid depths
                # Back-project to 3D
                x = (u1 - k[0, 2]) * z / k[0, 0]
                y = (v1 - k[1, 2]) * z / k[1, 1]
                object_points.append([x, y, z])
                image1_points_filtered.append(image1_points[i])
                image2_points_filtered.append(image2_points[i])

    if len(object_points) < 8:
        return np.eye(3), np.zeros((3, 1)), [], []

    object_points = np.float32(object_points)
    image1_points_filtered = np.float32(image1_points_filtered)
    image2_points_filtered = np.float32(image2_points_filtered)

    # Use RANSAC PnP
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, 
        image2_points_filtered,
        k,
        None,
        flags=cv2.SOLVEPNP_EPNP,
        iterationsCount=200,
        reprojectionError=4.0,
        confidence=0.999
    )

    if not success or inliers is None or len(inliers) < 8:
        return np.eye(3), np.zeros((3, 1)), [], []

    # Convert rotation vector to matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Scale recovery using median depth of inliers
    inlier_depths = []
    for idx in inliers:
        pt = object_points[idx[0]]
        inlier_depths.append(np.linalg.norm(pt))
    
    if len(inlier_depths) > 0:
        median_depth = np.median(inlier_depths)
        scale = median_depth / 10.0  # Normalize to reasonable scale
        tvec = tvec / scale

    return rmat, tvec, image1_points_filtered, image2_points_filtered



def get_true_pose(file_path):
    poses = []
    with open(file_path, 'r') as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) != 12:
                continue
            vals = list(map(float, vals))
            pose = np.eye(4)
            pose[0, :4] = vals[0:4]
            pose[1, :4] = vals[4:8]
            pose[2, :4] = vals[8:12]
            poses.append(pose)
    return poses

def get_camera_matrix(config):
    path_of_images = config['images']
    sequence = f"{int(config['sequence']):02d}"  # Format sequence as 2-digit string
    
    calib_file = os.path.join(path_of_images, 'dataset', 'sequences', sequence, 'calib.txt')
    
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"Calibration file not found at {calib_file}")
        
    with open(calib_file, 'r') as f:
        lines = f.readlines()
        
    P0 = np.array([float(x) for x in lines[0].strip().split()[1:13]]).reshape(3, 4)
    P1 = np.array([float(x) for x in lines[1].strip().split()[1:13]]).reshape(3, 4)
    
    return P0, P1

def save_trajectory_to_csv(trajectory, file_name):
    df = pd.DataFrame(trajectory, columns=['index', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
    df.to_csv(file_name, index=False)


def two_frame_vo(config_path):
    """Main function for stereo visual odometry using only two frames."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Get camera projection matrices
    P0, P1 = get_camera_matrix(config)

    images_path = config['images']
    sequence = config['sequence']
    frame_start = config['frame_start']
    frame_end = frame_start + 1

    def load_image_0(index):
        path = os.path.join(
            str(images_path),
            'dataset', 'sequences', f'{int(sequence):02d}', 'image_0',
            f'{index:06d}.png'
        )
        print(f"Attempting to load: {path}")
        if not os.path.exists(path):
            print(f"ERROR: File not found: {path}")
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    
    def load_image_1(index):
        path = os.path.join(
            str(images_path),
            'dataset', 'sequences', f'{int(sequence):02d}', 'image_1',
            f'{index:06d}.png'
        )
        print(f"Attempting to load: {path}")
        if not os.path.exists(path):
            print(f"ERROR: File not found: {path}")
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # Step 1: Stereo image acquisition
    image_l_start = load_image_0(frame_start)
    image_r_start = load_image_1(frame_start)
    image_l_end = load_image_0(frame_end)
    image_r_end = load_image_1(frame_end)
    
    if image_l_start is None or image_r_start is None or image_l_end is None or image_r_end is None:
        print("Error: Could not load one or more images")
        return

    trajectory = [[0,0,0,0,0,0,0,1]] # Initial pose

    # Step 2: Feature detection
    # Detect features in all four images
    kp_l_start, des_l_start = extract_features(image_l_start, detector='sift')
    kp_r_start, des_r_start = extract_features(image_r_start, detector='sift')
    kp_l_end, des_l_end = extract_features(image_l_end, detector='sift')
    kp_r_end, des_r_end = extract_features(image_r_end, detector='sift')

    # Step 3: Feature matching
    # Match features between left-right pairs (for triangulation)
    matches_start = match_features(des_l_start, des_r_start, matching='BF', detector='sift', k=2)
    matches_end = match_features(des_l_end, des_r_end, matching='BF', detector='sift', k=2)
    
    # Filter matches using distance ratio test
    good_matches_start = filter_matches_distance(matches_start, dist_threshold=0.7)
    good_matches_end = filter_matches_distance(matches_end, dist_threshold=0.7)

    # Step 4: Triangulation
    # Get camera matrices
    k_left, r_left, t_left = decompose_projection_matrix(P0)
    k_right, r_right, t_right = decompose_projection_matrix(P1)

    # Compute disparity and depth maps
    disp_start = compute_left_disparity_map(image_l_start, image_r_start, matcher='sgbm', verbose=True)
    depth_start = calc_depth_map(disp_start, k_left, t_left, t_right)
    
    disp_end = compute_left_disparity_map(image_l_end, image_r_end, matcher='sgbm', verbose=True)
    depth_end = calc_depth_map(disp_end, k_left, t_left, t_right)

    # Step 5: Motion estimation
    # Match features between consecutive left frames
    matches_consecutive = match_features(des_l_start, des_l_end, matching='BF', detector='sift', k=2)
    good_matches_consecutive = filter_matches_distance(matches_consecutive, dist_threshold=0.7)

    # Estimate motion using 3D-2D correspondences
    rmat, tvec, image1_points, image2_points = estimate_motion(
        good_matches_consecutive, kp_l_start, kp_l_end, k_left, depth1=depth_start, max_depth=3000
    )

    # Step 6: Local optimization (convert to quaternion and add to trajectory)
    # Convert rotation matrix to quaternion
    trace = rmat[0,0] + rmat[1,1] + rmat[2,2]
    if trace > 0:
        S = np.sqrt(trace + 1.0) * 2
        qw = 0.25 * S
        qx = (rmat[2,1] - rmat[1,2]) / S
        qy = (rmat[0,2] - rmat[2,0]) / S
        qz = (rmat[1,0] - rmat[0,1]) / S
    else:
        if rmat[0,0] > rmat[1,1] and rmat[0,0] > rmat[2,2]:
            S = np.sqrt(1.0 + rmat[0,0] - rmat[1,1] - rmat[2,2]) * 2
            qw = (rmat[2,1] - rmat[1,2]) / S
            qx = 0.25 * S
            qy = (rmat[0,1] + rmat[1,0]) / S
            qz = (rmat[0,2] + rmat[2,0]) / S
        elif rmat[1,1] > rmat[2,2]:
            S = np.sqrt(1.0 + rmat[1,1] - rmat[0,0] - rmat[2,2]) * 2
            qw = (rmat[0,2] - rmat[2,0]) / S
            qx = (rmat[0,1] + rmat[1,0]) / S
            qy = 0.25 * S
            qz = (rmat[1,2] + rmat[2,1]) / S
        else:
            S = np.sqrt(1.0 + rmat[2,2] - rmat[0,0] - rmat[1,1]) * 2
            qw = (rmat[1,0] - rmat[0,1]) / S
            qx = (rmat[0,2] + rmat[2,0]) / S
            qy = (rmat[1,2] + rmat[2,1]) / S
            qz = 0.25 * S

    # Add the estimated pose to trajectory
    trajectory.append([frame_end, tvec[0], 0, tvec[2], qx, qy, qz, qw])

    for t in trajectory:
        print(t)

def full_svo(config_path):
    """Main function for stereo visual odometry."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Get camera projection matrices
    P0, P1 = get_camera_matrix(config)

    images_path = config['images']
    poses_path = config['poses']
    sequence = config['sequence']
    frame_start = config['frame_start']
    frame_end = config['frame_end']
    csv_path = config.get('csv_path', './output.csv')

    # Initialize trajectory with identity pose
    trajectory = [[0,0,0,0,0,0,0,1]]
    
    # Initialize scale factor
    scale_factor = 1.0
    
    def load_image_0(index):
        path = os.path.join(
            str(images_path),
            'dataset', 'sequences', f'{int(sequence):02d}', 'image_0',
            f'{index:06d}.png'
        )
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    
    def load_image_1(index):
        path = os.path.join(
            str(images_path),
            'dataset', 'sequences', f'{int(sequence):02d}', 'image_1',
            f'{index:06d}.png'
        )
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    # Get camera matrices
    k_left, r_left, t_left = decompose_projection_matrix(P0)
    k_right, r_right, t_right = decompose_projection_matrix(P1)

    # Step 1: Initial stereo image acquisition
    prev_left = load_image_0(frame_start)
    prev_right = load_image_1(frame_start)
    
    if prev_left is None or prev_right is None:
        print("Error: Could not load initial images")
        return

    # Step 2: Initial feature detection
    prev_kp_l, prev_des_l = extract_features(prev_left, detector='orb')
    prev_kp_r, prev_des_r = extract_features(prev_right, detector='orb')

    # Step 3: Initial feature matching
    prev_matches = match_features(prev_des_l, prev_des_r, matching='FLANN', detector='orb', k=2)
    prev_good_matches = filter_matches_distance(prev_matches, dist_threshold=0.6)

    # Step 4: Initial triangulation
    prev_disp = compute_left_disparity_map(prev_left, prev_right, matcher='sgbm')
    prev_depth = calc_depth_map(prev_disp, k_left, t_left, t_right)

    # Initialize pose
    current_pose = np.eye(4)
    
    # Main loop for continuous operation
    for frame_idx in range(frame_start + 1, frame_end + 1):
        # Step 1: Stereo image acquisition
        curr_left = load_image_0(frame_idx)
        curr_right = load_image_1(frame_idx)
        
        if curr_left is None or curr_right is None:
            print(f"Error: Could not load images for frame {frame_idx}")
            continue

        # Step 2: Feature detection
        curr_kp_l, curr_des_l = extract_features(curr_left, detector='orb')
        curr_kp_r, curr_des_r = extract_features(curr_right, detector='orb')

        # Step 3: Feature matching
        # Match features between current stereo pair
        curr_matches = match_features(curr_des_l, curr_des_r, matching='FLANN', detector='orb', k=2)
        curr_good_matches = filter_matches_distance(curr_matches, dist_threshold=0.6)
        
        # Match features between consecutive left frames
        consecutive_matches = match_features(prev_des_l, curr_des_l, matching='FLANN', detector='orb', k=2)
        consecutive_good_matches = filter_matches_distance(consecutive_matches, dist_threshold=0.6)

        # Step 4: Triangulation
        curr_disp = compute_left_disparity_map(curr_left, curr_right, matcher='sgbm')
        curr_depth = calc_depth_map(curr_disp, k_left, t_left, t_right)

        # Step 5: Motion estimation
        rmat, tvec, image1_points, image2_points = estimate_motion(
            consecutive_good_matches, prev_kp_l, curr_kp_l, k_left, depth1=prev_depth, max_depth=3000
        )

        # Step 6: Scale recovery and drift correction
        if len(image1_points) > 8:
            # Calculate scale from depth
            depths = []
            for pt in image1_points:
                x, y = int(pt[0]), int(pt[1])
                if 0 <= x < prev_depth.shape[1] and 0 <= y < prev_depth.shape[0]:
                    depth = prev_depth[y, x]
                    if 0 < depth < 3000:  # Use reasonable depth range
                        depths.append(depth)
            
            if len(depths) > 8:
                # Use median depth for scale
                median_depth = np.median(depths)
                if median_depth > 0:
                    # Update scale factor using exponential moving average
                    new_scale = median_depth
                    scale_factor = 0.9 * scale_factor + 0.1 * new_scale
                    tvec = tvec * scale_factor

        # Step 7: Update pose
        # Convert rotation matrix to quaternion
        trace = rmat[0,0] + rmat[1,1] + rmat[2,2]
        if trace > 0:
            S = np.sqrt(trace + 1.0) * 2
            qw = 0.25 * S
            qx = (rmat[2,1] - rmat[1,2]) / S
            qy = (rmat[0,2] - rmat[2,0]) / S
            qz = (rmat[1,0] - rmat[0,1]) / S
        else:
            if rmat[0,0] > rmat[1,1] and rmat[0,0] > rmat[2,2]:
                S = np.sqrt(1.0 + rmat[0,0] - rmat[1,1] - rmat[2,2]) * 2
                qw = (rmat[2,1] - rmat[1,2]) / S
                qx = 0.25 * S
                qy = (rmat[0,1] + rmat[1,0]) / S
                qz = (rmat[0,2] + rmat[2,0]) / S
            elif rmat[1,1] > rmat[2,2]:
                S = np.sqrt(1.0 + rmat[1,1] - rmat[0,0] - rmat[2,2]) * 2
                qw = (rmat[0,2] - rmat[2,0]) / S
                qx = (rmat[0,1] + rmat[1,0]) / S
                qy = 0.25 * S
                qz = (rmat[1,2] + rmat[2,1]) / S
            else:
                S = np.sqrt(1.0 + rmat[2,2] - rmat[0,0] - rmat[1,1]) * 2
                qw = (rmat[1,0] - rmat[0,1]) / S
                qx = (rmat[0,2] + rmat[2,0]) / S
                qy = (rmat[1,2] + rmat[2,1]) / S
                qz = 0.25 * S

        # Create transformation matrix
        T = np.eye(4)
        T[:3, :3] = rmat
        T[:3, 3] = tvec.flatten()
        
        # Update current pose
        current_pose = current_pose @ T
        
        # Extract position from current pose
        position = current_pose[:3, 3]
        
        # Add to trajectory
        trajectory.append([frame_idx, position[0], position[1], position[2], qx, qy, qz, qw])

        # Update previous frame data
        prev_left = curr_left
        prev_right = curr_right
        prev_kp_l = curr_kp_l
        prev_des_l = curr_des_l
        prev_depth = curr_depth

    # Save trajectory to CSV
    save_trajectory_to_csv(trajectory, csv_path)
    print(f"Trajectory saved to {csv_path}")






if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visual Odometry App")
    parser.add_argument('--config', type=str, help='Path to the config file', required=True)
    parser.add_argument('--simple', action='store_true', help='Use only two frames')
    args = parser.parse_args()
    if args.simple:
        two_frame_vo(args.config)
    else:
        full_svo(args.config)