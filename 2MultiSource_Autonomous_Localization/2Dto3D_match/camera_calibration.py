import glob
import os
import sys
from typing import List, Tuple

import cv2
import numpy as np

# =====================
# CONFIG - edit these
# =====================
IMAGE_GLOB = './images/*.jpg'    # e.g. './images/*.jpg' or a folder like './images' (glob will be used)
BOARD_WIDTH = 9                  # inner corners per row (change to your chessboard)
BOARD_HEIGHT = 6                 # inner corners per column
SQUARE_SIZE = 25.0               # in millimeters (or any unit). Set 1.0 if you don't need metric.
OUTPUT_FILE = 'calibration_results.npz'
UNDISTORT_OUT = 'undistorted'    # set to None to skip saving undistorted images
VISUALIZE = True                 # save images with drawn corners to '<output_basename>_corners/'
SHOW = False                     # show each detection in a window (requires X/GUI)
MAX_IMAGES = 200                 # maximum number of images to process
CALIB_FLAGS = 0                  # extra flags for cv2.calibrateCamera (keep 0 for default)
# =====================


def collect_image_files(images_arg: str, max_images: int) -> List[str]:
    # If images_arg is a folder, collect common image extensions inside it
    if os.path.isdir(images_arg):
        patterns = [os.path.join(images_arg, f"*.{ext}") for ext in ("jpg", "jpeg", "png", "bmp", "tiff")]
        files = []
        for pat in patterns:
            files.extend(sorted(glob.glob(pat)))
    else:
        # treat as glob pattern
        files = sorted(glob.glob(images_arg))

    # cap
    if max_images and len(files) > max_images:
        files = files[:max_images]

    return files


def find_corners(img_files: List[str], board_size: Tuple[int, int], square_size: float, show: bool = False, visualize_dir: str = None):
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []  # 3d points in real world space
    imgpoints = []  # 2d points in image plane.
    used_images = []

    if visualize_dir:
        os.makedirs(visualize_dir, exist_ok=True)

    for fname in img_files:
        img = cv2.imread(fname)
        if img is None:
            print(f"[WARN] cannot read image: {fname}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # find chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, board_size,
                                                 cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ret:
            # try with more exhaustive flags
            ret, corners = cv2.findChessboardCorners(gray, board_size,
                                                     cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)

        if ret:
            # refine to subpixel
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), term)
            objpoints.append(objp.copy())
            imgpoints.append(corners2)
            used_images.append(fname)

            if visualize_dir:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, board_size, corners2, True)
                base = os.path.basename(fname)
                outp = os.path.join(visualize_dir, base)
                cv2.imwrite(outp, vis)

            if show:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, board_size, corners2, True)
                cv2.imshow('corners', vis)
                cv2.waitKey(500)
        else:
            print(f"[INFO] corners not found for: {fname}")

    if show:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    return objpoints, imgpoints, used_images


def calibrate(objpoints, imgpoints, image_shape, flags=0):
    # initial guess: None -> OpenCV computes initial intrinsics and refines
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, image_shape, None, None, flags=flags)
    return ret, K, dist, rvecs, tvecs


def compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist):
    per_view_errors = []
    for i in range(len(objpoints)):
        imgpoints_proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        imgpoints_proj = imgpoints_proj.reshape(-1, 2)
        imgp = imgpoints[i].reshape(-1, 2)
        err = np.linalg.norm(imgp - imgpoints_proj, axis=1)
        per_view_errors.append(float(np.mean(err)))
    mean_error = float(np.mean(per_view_errors)) if per_view_errors else None
    return per_view_errors, mean_error


def undistort_and_save(images: List[str], K, dist, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
        h, w = img.shape[:2]
        newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
        und = cv2.undistort(img, K, dist, None, newK)
        outp = os.path.join(out_dir, os.path.basename(fname))
        cv2.imwrite(outp, und)


def save_results(npzfile: str, K, dist, rvecs, tvecs, per_view_errors, mean_error, used_images):
    np.savez_compressed(npzfile,
                        camera_matrix=K,
                        dist_coeffs=dist,
                        rvecs=np.array([r.flatten() for r in rvecs]),
                        tvecs=np.array([t.flatten() for t in tvecs]),
                        per_view_errors=np.array(per_view_errors),
                        mean_error=np.array([mean_error]),
                        used_images=np.array(used_images))


def main():
    # collect files
    files = collect_image_files(IMAGE_GLOB, MAX_IMAGES)
    if not files:
        print("[ERROR] No images found. Check the IMAGE_GLOB or folder path at the top of this file.")
        sys.exit(2)

    print(f"[INFO] {len(files)} candidate images found; using up to {MAX_IMAGES}.")

    board = (BOARD_WIDTH, BOARD_HEIGHT)
    vis_dir = None
    if VISUALIZE:
        base_vis = os.path.splitext(os.path.basename(OUTPUT_FILE))[0] + "_corners"
        vis_dir = base_vis

    objpoints, imgpoints, used_images = find_corners(files, board, SQUARE_SIZE, show=SHOW, visualize_dir=vis_dir)

    if not objpoints:
        print("[ERROR] No chessboard corners were detected in any image. Try different images or check BOARD_WIDTH/HEIGHT.")
        sys.exit(3)

    # read shape from first used image
    sample = cv2.imread(used_images[0])
    h, w = sample.shape[:2]

    ret, K, dist, rvecs, tvecs = calibrate(objpoints, imgpoints, (w, h), flags=CALIB_FLAGS)

    per_view_errors, mean_error = compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist)

    print("=== Calibration results ===")
    print(f"Calibration retval: {ret}")
    print("Camera matrix (K):")
    print(K)
    print("Distortion coefficients (ravel):")
    print(dist.ravel())
    if mean_error is not None:
        print(f"Mean reprojection error: {mean_error:.6f} pixels")

    # save
    print(f"Saving results to {OUTPUT_FILE}")
    save_results(OUTPUT_FILE, K, dist, rvecs, tvecs, per_view_errors, mean_error, used_images)

    # optionally undistort
    if UNDISTORT_OUT:
        print(f"Saving undistorted images to {UNDISTORT_OUT}")
        undistort_and_save(used_images, K, dist, UNDISTORT_OUT)

    if vis_dir:
        print(f"Saved visualization of detected corners to: {vis_dir}")

    print("Done.")


if __name__ == '__main__':
    main()
