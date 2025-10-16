import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import cv2
import gc
import numpy as np
import pandas as pd
import rasterio
from skimage.color import lab2lch, rgb2lab
from skimage.exposure import rescale_intensity
from skimage.morphology import disk
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from tqdm import tqdm

def _choose_threshold_from_centers(values, k=2, random_state=0, n_init=10):
    """
    Cluster 'values' (1D) into k groups and return a scalar threshold placed at the
    midpoint of the largest gap between adjacent sorted cluster centers.
    """
    values = values.reshape(-1, 1).astype(np.float32)
    km = KMeans(n_clusters=k, max_iter=1000, random_state=random_state, n_init=n_init)
    km.fit(values)
    centers = np.sort(km.cluster_centers_.ravel())
    # Largest gap between adjacent centers
    gaps = np.diff(centers)
    idx = int(np.argmax(gaps))
    thr = 0.5 * (centers[idx] + centers[idx + 1])
    return float(thr)


def _remove_small_components(mask, min_area=64):
    """Remove connected components smaller than min_area pixels."""
    # mask is 0/1 uint8
    nb, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if nb <= 1:
        return mask
    # stats[:, cv2.CC_STAT_AREA] is area, index 0 is background
    keep = np.zeros(nb, dtype=np.uint8)
    keep[0] = 0
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
    out = np.zeros_like(mask)
    for i in range(1, nb):
        if keep[i]:
            out[labels == i] = 1
    return out


def shadow_detection(
    image_file,
    shadow_mask_file,
    comparison_save_file,
    convolve_window_size=9,   # try 7–13
    use_kmeans=False,         # False -> Otsu (default). True -> KMeans(2)
    struc_elem_size=3,        # try 3–9
    min_area_frac=1e-3        # remove tiny blobs < this fraction of image area
):
    """
    Detect shadow-covered areas in an RGB image.

    Parameters
    ----------
    image_file : str
        Path to the input image (expects 3-channel RGB order; OpenCV reads BGR).
    shadow_mask_file : str
        Path to save the resulting 8-bit mask (0/255).
    comparison_save_file: str
        Path to save the comparison result.
    convolve_window_size : int
        Gaussian blur kernel size (odd). Larger -> smoother but may erase thin shadows.
    use_kmeans : bool
        If True, use KMeans(2) for thresholding; otherwise Otsu is used.
    struc_elem_size : int
        Disk radius for morphology. Larger connects fragments / fills holes more.
    min_area_frac : float
        Fraction of image area; components smaller than this are removed.

    Returns
    -------
    src_bgr : np.ndarray
        Original BGR image read by OpenCV.
    shadow_mask : np.ndarray
        Binary mask (0/1) with 1 = shadow.
    """

    if convolve_window_size % 2 == 0:
        raise ValueError("convolve_window_size must be an odd integer")

    src_bgr = cv2.imread(image_file)
    if src_bgr is None:
        raise FileNotFoundError(image_file)

    # Convert to RGB float32 [0,1]
    img_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    H, W = img_rgb.shape[:2]
    total_area = H * W

    # ---------------------------
    # Build a robust "shadow score"
    # ---------------------------
    # Low light (LAB L) and low value (HSV V) should both raise the score.
    lab = rgb2lab(img_rgb).astype(np.float32)
    L = lab[..., 0]      # 0..100, higher = brighter
    Ln = rescale_intensity(L, out_range=(0, 1)).astype(np.float32)

    hsv = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    V = hsv[..., 2] / 255.0
    # Optional: saturation prior (shadows often have lower S)
    S = hsv[..., 1] / 255.0

    # Darkness components
    dark_L = 1.0 - Ln          # darker -> larger
    dark_V = 1.0 - V           # darker -> larger
    low_S  = 1.0 - S           # desaturated -> larger

    # Weighted sum (tuneable). Emphasize intensity darkness.
    wL, wV, wS = 0.8, 0.2, 0.0
    score = (wL * dark_L + wV * dark_V + wS * low_S) / (wL + wV + wS)
    score = score.astype(np.float32)

    # Smooth the score to reduce speckles
    score_blur = cv2.GaussianBlur(score, (convolve_window_size, convolve_window_size), 0)

    # ---------------------------
    # Thresholding
    # ---------------------------
    # We expect shadows -> higher score. So later: shadow = (score_blur >= thr)
    if use_kmeans:
        flat = score_blur.reshape(-1).astype(np.float32)
        thr = _choose_threshold_from_centers(flat, k=2)
        thr = float(np.clip(thr, 0.0, 1.0))
    else:
        score_u8 = np.clip(score_blur * 255.0, 0, 255).astype(np.uint8)
        thr_val, _ = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = thr_val / 255.0

    thr *= 1.05

    # Initial mask: 1 where score >= threshold (darker / more likely shadow)
    shadow_mask_initial = (score_blur >= thr).astype(np.uint8)

    # ---------------------------
    # Post-processing
    # ---------------------------
    # Remove tiny blobs
    min_area = max(16, int(min_area_frac * total_area))
    mask_clean = _remove_small_components(shadow_mask_initial, min_area=min_area)
    # mask_clean = shadow_mask_initial

    # Morphology: open (remove specks) then close (fill holes)
    se = disk(struc_elem_size).astype(np.uint8)
    '''
    For morphology:
    Shadows grew larger / filled too much, Use opening only
    Shadows broke apart / lost continuity, Use closing only
    '''
    # 
    # opened = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, se) 
    # closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, se)
    # shadow_mask = closed.astype(np.uint8)
    # shadow_mask = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, se).astype(np.uint8)

    shadow_mask = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, se, iterations = 1).astype(np.uint8)


    # ---------------------------
    # Save outputs
    # ---------------------------
    mask_out = (shadow_mask * 255).astype(np.uint8)
    cv2.imwrite(shadow_mask_file, mask_out)

    # Convert to 8-bit
    base_img = (img_rgb * 255).astype(np.uint8)
    mask_color = cv2.applyColorMap(mask_out, cv2.COLORMAP_JET)

    # Binary mask (1 for masked regions)
    mask_binary = (mask_out > 0).astype(np.uint8)
    mask_3ch = np.repeat(mask_binary[:, :, np.newaxis], 3, axis=2)

    # Create blended image once
    alpha = 0.6  # transparency for masked regions
    blended = cv2.addWeighted(base_img, 1 - alpha, mask_color, alpha, 0)

    # Combine: only use blended where mask==1
    overlay_rgb = np.where(mask_3ch == 1, blended, base_img)

    # Side-by-side comparison (original BGR | overlay BGR | mask 3ch)
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    three_channel_mask = cv2.merge([mask_out, mask_out, mask_out])
    side_by_side = np.hstack((src_bgr, overlay_bgr, three_channel_mask))

    # Write convenient debug images next to the mask (same folder)
    out_dir = os.path.dirname(os.path.abspath(shadow_mask_file)) or "."
    cv2.imwrite(comparison_save_file, side_by_side)

    # Housekeeping
    del lab, hsv, L, Ln, V, S, dark_L, dark_V, low_S, score, score_blur
    gc.collect()

    return src_bgr, shadow_mask

# if __name__ == "__main__":
#     # data_dir = 'E:\Research\OSU_albedo\osu_albedo\2022\osu_coe_corridors\20220720_am_sunny'
#     data_path = rf'E:\Research\OSU_albedo\osu_image_png\2022\osu_coe_corridors\20220720_am_sunny\0065_im.png'
#     mask_out = rf'E:\Research\OSU_albedo\mask.png'
#     shadow_detection(data_path, mask_out)

    
if __name__ == '__main__':
    data_dir = r'E:\Research\OSU_albedo\osu_image_png'
    output_dir = r'E:\Research\OSU_albedo\shadow_masks\mask'
    comparison_dir = r'E:\Research\OSU_albedo\shadow_masks\comparison'
    for y in tqdm(['2022', '2023']):
        data_dir_2 = os.path.join(data_dir, y)
        scenes = os.listdir(data_dir_2)
        for scene in tqdm(scenes):
            data_dir_3 = os.path.join(data_dir_2, scene)
            weathers = os.listdir(data_dir_3)
            for weather in weathers:
                data_dir_4 = os.path.join(data_dir_3, weather)
                image_files = os.listdir(data_dir_4)
                image_files = [i for i in image_files if i.endswith('_im.png')]
                os.makedirs(os.path.join(output_dir, y, scene, weather), exist_ok=True)
                os.makedirs(os.path.join(comparison_dir, y, scene, weather), exist_ok=True)
                for image_file in tqdm(image_files):
                    image_path = os.path.join(data_dir_4, image_file)
                    image_name = os.path.basename(image_file).split('.')[0]
                    save_path = os.path.join(output_dir, y, scene, weather, 'mask_' + image_name + '.png')
                    comparison_save_path = os.path.join(comparison_dir, y, scene, weather, image_name + '.png')

                    try:
                        _, shadow_mask = shadow_detection(image_path, save_path, comparison_save_path)
                        # print(f"Wrote: {out}")
                    except Exception as e:
                        print(f"Error: {e}")