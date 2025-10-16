import os
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import cv2
import numpy as np
from tqdm import tqdm

def convert_exr_to_png(input_path: str, output_path: str,
                       method: str = 'linear',
                       percentile: float = 99.5,
                       gamma: float = 2.2,
                       clip_negative: bool = True) -> str:
    """
    Convert an HDR .exr image to an 8-bit PNG using OpenCV.

    Parameters:
    - input_path: Path to the source .exr file.
    - output_path: Path to write the .png file (extension corrected to .png if needed).
    - method: 'linear' (robust linear scaling) or 'reinhard' (tone mapping).
    - percentile: High percentile for normalization (to reduce outlier impact).
    - gamma: Gamma correction applied after normalization (for 'linear' method).
    - clip_negative: Whether to clip negative radiance values to 0 before scaling.

    Returns:
    - The path to the written PNG file.
    """
    # Ensure OpenEXR support in OpenCV
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input not found: {input_path}")

    # Make sure we write a .png
    root, ext = os.path.splitext(output_path)
    if ext.lower() != '.png':
        output_path = root + '.png'

    # Read EXR as float32 (unchanged)
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read EXR image: {input_path}")

    # Ensure float32 for tone mapping math
    if img.dtype != np.float32:
        img = img.astype(np.float32)

    # If grayscale, keep as 2D; if multi-channel, OpenCV returns BGR or BGRA
    if img.ndim == 3 and img.shape[2] == 4:
        # Drop alpha for PNG conversion
        img = img[:, :, :3]

    if clip_negative:
        img = np.maximum(img, 0)

    eps = 1e-8

    if method.lower() == 'reinhard':
        # Normalize by robust per-channel high percentile to bring into 0..1
        if img.ndim == 2:
            high = np.percentile(img, percentile)
            img_norm = (img / max(high, eps)).astype(np.float32)
        else:
            highs = []
            for c in range(img.shape[2]):
                highs.append(np.percentile(img[:, :, c], percentile))
            highs = np.maximum(np.array(highs, dtype=np.float32), eps)
            img_norm = img / highs

        tonemap = cv2.createTonemapReinhard(intensity=0.0, light_adapt=1.0, color_adapt=0.0)
        ldr = tonemap.process(img_norm)
        ldr = np.clip(ldr, 0.0, 1.0)
        out8 = (ldr * 255.0 + 0.5).astype(np.uint8)
    else:
        # Linear robust scaling + gamma
        if img.ndim == 2:
            hi = max(np.percentile(img, percentile), eps)
            norm = np.clip(img / hi, 0.0, 1.0)
            if gamma and gamma > 0:
                norm = np.power(norm, 1.0 / float(gamma))
            out8 = (norm * 255.0 + 0.5).astype(np.uint8)
        else:
            out_channels = []
            for c in range(img.shape[2]):
                hi = max(np.percentile(img[:, :, c], percentile), eps)
                ch = np.clip(img[:, :, c] / hi, 0.0, 1.0)
                if gamma and gamma > 0:
                    ch = np.power(ch, 1.0 / float(gamma))
                out_channels.append((ch * 255.0 + 0.5).astype(np.uint8))
            out8 = cv2.merge(out_channels)

    # Write PNG (OpenCV expects BGR; our channels are preserved as read)
    cv2.imwrite(output_path, out8)
    # ok = cv2.imwrite(output_path, out8)
    # if not ok:
    #     raise IOError(f"Failed to write PNG: {output_path}")

    return output_path


if __name__ == '__main__':
    data_dir = r'E:\Research\OSU_albedo\osu_albedo'
    output_dir = r'E:\Research\OSU_albedo\osu_image_png'
    for y in tqdm(['2022', '2023']):
        data_dir_2 = os.path.join(data_dir, y)
        scenes = os.listdir(data_dir_2)
        for scene in tqdm(scenes):
            data_dir_3 = os.path.join(data_dir_2, scene)
            weathers = os.listdir(data_dir_3)
            for weather in weathers:
                data_dir_4 = os.path.join(data_dir_3, weather)
                image_files = os.listdir(data_dir_4)
                image_files = [i for i in image_files if i.endswith('_im.exr')]
                os.makedirs(os.path.join(output_dir, y, scene, weather), exist_ok=True)
                for image_file in tqdm(image_files):
                    image_path = os.path.join(data_dir_4, image_file)
                    image_name = os.path.basename(image_file).split('.')[0]
                    save_path = os.path.join(output_dir, y, scene, weather, image_name + '.png')

                    try:
                        out = convert_exr_to_png(image_path, save_path, method='linear')
                        # print(f"Wrote: {out}")
                    except Exception as e:
                        print(f"Error: {e}")

