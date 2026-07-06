import os
import cv2
import random
import numpy as np
import nibabel as nib
import argparse
from tqdm import tqdm


# =========================
# Utils
# =========================

def make_dir(path):
    os.makedirs(path, exist_ok=True)


def _guess_axes_hwz(arr: np.ndarray):
    """
    推断医学图像的 H, W, Z 轴。通常 Z 轴（切片轴）是尺寸最小的。
    """
    dims = list(arr.shape)
    axes = sorted(range(3), key=lambda i: dims[i], reverse=True)
    return axes[0], axes[1], axes[2]


def _to_hwz(arr: np.ndarray):
    """
    将 numpy array 维度转换为 (H, W, Z) 形式
    """
    h, w, z = _guess_axes_hwz(arr)
    return np.moveaxis(arr, [h, w, z], [0, 1, 2])


def process_slice_to_uint8(img2d: np.ndarray, hu_min: float = -125.0, hu_max: float = 275.0):
    """
    1. 对 CT 图像进行 HU 范围截断 (默认 Soft-tissue 窗口 [-125, 275])
    2. Min-Max 归一化并转为 uint8 格式 (0-255)
    """
    img2d = np.clip(img2d, hu_min, hu_max).astype(np.float32)
    
    lo = img2d.min()
    hi = img2d.max()
    
    if hi > lo:
        img2d = (img2d - lo) / (hi - lo)
    else:
        img2d = np.zeros_like(img2d)
        
    return (img2d * 255).astype(np.uint8)


# =========================
# Data Loading
# =========================

def get_all_nii(base_dir):
    """
    获取所有的 .nii / .nii.gz 文件。
    BTCV 通常保存在 imagesTr 和 imagesTs 目录下。
    """
    roots = [os.path.join(base_dir, "imagesTr"), os.path.join(base_dir, "imagesTs")]
    all_files = []
    
    for r in roots:
        if not os.path.exists(r):
            continue
        for f in sorted(os.listdir(r)):
            if f.endswith(".nii") or f.endswith(".nii.gz"):
                all_files.append(os.path.join(r, f))
                
    return sorted(list(set(all_files)))


def get_all_slices(nii_path, hu_min, hu_max):
    """
    读取单个 NIfTI 并在 Z 轴方向提取所有二维切片
    """
    nii = nib.load(nii_path)
    volume = nii.get_fdata()
    
    # 转换为 (H, W, Z) 维度统一处理
    volume = _to_hwz(volume)
    num_slices = volume.shape[-1]
    
    slices = []
    for i in range(num_slices):
        slice_img = volume[:, :, i]
        slice_img = process_slice_to_uint8(slice_img, hu_min, hu_max)
        slices.append((slice_img, i))
        
    return slices


def split_dataset(files, seed=42):
    """按照 8:1:1 的比例划分训练、验证和测试集"""
    random.seed(seed)
    # 拷贝一份避免直接修改原列表
    files = files.copy()
    random.shuffle(files)
    
    n = len(files)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    return (
        files[:train_end],
        files[train_end:val_end],
        files[val_end:]
    )


# =========================
# Image Processing (SR Pipeline)
# =========================

def process_image(img, lr_size, gt_size, ksize=5):
    """
    1. GT: 原始图像上采样至 gt_size
    2. LR: 原始图像进行高斯模糊后，下采样至 lr_size (模拟低分辨率)
    """
    # 生成 GT (Ground Truth)
    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    # 生成 LR (Low Resolution)
    lr = cv2.GaussianBlur(img, (ksize, ksize), 0)
    lr = cv2.resize(
        lr,
        (lr_size, lr_size),
        interpolation=cv2.INTER_AREA
    )

    return lr, gt


def save_split(split, save_dir, split_name, lr_size, gt_size, hu_min, hu_max):
    # 创建对应划分的子文件夹
    lr_dir = os.path.join(save_dir, split_name, "lr")
    gt_dir = os.path.join(save_dir, split_name, "gt")
    prompt_dir = os.path.join(save_dir, split_name, "prompt")
    bicubic_dir = os.path.join(save_dir, split_name, "sr_bicubic")

    make_dir(lr_dir)
    make_dir(gt_dir)
    make_dir(prompt_dir)
    make_dir(bicubic_dir)

    for path in tqdm(split, desc=f"Processing {split_name}"):
        slices = get_all_slices(path, hu_min, hu_max)
        # 获取基础文件名 (移除后缀)
        base_name = os.path.basename(path)
        if base_name.endswith(".nii.gz"):
            base_name = base_name[:-7]
        elif base_name.endswith(".nii"):
            base_name = base_name[:-4]

        for img, slice_idx in slices:
            # 1. 生成 LR 和 GT
            lr, gt = process_image(img, lr_size, gt_size)

            # 2. 生成 SR Bicubic (对 LR 进行双三次插值回到 GT 大小，作为 baseline 或特定任务需求)
            sr_bicubic = cv2.resize(
                lr, 
                (gt_size, gt_size), 
                interpolation=cv2.INTER_CUBIC
            )

            # 3. 定义统一的文件名
            name_png = f"{base_name}_slice{slice_idx:03d}.png"
            name_txt = f"{base_name}_slice{slice_idx:03d}.txt"

            # 4. 保存图像
            cv2.imwrite(os.path.join(lr_dir, name_png), lr)
            cv2.imwrite(os.path.join(gt_dir, name_png), gt)
            cv2.imwrite(os.path.join(bicubic_dir, name_png), sr_bicubic)
            
            # 5. 生成空白 prompt txt 文件
            with open(os.path.join(prompt_dir, name_txt), 'w', encoding="utf-8") as f:
                pass


# =========================
# Main
# =========================

def main(root_in, save_dir, lr_size=256, gt_size=512, hu_min=-125.0, hu_max=275.0, seed=42):
    print(f"Collecting NIfTI files from {root_in} ...")
    all_files = get_all_nii(root_in)
    print(f"Total NIfTI files found: {len(all_files)}")
    
    if len(all_files) == 0:
        print("No files found. Please check your --input_path")
        return

    # 拆分数据集
    train, val, test = split_dataset(all_files, seed)

    print("\nProcessing Splits...")
    # 分别保存 Tra, Val, Test
    save_split(train, save_dir, "Tra", lr_size, gt_size, hu_min, hu_max)
    save_split(val, save_dir, "Val", lr_size, gt_size, hu_min, hu_max)
    save_split(test, save_dir, "Test", lr_size, gt_size, hu_min, hu_max)

    print("\nDone! Dataset successfully processed into ACDC SR-like format.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 路径参数
    parser.add_argument("--input_path", type=str, default="./rawdata/BTCV", help='Path of original BTCV dataset')
    parser.add_argument("--save_dir", type=str, default='./dataset/BTCV', help='Save path of the processed dataset')
    # 分辨率参数
    parser.add_argument("--lr_size", type=int, default=128)
    parser.add_argument("--gt_size", type=int, default=512)
    # CT 窗宽窗位参数
    parser.add_argument("--hu_min", type=float, default=-125.0)
    parser.add_argument("--hu_max", type=float, default=275.0)
    # 其他
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    main(
        root_in=args.input_path,
        save_dir=args.save_dir,
        lr_size=args.lr_size,
        gt_size=args.gt_size,
        hu_min=args.hu_min,
        hu_max=args.hu_max,
        seed=args.seed
    )