import os
import cv2
import random
import argparse
from pathlib import Path
from tqdm import tqdm

_VALID_IMG_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}


# =========================
# Utils
# =========================

def make_dir(path):
    os.makedirs(path, exist_ok=True)


# =========================
# Data Loading
# =========================

def get_all_images(base_dir):
    """
    遍历目录获取所有图像，并过滤掉 _anno（分割标注）文件。
    在超分辨率任务中通常只需要提取原始图像即可。
    """
    base_dir = Path(base_dir)
    all_files = []
    
    for ext in _VALID_IMG_EXTS:
        # 使用 rglob 递归查找所有格式文件
        for p in base_dir.rglob(f"*{ext}"):
            # 排除标注掩码图像
            if "_anno" not in p.name.lower():
                all_files.append(str(p))
                
    return sorted(list(set(all_files)))


def split_dataset(files, seed=42):
    """按照 8:1:1 比例严格划分训练、验证和测试集"""
    random.seed(seed)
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
    1. GT: 将原图放缩至 gt_size
    2. LR: 将原图进行高斯模糊后，下采样至 lr_size (模拟退化过程)
    """
    # GT (Ground Truth)
    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    # LR (Low Resolution)
    lr = cv2.GaussianBlur(img, (ksize, ksize), 0)
    lr = cv2.resize(
        lr,
        (lr_size, lr_size),
        interpolation=cv2.INTER_AREA
    )

    return lr, gt


def save_split(split, save_dir, split_name, lr_size, gt_size):
    # 创建所有必需的子文件夹
    lr_dir = os.path.join(save_dir, split_name, "lr")
    gt_dir = os.path.join(save_dir, split_name, "gt")
    prompt_dir = os.path.join(save_dir, split_name, "prompt")
    bicubic_dir = os.path.join(save_dir, split_name, "sr_bicubic")

    make_dir(lr_dir)
    make_dir(gt_dir)
    make_dir(prompt_dir)
    make_dir(bicubic_dir)

    for path in tqdm(split, desc=f"Processing {split_name}"):
        # 1. 读取 RGB 图像
        # OpenCV 默认读取为 BGR 格式（返回 uint8），用于后续直接 imwrite 保存时颜色正常，无需转换格式
        img = cv2.imread(path)
        if img is None:
            print(f"Warning: Failed to load image {path}")
            continue
            
        base_name = os.path.basename(path)
        name_no_ext = os.path.splitext(base_name)[0]

        # 2. 生成 LR 和 GT
        lr, gt = process_image(img, lr_size, gt_size)

        # 3. 生成 SR Bicubic (对 LR 进行双三次插值放大至 GT 大小)
        sr_bicubic = cv2.resize(
            lr, 
            (gt_size, gt_size), 
            interpolation=cv2.INTER_CUBIC
        )

        # 4. 定义文件名
        name_png = f"{name_no_ext}.png"
        name_txt = f"{name_no_ext}.txt"

        # 5. 保存图像
        cv2.imwrite(os.path.join(lr_dir, name_png), lr)
        cv2.imwrite(os.path.join(gt_dir, name_png), gt)
        cv2.imwrite(os.path.join(bicubic_dir, name_png), sr_bicubic)
        
        # 6. 生成空白 txt prompt 文件
        with open(os.path.join(prompt_dir, name_txt), 'w', encoding="utf-8") as f:
            pass


# =========================
# Main
# =========================

def main(root_in, save_dir, lr_size=128, gt_size=512, seed=42):
    print(f"Collecting Images from {root_in} ...")
    all_files = get_all_images(root_in)
    print(f"Total valid images found (excluding annotations): {len(all_files)}")
    
    if len(all_files) == 0:
        print("No images found. Please check your --input_path")
        return

    # 拆分数据集 (8:1:1)
    train, val, test = split_dataset(all_files, seed)

    print("\nProcessing Splits...")
    # 按照格式保存 Tra, Val, Test
    save_split(train, save_dir, "Tra", lr_size, gt_size)
    save_split(val, save_dir, "Val", lr_size, gt_size)
    save_split(test, save_dir, "Test", lr_size, gt_size)

    print("\nDone! GlaS dataset successfully processed into SR format.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 路径参数
    parser.add_argument("--input_path", type=str, default="./rawdata/GlaS", help='Path of original GlaS dataset')
    parser.add_argument("--save_dir", type=str, default='./dataset/GlaS', help='Save path of the processed dataset')
    # 分辨率参数
    parser.add_argument("--lr_size", type=int, default=128)
    parser.add_argument("--gt_size", type=int, default=512)
    # 种子
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    main(
        root_in=args.input_path,
        save_dir=args.save_dir,
        lr_size=args.lr_size,
        gt_size=args.gt_size,
        seed=args.seed
    )