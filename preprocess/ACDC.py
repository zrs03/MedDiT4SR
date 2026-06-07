import os
import cv2
import random
import numpy as np
import nibabel as nib
import argparse
from tqdm import tqdm


def make_dir(path):
    os.makedirs(path, exist_ok=True)


def normalize_to_uint8(img):
    img = img.astype(np.float32)
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    img = (img * 255).astype(np.uint8)
    return img


def get_all_slices(nii_path):
    """
    Load .nii.gz and extract ALL slices
    """
    nii = nib.load(nii_path)
    volume = nii.get_fdata()

    # volume shape: (H, W, D)
    num_slices = volume.shape[-1]
    
    slices = []
    for i in range(num_slices):
        slice_img = volume[:, :, i]
        slice_img = normalize_to_uint8(slice_img)
        slices.append((slice_img, i))

    return slices


def get_all_nii(root):
    all_files = []

    for split in ["training", "testing"]:
        split_dir = os.path.join(root, split)
        if not os.path.exists(split_dir):
            continue

        for patient in sorted(os.listdir(split_dir)):
            patient_dir = os.path.join(split_dir, patient)
            if not os.path.isdir(patient_dir):
                continue

            for f in sorted(os.listdir(patient_dir)):
                if (f.endswith(".nii.gz") and "_frame" in f and "_gt" not in f):
                    all_files.append(os.path.join(patient_dir, f))

    return sorted(all_files)


def split_dataset(files, seed=42):
    random.seed(seed)
    random.shuffle(files)
    n = len(files)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    return (
        files[:train_end],
        files[train_end:val_end],
        files[val_end:]
    )


def process_image(img, lr_size, gt_size, ksize=5):
    # GT (Ground Truth)
    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    # LR pipeline
    lr = cv2.GaussianBlur(img, (ksize, ksize), 0)
    lr = cv2.resize(
        lr,
        (lr_size, lr_size),
        interpolation=cv2.INTER_AREA
    )
    lr = cv2.resize(
        lr,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    return lr, gt


def save_split(split, save_dir, split_name, lr_size, gt_size):
    # 创建所有必要的文件夹
    lr_dir = os.path.join(save_dir, split_name, "lr")
    gt_dir = os.path.join(save_dir, split_name, "gt")
    prompt_dir = os.path.join(save_dir, split_name, "prompt")
    bicubic_dir = os.path.join(save_dir, split_name, "sr_bicubic")

    make_dir(lr_dir)
    make_dir(gt_dir)
    make_dir(prompt_dir)
    make_dir(bicubic_dir)

    for path in tqdm(split, desc=f"Processing {split_name}"):
        slices = get_all_slices(path)
        base_name = os.path.basename(path).replace(".nii.gz", "")

        for img, slice_idx in slices:
            # 1. 生成 LR 和 GT
            lr, gt = process_image(img, lr_size, gt_size)

            # 2. 生成 SR Bicubic (对 LR 进行双三次插值回到 GT 大小)
            sr_bicubic = cv2.resize(
                lr, 
                (gt_size, gt_size), 
                interpolation=cv2.INTER_CUBIC
            )

            # 3. 定义文件名
            name_png = f"{base_name}_slice{slice_idx:03d}.png"
            name_txt = f"{base_name}_slice{slice_idx:03d}.txt"

            # 4. 保存图像
            cv2.imwrite(os.path.join(lr_dir, name_png), lr)
            cv2.imwrite(os.path.join(gt_dir, name_png), gt)
            cv2.imwrite(os.path.join(bicubic_dir, name_png), sr_bicubic)
            
            # 5. 生成空白 txt
            with open(os.path.join(prompt_dir, name_txt), 'w', encoding="utf-8") as f:
                pass


def main(root_in, save_dir, lr_size=256, gt_size=512, seed=42):
    print("Collecting NIfTI files...")
    all_files = get_all_nii(root_in)
    print(f"Total files: {len(all_files)}")

    train, val, test = split_dataset(all_files, seed)

    print("Processing Splits...")
    save_split(train, save_dir, "Tra", lr_size, gt_size)
    save_split(val, save_dir, "Val", lr_size, gt_size)
    save_split(test, save_dir, "Test", lr_size, gt_size)

    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="./rawdata/ACDC", help='Path of original NIfTI dataset')
    parser.add_argument("--save_dir", type=str, default='./dataset/ACDC', help='Save path of the processed dataset.')
    parser.add_argument("--lr_size", type=int, default=256)
    parser.add_argument("--gt_size", type=int, default=512)

    args = parser.parse_args()

    main(
        root_in=args.input_path,
        save_dir=args.save_dir,
        lr_size=args.lr_size,
        gt_size=args.gt_size
    )