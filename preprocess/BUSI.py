import os
import cv2
import random
import argparse
from pathlib import Path
from tqdm import tqdm


_VALID_IMG_EXTS = {
    ".png",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
    ".bmp"
}


# =========================
# Utils
# =========================

def make_dir(path):
    """创建文件夹，如果文件夹已存在则不报错。"""
    os.makedirs(path, exist_ok=True)


def make_output_name(img_path, root_in):
    """
    根据图像相对于输入目录的路径生成唯一文件名。

    例如：
        ./rawdata/BUSI/benign/benign (1).png
    转换为：
        benign__benign (1).png

    这样可以避免 benign、malignant、normal 文件夹中存在同名图像时
    发生文件覆盖。
    """
    img_path = Path(img_path)
    root_in = Path(root_in)

    try:
        relative_path = img_path.relative_to(root_in)
        parts = list(relative_path.parts[:-1])
        parts.append(img_path.stem)
        output_stem = "__".join(parts)
    except ValueError:
        output_stem = img_path.stem

    return output_stem


# =========================
# Data Loading
# =========================

def get_all_images(base_dir):
    """
    递归获取 BUSI 数据集中的所有原始超声图像。

    BUSI 数据集通常包含以下目录：
        benign/
        malignant/
        normal/

    同时排除文件名中包含 mask 的分割标注图像。
    """
    base_dir = Path(base_dir)

    if not base_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {base_dir}"
        )

    all_files = []

    for path in base_dir.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in _VALID_IMG_EXTS:
            continue

        # 排除 BUSI 分割掩码，例如：
        # benign (1)_mask.png
        # benign (1)_mask_1.png
        if "mask" in path.name.lower():
            continue

        all_files.append(str(path))

    return sorted(set(all_files))


def split_dataset(files, seed=42):
    """
    按照 8:1:1 比例划分训练集、验证集和测试集。
    """
    files = files.copy()

    random.seed(seed)
    random.shuffle(files)

    n = len(files)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]

    return train_files, val_files, test_files


# =========================
# Image Processing
# =========================

def process_image(img, lr_size, gt_size, ksize=5):
    """
    构造超分辨率数据对。

    处理步骤：
        1. GT：将原始图像缩放到 gt_size × gt_size。
        2. LR：对原始图像进行高斯模糊。
        3. LR：将模糊图像下采样到 lr_size × lr_size。

    返回：
        lr：低分辨率图像。
        gt：高分辨率 Ground Truth 图像。
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer.")

    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    blurred = cv2.GaussianBlur(
        img,
        (ksize, ksize),
        sigmaX=0
    )

    lr = cv2.resize(
        blurred,
        (lr_size, lr_size),
        interpolation=cv2.INTER_AREA
    )

    return lr, gt


def save_image(save_path, image):
    """
    保存图像，并在保存失败时抛出异常。
    """
    success = cv2.imwrite(str(save_path), image)

    if not success:
        raise IOError(f"Failed to save image: {save_path}")


def save_split(
    split,
    root_in,
    save_dir,
    split_name,
    lr_size,
    gt_size,
    ksize=5
):
    """
    保存一个数据集划分。

    每个划分包含：
        lr/          原始低分辨率图像
        gt/          Ground Truth 图像
        prompt/      空白文本提示文件
        sr_bicubic/  LR 双三次插值放大结果
    """
    split_dir = Path(save_dir) / split_name

    lr_dir = split_dir / "lr"
    gt_dir = split_dir / "gt"
    prompt_dir = split_dir / "prompt"
    bicubic_dir = split_dir / "sr_bicubic"

    make_dir(lr_dir)
    make_dir(gt_dir)
    make_dir(prompt_dir)
    make_dir(bicubic_dir)

    saved_count = 0
    failed_count = 0

    for img_path in tqdm(
        split,
        desc=f"Processing {split_name}",
        unit="image"
    ):
        # OpenCV 默认按 BGR 读取。
        # 由于后续仍使用 cv2.imwrite 保存，因此不需要转换为 RGB。
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            print(f"\nWarning: Failed to load image: {img_path}")
            failed_count += 1
            continue

        try:
            lr, gt = process_image(
                img=img,
                lr_size=lr_size,
                gt_size=gt_size,
                ksize=ksize
            )

            # 将 LR 放大至 GT 尺寸，作为 Bicubic 基线结果。
            sr_bicubic = cv2.resize(
                lr,
                (gt_size, gt_size),
                interpolation=cv2.INTER_CUBIC
            )

            # 使用相对路径构造唯一文件名，防止不同类别同名文件覆盖。
            output_stem = make_output_name(img_path, root_in)

            image_name = f"{output_stem}.png"
            prompt_name = f"{output_stem}.txt"

            save_image(lr_dir / image_name, lr)
            save_image(gt_dir / image_name, gt)
            save_image(bicubic_dir / image_name, sr_bicubic)

            # 创建空白 prompt 文件。
            with open(
                prompt_dir / prompt_name,
                mode="w",
                encoding="utf-8"
            ):
                pass

            saved_count += 1

        except (cv2.error, OSError, ValueError) as error:
            print(
                f"\nWarning: Failed to process image: {img_path}\n"
                f"Reason: {error}"
            )
            failed_count += 1

    print(
        f"{split_name}: saved={saved_count}, "
        f"failed={failed_count}"
    )


# =========================
# Main
# =========================

def main(
    root_in,
    save_dir="./dataset/BUSI",
    lr_size=128,
    gt_size=512,
    seed=42,
    ksize=5
):
    if lr_size <= 0:
        raise ValueError("lr_size must be greater than 0.")

    if gt_size <= 0:
        raise ValueError("gt_size must be greater than 0.")

    if lr_size > gt_size:
        raise ValueError(
            "lr_size should not be greater than gt_size."
        )

    print(f"Collecting images from: {root_in}")

    all_files = get_all_images(root_in)

    print(
        "Total valid images found "
        f"(excluding mask images): {len(all_files)}"
    )

    if len(all_files) == 0:
        print(
            "No valid images found. "
            "Please check the --input_path argument."
        )
        return

    train_files, val_files, test_files = split_dataset(
        all_files,
        seed=seed
    )

    print("\nDataset split:")
    print(f"Train: {len(train_files)}")
    print(f"Val:   {len(val_files)}")
    print(f"Test:  {len(test_files)}")
    print(f"Total: {len(all_files)}")

    print("\nProcessing splits...")

    save_split(
        split=train_files,
        root_in=root_in,
        save_dir=save_dir,
        split_name="Tra",
        lr_size=lr_size,
        gt_size=gt_size,
        ksize=ksize
    )

    save_split(
        split=val_files,
        root_in=root_in,
        save_dir=save_dir,
        split_name="Val",
        lr_size=lr_size,
        gt_size=gt_size,
        ksize=ksize
    )

    save_split(
        split=test_files,
        root_in=root_in,
        save_dir=save_dir,
        split_name="Test",
        lr_size=lr_size,
        gt_size=gt_size,
        ksize=ksize
    )

    print(
        "\nDone! BUSI dataset has been successfully "
        "processed into SR format."
    )
    print(f"Output directory: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Convert the BUSI ultrasound dataset "
            "into a super-resolution dataset."
        )
    )

    parser.add_argument(
        "--input_path",
        type=str,
        default="./rawdata/BUSI",
        help=(
            "Path to the original BUSI dataset. "
            "The directory may contain benign, malignant "
            "and normal subdirectories."
        )
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="./dataset/BUSI",
        help="Directory used to save the processed dataset."
    )

    parser.add_argument(
        "--lr_size",
        type=int,
        default=128,
        help="Width and height of the low-resolution image."
    )

    parser.add_argument(
        "--gt_size",
        type=int,
        default=512,
        help="Width and height of the Ground Truth image."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for dataset splitting."
    )

    parser.add_argument(
        "--ksize",
        type=int,
        default=5,
        help="Gaussian blur kernel size; must be a positive odd integer."
    )

    args = parser.parse_args()

    main(
        root_in=args.input_path,
        save_dir=args.save_dir,
        lr_size=args.lr_size,
        gt_size=args.gt_size,
        seed=args.seed,
        ksize=args.ksize
    )