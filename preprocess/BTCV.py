import os
import cv2
import numpy as np
import nibabel as nib
import argparse
from tqdm import tqdm
from pathlib import Path


# =========================
# Utils
# =========================

def make_dir(path):
    os.makedirs(path, exist_ok=True)


def _guess_axes_hwz(arr: np.ndarray):
    """推断医学图像的 H、W、Z 轴。通常 Z 轴（切片轴）尺寸最小。"""
    dims = list(arr.shape)
    axes = sorted(range(3), key=lambda i: dims[i], reverse=True)
    return axes[0], axes[1], axes[2]


def _to_hwz(arr: np.ndarray):
    """将 NumPy 数组维度转换为 (H, W, Z) 形式。"""
    h, w, z = _guess_axes_hwz(arr)
    return np.moveaxis(arr, [h, w, z], [0, 1, 2])


def hu_clip(x: np.ndarray, hu_min: float, hu_max: float):
    """对 CT 图像进行 HU 范围截断。"""
    x = x.astype(np.float32, copy=False)
    return np.clip(x, hu_min, hu_max)


def minmax_to_uint8(img2d: np.ndarray):
    """对二维图像进行 Min-Max 归一化，并转换为 uint8 格式。"""
    lo = img2d.min()
    hi = img2d.max()

    if hi > lo:
        img2d = (img2d - lo) / (hi - lo)
    else:
        img2d = np.zeros_like(img2d)

    return (img2d * 255).astype(np.uint8)


# =========================
# Data Loading & Splitting
# =========================

def list_images_from_btcv(base_dir: Path):
    """获取 imagesTr 和 imagesTs 中所有 .nii 或 .nii.gz 文件的名称基底。"""
    roots = [
        base_dir / "imagesTr",
        base_dir / "imagesTs",
    ]

    images = []

    for root in roots:
        if not root.exists():
            continue

        for path in sorted(root.glob("*.nii*")):
            name = path.name

            if name.endswith(".nii.gz"):
                images.append(name[:-7])
            elif name.endswith(".nii"):
                images.append(name[:-4])
            else:
                images.append(path.stem)

    # 在保持顺序的同时去除重复名称
    return list(dict.fromkeys(images))


def split_dataset(images, seed=42, ratios=(0.8, 0.1, 0.1)):
    """按照指定比例划分训练集、验证集和测试集。"""
    if len(ratios) != 3:
        raise ValueError("ratios 必须包含训练集、验证集和测试集三个比例。")

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios 三个比例之和必须等于 1。")

    rng = np.random.default_rng(seed)

    shuffled_images = images.copy()
    rng.shuffle(shuffled_images)

    total_count = len(shuffled_images)
    train_count = int(round(total_count * ratios[0]))
    val_count = int(round(total_count * ratios[1]))

    train_images = shuffled_images[:train_count]
    val_images = shuffled_images[train_count:train_count + val_count]
    test_images = shuffled_images[train_count + val_count:]

    return train_images, val_images, test_images


# =========================
# Processing
# =========================

def process_image(img, lr_size, gt_size, ksize=5):
    """
    生成 GT 和 LR 图像。

    1. GT：将原始二维 CT 切片缩放至 gt_size。
    2. LR：对原始二维 CT 切片进行高斯模糊，然后缩放至 lr_size。
    """
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("高斯核 ksize 必须是正奇数。")

    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC,
    )

    lr = cv2.GaussianBlur(
        img,
        (ksize, ksize),
        0,
    )

    lr = cv2.resize(
        lr,
        (lr_size, lr_size),
        interpolation=cv2.INTER_AREA,
    )

    return lr, gt


def process_one_image_and_save(
    base_dir,
    image_name,
    save_dir,
    split_name,
    lr_size,
    gt_size,
    hu_min,
    hu_max,
):
    """
    处理单个 NIfTI 文件。

    标签仅用于判断当前切片是否包含器官：
    - 没有器官标签的切片会被跳过；
    - 包含器官标签的切片会保留完整 CT 图像；
    - 不会将非器官区域置黑。
    """

    def find_file(folder, name):
        """在指定目录中查找 .nii 或 .nii.gz 文件。"""
        for extension in [".nii", ".nii.gz"]:
            file_path = folder / f"{name}{extension}"

            if file_path.exists():
                return file_path

        return None

    # 查找 CT 图像文件
    image_path = find_file(base_dir / "imagesTr", image_name)

    if image_path is None:
        image_path = find_file(base_dir / "imagesTs", image_name)

    # 查找标签文件
    # 例如 img0001 对应 label0001
    label_name = (
        "label" + image_name[3:]
        if image_name.startswith("img")
        else image_name
    )

    label_path = find_file(
        base_dir / "labelsTr",
        label_name,
    )

    # 测试集通常没有标签，因此没有标签的病例会被跳过
    if image_path is None or label_path is None:
        return 0

    # 加载 CT 图像和标签
    image_nifti = nib.load(str(image_path))
    label_nifti = nib.load(str(label_path))

    image_array = image_nifti.get_fdata()
    label_array = label_nifti.get_fdata()

    # 当前代码仅处理三维 NIfTI 图像
    if image_array.ndim != 3 or label_array.ndim != 3:
        print(
            f"Skipping {image_name}: "
            f"expected 3D data, got image shape {image_array.shape} "
            f"and label shape {label_array.shape}."
        )
        return 0

    # 统一转换为 (H, W, Z)
    image_hwz = _to_hwz(image_array).astype(np.float32)
    label_hwz = _to_hwz(label_array).astype(np.int16)

    if image_hwz.shape != label_hwz.shape:
        print(
            f"Skipping {image_name}: "
            f"image shape {image_hwz.shape} does not match "
            f"label shape {label_hwz.shape}."
        )
        return 0

    # 创建当前数据划分的保存目录
    lr_dir = save_dir / split_name / "lr"
    gt_dir = save_dir / split_name / "gt"
    prompt_dir = save_dir / split_name / "prompt"
    bicubic_dir = save_dir / split_name / "sr_bicubic"

    for directory in [
        lr_dir,
        gt_dir,
        prompt_dir,
        bicubic_dir,
    ]:
        make_dir(directory)

    saved_count = 0

    # 遍历 Z 轴上的所有切片
    for slice_index in range(image_hwz.shape[2]):
        label_2d = label_hwz[:, :, slice_index]

        # 标签仅用于筛选切片。
        # 如果当前切片没有任何器官标签，则跳过。
        if np.max(label_2d) == 0:
            continue

        image_2d = image_hwz[:, :, slice_index]

        # HU 截断
        image_2d = hu_clip(
            image_2d,
            hu_min,
            hu_max,
        )

        # 转换为 0～255 的 uint8 图像
        # 保留完整 CT 切片，不使用标签进行掩码。
        image_uint8 = minmax_to_uint8(image_2d)

        # 生成 LR 和 GT
        lr, gt = process_image(
            image_uint8,
            lr_size,
            gt_size,
        )

        # 对 LR 进行双三次插值，生成基准超分辨率结果
        sr_bicubic = cv2.resize(
            lr,
            (gt_size, gt_size),
            interpolation=cv2.INTER_CUBIC,
        )

        # 输出文件名
        image_filename = (
            f"{image_name}_slice{slice_index:03d}.png"
        )
        prompt_filename = (
            f"{image_name}_slice{slice_index:03d}.txt"
        )

        # 保存图像
        lr_saved = cv2.imwrite(
            str(lr_dir / image_filename),
            lr,
        )

        gt_saved = cv2.imwrite(
            str(gt_dir / image_filename),
            gt,
        )

        bicubic_saved = cv2.imwrite(
            str(bicubic_dir / image_filename),
            sr_bicubic,
        )

        if not all([lr_saved, gt_saved, bicubic_saved]):
            print(
                f"Warning: failed to save one or more files "
                f"for {image_filename}."
            )
            continue

        # 创建空的 prompt 文本文件
        with open(
            prompt_dir / prompt_filename,
            "w",
            encoding="utf-8",
        ):
            pass

        saved_count += 1

    return saved_count


# =========================
# Main
# =========================

def main(args):
    base_dir = Path(args.base_dir)
    save_dir = Path(args.save_dir)

    if args.lr_size <= 0:
        raise ValueError("--lr_size 必须大于 0。")

    if args.gt_size <= 0:
        raise ValueError("--gt_size 必须大于 0。")

    if args.hu_min >= args.hu_max:
        raise ValueError("--hu_min 必须小于 --hu_max。")

    print(f"Collecting NIfTI files from {base_dir} ...")

    images = list_images_from_btcv(base_dir)

    print(f"Total NIfTI files found: {len(images)}")

    if len(images) == 0:
        print("No files found. Please check your --base_dir.")
        return

    # 划分训练集、验证集和测试集
    train_images, val_images, test_images = split_dataset(
        images,
        seed=args.seed,
    )

    print(
        f"Dataset split: "
        f"Train={len(train_images)}, "
        f"Val={len(val_images)}, "
        f"Test={len(test_images)}"
    )

    total_saved = 0

    print("\nProcessing splits...")

    split_data = [
        ("Tra", train_images),
        ("Val", val_images),
        ("Test", test_images),
    ]

    for split_name, image_list in split_data:
        split_saved = 0

        for image_name in tqdm(
            image_list,
            desc=f"Processing {split_name}",
        ):
            saved_count = process_one_image_and_save(
                base_dir=base_dir,
                image_name=image_name,
                save_dir=save_dir,
                split_name=split_name,
                lr_size=args.lr_size,
                gt_size=args.gt_size,
                hu_min=args.hu_min,
                hu_max=args.hu_max,
            )

            split_saved += saved_count
            total_saved += saved_count

        print(
            f"{split_name}: successfully saved "
            f"{split_saved} valid slices."
        )

    print(
        f"\nDone! Successfully processed "
        f"{total_saved} valid slices."
    )
    print(
        "Slices without organ labels were skipped. "
        "The complete CT image region was preserved."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Process BTCV CT volumes into LR, GT and "
            "bicubic super-resolution image pairs."
        )
    )

    # 路径参数
    parser.add_argument(
        "--base_dir",
        type=str,
        default="./rawdata/BTCV",
        help="Path to the original BTCV dataset.",
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="./dataset/BTCV",
        help="Directory used to save the processed dataset.",
    )

    # 分辨率参数
    parser.add_argument(
        "--lr_size",
        type=int,
        default=128,
        help="Width and height of the low-resolution image.",
    )

    parser.add_argument(
        "--gt_size",
        type=int,
        default=512,
        help="Width and height of the ground-truth image.",
    )

    # CT 窗宽窗位参数
    parser.add_argument(
        "--hu_min",
        type=float,
        default=-125.0,
        help="Minimum HU value used for clipping.",
    )

    parser.add_argument(
        "--hu_max",
        type=float,
        default=275.0,
        help="Maximum HU value used for clipping.",
    )

    # 随机种子
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for dataset splitting.",
    )

    arguments = parser.parse_args()
    main(arguments)