import os
import cv2
import random
import argparse
from tqdm import tqdm


def make_dir(path):
    os.makedirs(path, exist_ok=True)


def get_all_images(root):
    """
    REFUGE2 原始结构类似：
        REFUGE2/
        ├── train/
        │   ├── images/
        │   └── mask/
        ├── val/
        │   ├── images/
        │   └── mask/
        └── test/
            ├── images/
            └── mask/

    这里只读取 images，不使用 mask。
    """
    exts = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]
    all_imgs = []

    for sub in ["train", "val", "test"]:
        folder = os.path.join(root, sub, "images")

        if not os.path.exists(folder):
            print(f"Warning: {folder} does not exist, skip.")
            continue

        for f in sorted(os.listdir(folder)):
            if any(f.lower().endswith(e) for e in exts):
                all_imgs.append(os.path.join(folder, f))

    return sorted(all_imgs)


def split_dataset(files, seed=42):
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


def process_image(img_path, lr_size, gt_size, ksize=5):
    """
    REFUGE2 是 RGB 彩色眼底图像。

    cv2.imread 默认读取为 BGR。
    这里使用 cv2.imwrite 保存，因此不需要额外转 RGB。
    """
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)

    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")

    # GT
    gt = cv2.resize(
        img,
        (gt_size, gt_size),
        interpolation=cv2.INTER_CUBIC
    )

    # LR pipeline: blur -> downsample -> upsample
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


def get_new_name(path):
    """
    防止 train / val / test 中存在同名图片，
    输出统一保存为 PNG。
    """
    base = os.path.splitext(os.path.basename(path))[0]

    parts = path.replace("\\", "/").split("/")
    old_split = "unknown"

    for s in ["train", "val", "test"]:
        if s in parts:
            old_split = s
            break

    return f"{old_split}_{base}.png"


def change_ext_to_txt(filename):
    """
    将图像文件名后缀改成 .txt
    """
    base = os.path.splitext(filename)[0]
    return base + ".txt"


def save_split(split, save_dir, split_name, lr_size, gt_size):
    """
    按 ACDC 代码的输出方式保存：

        save_dir/
        ├── Tra/
        │   ├── lr/
        │   ├── gt/
        │   ├── sr_bicubic/
        │   └── prompt/
        ├── Val/
        └── Test/
    """
    lr_dir = os.path.join(save_dir, split_name, "lr")
    gt_dir = os.path.join(save_dir, split_name, "gt")
    prompt_dir = os.path.join(save_dir, split_name, "prompt")
    bicubic_dir = os.path.join(save_dir, split_name, "sr_bicubic")

    make_dir(lr_dir)
    make_dir(gt_dir)
    make_dir(prompt_dir)
    make_dir(bicubic_dir)

    for path in tqdm(split, desc=f"Processing {split_name}"):
        # 1. 生成 LR 和 GT
        lr, gt = process_image(path, lr_size, gt_size)

        # 2. 生成 SR Bicubic
        # 注意：这里和你给的 ACDC 代码保持一致。
        # 因为 lr 已经被 resize 回 gt_size，所以这里本质上尺寸不再变化。
        sr_bicubic = cv2.resize(
            lr,
            (gt_size, gt_size),
            interpolation=cv2.INTER_CUBIC
        )

        # 3. 文件名
        name_png = get_new_name(path)
        name_txt = change_ext_to_txt(name_png)

        # 4. 保存图像
        cv2.imwrite(os.path.join(lr_dir, name_png), lr)
        cv2.imwrite(os.path.join(gt_dir, name_png), gt)
        cv2.imwrite(os.path.join(bicubic_dir, name_png), sr_bicubic)

        # 5. 生成空白 prompt txt
        with open(os.path.join(prompt_dir, name_txt), "w", encoding="utf-8") as f:
            pass


def main(
    root_in,
    save_dir="./dataset/REFUGE2",
    lr_size=256,
    gt_size=512,
    seed=42
):
    print("Collecting REFUGE2 images...")

    all_imgs = get_all_images(root_in)

    print(f"Total images: {len(all_imgs)}")

    if len(all_imgs) == 0:
        raise RuntimeError("No images found. Please check input_path.")

    train, val, test = split_dataset(all_imgs, seed)

    print(f"Train images: {len(train)}")
    print(f"Val images: {len(val)}")
    print(f"Test images: {len(test)}")

    print("Processing Splits...")

    save_split(
        train,
        save_dir,
        "Tra",
        lr_size,
        gt_size
    )

    save_split(
        val,
        save_dir,
        "Val",
        lr_size,
        gt_size
    )

    save_split(
        test,
        save_dir,
        "Test",
        lr_size,
        gt_size
    )

    print("Done!")
    print(f"Saved to: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_path",
        type=str,
        default="./rawdata/REFUGE2",
        help="Path of original REFUGE2 dataset."
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="./dataset/REFUGE2",
        help="Save path of the processed REFUGE2 dataset."
    )

    parser.add_argument(
        "--lr_size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--gt_size",
        type=int,
        default=512
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    main(
        root_in=args.input_path,
        save_dir=args.save_dir,
        lr_size=args.lr_size,
        gt_size=args.gt_size,
        seed=args.seed
    )