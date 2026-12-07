"""把多类别 mask 反向转成 labelme JSON（annotation_2_mask.py 的逆操作）。

用法（在 code_clean/ 下执行）：

    python tools/mask_2_annotation.py -m data/water/masks \
        -o data/water/annotations --labels dataset1/labels.txt

mask 像素值 = labels.txt 的行号；0 作为 clean 背景不生成 shape，255 视为 ignore
跳过。默认会为全 clean 的 mask 也写出空 shapes 的 JSON，便于保留负样本；
加 --skip-empty 则不写。

轮廓抽取参数和 prelabel.py 一致（min-area / epsilon），生成的 annotation 可直接
被 annotation_2_mask.py 转回 mask。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from tools.prelabel import image_relpath, load_id_to_name, mask_to_shapes  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
IGNORE = 255
LABELME_VERSION = "5.0.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="mask -> labelme JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-m", "--masks", type=Path, required=True,
                        help="mask 目录（递归）")
    parser.add_argument("-o", "--annotations", type=Path, required=True,
                        help="labelme JSON 输出目录")
    parser.add_argument("-i", "--images", type=Path, default=None,
                        help="原图目录；默认按 masks 的同级 images/ 推断")
    parser.add_argument("--labels", type=Path, default=PKG_ROOT / "dataset1/labels.txt",
                        help="标签表，行号 = 类别 ID；默认 dataset1/labels.txt")
    parser.add_argument("--min-area", type=float, default=16.0,
                        help="小于该像素数的连通块丢弃，默认 16")
    parser.add_argument("--epsilon", type=float, default=0.002,
                        help="多边形抽稀系数，默认 0.002；0 表示不抽稀")
    parser.add_argument("--skip-empty", action="store_true",
                        help="全 clean 的 mask 不写 JSON")
    parser.add_argument("--overwrite", action="store_true",
                        help="JSON 已存在时覆盖")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PKG_ROOT / path)


def infer_images_dir(mask_dir: Path) -> Path | None:
    parts = list(mask_dir.parts)
    for index in reversed(range(len(parts))):
        if parts[index].lower() == "masks":
            candidate = Path(*parts[:index], "images", *parts[index + 1:])
            return candidate if candidate.is_dir() else None
    sibling = mask_dir.parent / "images"
    return sibling if sibling.is_dir() else None


def find_image(images_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    mask_dir = resolve(args.masks)
    out_dir = resolve(args.annotations)
    images_dir = resolve(args.images) if args.images is not None else infer_images_dir(mask_dir)
    labels_path = resolve(args.labels)

    if not mask_dir.is_dir():
        raise FileNotFoundError(f"mask 目录不存在: {mask_dir}")
    if images_dir is None or not images_dir.is_dir():
        raise FileNotFoundError(
            f"找不到原图目录: {images_dir}；请用 -i 指定"
        )
    if not labels_path.is_file():
        raise FileNotFoundError(f"labels 文件不存在: {labels_path}")

    classes = {cid: name for cid, name in load_id_to_name(labels_path).items()
               if cid != IGNORE}
    allowed = set(classes) | {0, IGNORE}
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(mask_dir.rglob("*.png"))
    print(f"masks   : {mask_dir}（{len(mask_files)} 张）")
    print(f"images  : {images_dir}")
    print(f"output  : {out_dir}")
    print("classes : " + "  ".join(f"{cid}={name}" for cid, name in sorted(classes.items())))
    print(f"min_area={args.min_area}  epsilon={args.epsilon}\n")

    written = skipped = empty = dropped_total = 0
    missing_images: list[str] = []
    size_bad: list[str] = []
    unknown_values: set[int] = set()
    shape_counts: dict[str, int] = {name: 0 for name in classes.values()}

    for mask_path in mask_files:
        stem = mask_path.stem
        json_path = out_dir / f"{stem}.json"
        if json_path.exists() and not args.overwrite:
            skipped += 1
            continue

        image_path = find_image(images_dir, stem)
        if image_path is None:
            missing_images.append(stem)
            continue

        with Image.open(mask_path) as handle:
            mask = np.asarray(handle)
        with Image.open(image_path) as handle:
            width, height = handle.size
        if mask.shape[:2] != (height, width):
            size_bad.append(f"{stem}: mask {mask.shape[:2]} vs image {(height, width)}")
            continue

        values = {int(v) for v in np.unique(mask)}
        unknown = sorted(values - allowed)
        if unknown:
            unknown_values.update(unknown)
            print(f"  [warn] {stem} 有未定义类别 {unknown}，已跳过这些像素")

        shapes, dropped = mask_to_shapes(mask, classes, args.min_area, args.epsilon)
        dropped_total += dropped
        if not shapes:
            empty += 1
            if args.skip_empty:
                continue

        payload = {
            "version": LABELME_VERSION,
            "flags": {},
            "shapes": shapes,
            "imagePath": image_relpath(image_path, out_dir),
            "imageData": None,
            "imageHeight": int(height),
            "imageWidth": int(width),
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        written += 1
        for shape in shapes:
            shape_counts[shape["label"]] = shape_counts.get(shape["label"], 0) + 1
        print(f"  {stem:<40} shapes={len(shapes)}")

    print(f"\n写出 JSON {written}，跳过已存在 {skipped}，空标注 {empty}，"
          f"丢弃小块 {dropped_total}")
    if any(shape_counts.values()):
        print("逐类 shape: " + "  ".join(f"{k}={v}" for k, v in shape_counts.items() if v))
    if unknown_values:
        print(f"未定义类别值: {sorted(unknown_values)}（检查 --labels 和 mask 是否一致）")
    if missing_images:
        print(f"[warn] {len(missing_images)} 张 mask 找不到同名原图，未写 JSON")
    if size_bad:
        print(f"[warn] {len(size_bad)} 张 mask 与原图尺寸不一致，未写 JSON")
        for item in size_bad[:10]:
            print(f"  {item}")
    print(f"输出 -> {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误: {exc}")
        raise SystemExit(1)
