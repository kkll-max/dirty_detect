"""把 glare_1127 的 640×448 原图裁成 640×384，只裁下边。

默认输入 : classes_data/glare_1127/images0
默认输出 : classes_data/glare_1127/images

保留顶部 384 行，丢弃底部 64 行；宽度不变。只处理尺寸正好是
640×448（W×H）的图，其他尺寸跳过并报告，避免误裁。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = PKG_ROOT / "classes_data/glare_pm17/images0"
DEFAULT_DST = PKG_ROOT / "classes_data/glare_pm17/images"
SRC_SIZE = (640, 448)   # W, H
DST_SIZE = (640, 384)   # W, H
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="640×448 -> 640×384，只裁下边，保留上边",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_SRC,
                        help=f"输入目录，默认 {DEFAULT_SRC}")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_DST,
                        help=f"输出目录，默认 {DEFAULT_DST}")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出已存在时覆盖")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计，不写文件")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG/WebP 保存质量，默认 95")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (PKG_ROOT / path)


def collect_images(source: Path, exclude: Path | None) -> list[Path]:
    skip = exclude.resolve() if exclude is not None else None

    def blocked(path: Path) -> bool:
        return skip is not None and path.resolve().is_relative_to(skip)

    files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        and not p.name.startswith(".") and not blocked(p)
    )
    if not files:
        raise FileNotFoundError(f"目录下没有图片: {source}")
    return files


def save_kwargs(path: Path, quality: int) -> dict:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return {"quality": quality, "subsampling": 0}
    if suffix == ".webp":
        return {"quality": quality}
    if suffix == ".png":
        return {"optimize": True}
    return {}


def main() -> None:
    args = parse_args()
    source = resolve(args.input)
    output = resolve(args.output)
    if not source.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {source}")
    if source.resolve() == output.resolve():
        raise ValueError("输出目录不能和输入目录相同，会覆盖原图")
    if output.is_relative_to(source.resolve()):
        raise ValueError("输出目录不能放在输入目录里面")

    images = collect_images(source, exclude=output)
    print(f"input   : {source}")
    print(f"output  : {output}")
    print(f"crop    : {SRC_SIZE[0]}×{SRC_SIZE[1]} -> {DST_SIZE[0]}×{DST_SIZE[1]}，"
          f"保留上边 {DST_SIZE[1]} 行，裁掉下边 {SRC_SIZE[1] - DST_SIZE[1]} 行")
    print(f"images  : {len(images)} 张\n")

    written = skipped = wrong_size = failed = 0
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)

    for path in images:
        rel = path.relative_to(source)
        out_path = output / rel
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            with Image.open(path) as handle:
                image = ImageOps.exif_transpose(handle)
                width, height = image.size
                if (width, height) != SRC_SIZE:
                    wrong_size += 1
                    print(f"  [skip] {rel.as_posix():<36} 尺寸 {width}×{height}，"
                          f"不是 {SRC_SIZE[0]}×{SRC_SIZE[1]}")
                    continue
                cropped = image.crop((0, 0, DST_SIZE[0], DST_SIZE[1]))
                if args.dry_run:
                    written += 1
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cropped.save(out_path, **save_kwargs(out_path, args.quality))
            written += 1
            print(f"  {rel.as_posix():<40} {width}×{height} -> "
                  f"{DST_SIZE[0]}×{DST_SIZE[1]}")
        except Exception as exc:  # noqa: BLE001 - 单张坏图不中断整批
            failed += 1
            print(f"  [fail] {rel.as_posix():<36} {type(exc).__name__}: {exc}")

    action = "待裁剪" if args.dry_run else "已写出"
    print(f"\n{action} {written} 张，跳过已存在 {skipped}，尺寸不符 {wrong_size}，"
          f"失败 {failed}")
    if args.dry_run:
        print("（--dry-run，没有写任何文件）")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误: {exc}")
        raise SystemExit(1)
