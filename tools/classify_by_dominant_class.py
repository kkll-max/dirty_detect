#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 mask 的主导类别把数据集按照类别分类
用法：
    python tools/classify_by_dominant_class.py --dry-run
    python tools/classify_by_dominant_class.py --mode copy
    python tools/classify_by_dominant_class.py --priority glare_dot --clean-out
    python tools/classify_by_dominant_class.py --layout flat --out classes_data
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
MASK_IGNORE = 255
# 与 dataset4/labels.txt 保持一致；仅在没有 labels.txt 时使用
FALLBACK_CLASSES = ["clean", "dirt_dot", "glare", "water", "grass_residue", "glare_dot"]
# role-split: <class>/<role>/<split>/...  split-role: <class>/<split>/<role>/...
# flat:       <class>/<role>/...
LAYOUTS = ("role-split", "split-role", "flat")


def load_classes(root: Path) -> list[str]:
    """优先读 <root>/labels.txt，否则用 dataset4 的 6 类列表。"""
    labels = root / "labels.txt"
    if not labels.is_file():
        return list(FALLBACK_CLASSES)
    names = [line.strip() for line in labels.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not names:
        raise ValueError(f"{labels} 是空的")
    if names[0] != "clean":
        raise ValueError(f"{labels} 的第一个类别必须是 clean，当前是 {names[0]}")
    if len(set(names)) != len(names):
        raise ValueError(f"{labels} 有重复类别: {names}")
    return names


def classify_mask(mask: np.ndarray,
                  num_classes: int,
                  priority: int | None = None) -> tuple[int, np.ndarray]:
    """返回 (类别 id, 每类像素计数)。

    priority 指定后，只要该类别有任一像素就归到它（例如 glare_dot），
    其余图片仍按非 clean 类中面积最大的类别划分。
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    valid = mask != MASK_IGNORE
    counts = np.zeros(num_classes, dtype=np.int64)
    if not valid.any():
        return 0, counts
    values = mask[valid].astype(np.int64)
    unknown = values[values >= num_classes]
    if unknown.size:
        raise ValueError(f"mask 中出现未知类别值 {np.unique(unknown)}；"
                         f"当前 {num_classes} 类，应为 0..{num_classes - 1} 或 255")
    counts = np.bincount(values, minlength=num_classes)[:num_classes]
    if priority is not None and counts[priority] > 0:
        return priority, counts
    if counts[1:].sum() == 0:
        return 0, counts
    return 1 + int(np.argmax(counts[1:])), counts


def path_for(out: Path, cls: str, split: str, layout: str, role: str, name: str) -> Path:
    """按布局拼出 <out>/... 下某个文件的路径。"""
    if layout == "role-split":
        return out / cls / role / split / name
    if layout == "split-role":
        return out / cls / split / role / name
    return out / cls / role / name


def place(src: Path, dst: Path, mode: str, overwrite: bool) -> str:
    """把 src 放到 dst，返回 link / copy / move / skipped。"""
    if dst.exists():
        if not overwrite:
            return "skipped"
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    if mode == "move":
        shutil.move(str(src), str(dst))
        return "move"
    try:
        os.link(src, dst)
        return "link"
    except OSError:  # 跨盘等无法硬链接的情况
        shutil.copy2(src, dst)
        return "copy"


def write_annotation(src: Path, dst: Path, image_dst: Path, overwrite: bool) -> str:
    """复制 JSON，并把 imagePath 改成从 annotations/ 指向 images/ 的相对路径。"""
    if dst.exists():
        if not overwrite:
            return "skipped"
        dst.unlink()
    data = json.loads(src.read_text(encoding="utf-8"))
    data["imagePath"] = os.path.relpath(image_dst, dst.parent)
    dst.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return "write"


def check_paths(root: Path, out: Path) -> None:
    """防止把输出写进原数据目录（尤其是 images/masks/annotations）。"""
    if out == root:
        raise SystemExit("--out 不能等于 --root")
    for role in ("images", "masks", "annotations"):
        role_root = root / role
        if out == role_root or role_root in out.parents:
            raise SystemExit(f"--out 不能放在源数据目录 {role_root} 内")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按最大脏污类别划分数据集")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "dataset4",
                        help="数据集根目录（含 images/ masks/ annotations/ labels.txt）")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/class_data",
                        help="输出根目录，下建各类别文件夹")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="要处理的 split，默认 train val")
    parser.add_argument("--mode", choices=["link", "copy", "move"], default="link",
                        help="图片/mask 的处理方式；annotation 始终复制并改写 imagePath")
    parser.add_argument("--layout", choices=LAYOUTS, default="role-split",
                        help="输出布局，默认 role-split: <class>/images/<split>/")
    parser.add_argument("--keep-split", action="store_true",
                        help="兼容旧参数，等价于 --layout split-role")
    parser.add_argument("--clean-out", action="store_true",
                        help="写之前删除 <out>/<class>/ 下的旧内容，避免旧归类残留")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的目标文件")
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    parser.add_argument("--priority", type=str, default=None,
                        help="优先类别名；mask 含该类别任一像素就归到它（如 glare_dot）")
    parser.add_argument("--csv", type=Path, default=None,
                        help="分类明细 CSV，默认 <out>/classification.csv")
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    root: Path = args.root.resolve()
    out: Path = args.out.resolve()
    csv_path = (args.csv or (out / "classification.csv")).resolve()
    check_paths(root, out)
    classes = load_classes(root)
    layout = "split-role" if args.keep_split else args.layout

    priority = None
    if args.priority is not None:
        if args.priority not in classes[1:]:
            raise SystemExit(f"--priority {args.priority!r} 必须是 clean 之外的类别 {classes[1:]}")
        priority = classes.index(args.priority)

    print(f"数据集: {root}")
    print(f"类别({len(classes)}): {', '.join(classes)}")
    print(f"输出: {out}  布局: {layout}")
    if priority is not None:
        print(f"优先类别: {classes[priority]}")

    for split in args.splits:
        if not (root / "images" / split).is_dir():
            raise SystemExit(f"缺少目录: {root / 'images' / split}")

    # 平铺布局下 train/val 同名文件会互相覆盖，先查一遍
    if layout == "flat":
        seen: dict[str, str] = {}
        for split in args.splits:
            for p in (root / "images" / split).iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    if p.name in seen:
                        raise SystemExit(f"flat 布局下文件名冲突: {p.name} "
                                         f"同时出现在 {seen[p.name]} 和 {split}")
                    seen[p.name] = split

    if not args.dry_run:
        if args.clean_out:
            removed = 0
            for name in classes:
                cls_dir = out / name
                if cls_dir.is_dir():
                    for p in cls_dir.iterdir():
                        if p.is_dir():
                            shutil.rmtree(p)
                        else:
                            p.unlink()
                        removed += 1
            print(f"clean-out: 清空旧类别目录 {removed} 项")
        for name in classes:
            (out / name).mkdir(parents=True, exist_ok=True)

    rows: list[list] = []
    summary: dict[tuple[str, str], int] = {}
    actions = {"link": 0, "copy": 0, "move": 0, "write": 0, "skipped": 0}
    missing_masks: list[str] = []
    missing_annotations: list[str] = []

    for split in args.splits:
        image_dir = root / "images" / split
        mask_dir = root / "masks" / split
        ann_dir = root / "annotations" / split
        images = sorted(p for p in image_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        print(f"[{split}] {len(images)} 张图片")

        for idx, src in enumerate(images, 1):
            mask_path = mask_dir / f"{src.stem}.png"
            if not mask_path.is_file():
                missing_masks.append(str(mask_path))
                continue
            with Image.open(mask_path) as im:
                mask = np.asarray(im)
            cls_id, counts = classify_mask(mask, len(classes), priority)
            cls_name = classes[cls_id]
            valid_px = int(counts.sum())

            summary[(split, cls_name)] = summary.get((split, cls_name), 0) + 1
            image_dst = path_for(out, cls_name, split, layout, "images", src.name)
            mask_dst = path_for(out, cls_name, split, layout, "masks", mask_path.name)
            ann_src = ann_dir / f"{src.stem}.json"
            ann_dst = path_for(out, cls_name, split, layout, "annotations", ann_src.name)
            rows.append([split, src.name, cls_name, *counts.tolist(), valid_px,
                         image_dst.relative_to(out), mask_dst.relative_to(out),
                         ann_dst.relative_to(out) if ann_src.is_file() else ""])

            if args.dry_run:
                continue
            for d in (image_dst.parent, mask_dst.parent, ann_dst.parent):
                d.mkdir(parents=True, exist_ok=True)
            actions[place(src, image_dst, args.mode, args.overwrite)] += 1
            actions[place(mask_path, mask_dst, args.mode, args.overwrite)] += 1
            if ann_src.is_file():
                actions[write_annotation(ann_src, ann_dst, image_dst, args.overwrite)] += 1
            else:
                missing_annotations.append(str(ann_src))

            if idx % 500 == 0:
                print(f"  {idx}/{len(images)}")

    print("\n类别分布：")
    width = max(12, *(len(c) for c in classes))
    print(f"{'split':6s} " + " ".join(f"{c:>{width}s}" for c in classes) + "       total")
    for split in args.splits:
        nums = [summary.get((split, c), 0) for c in classes]
        print(f"{split:6s} " + " ".join(f"{n:>{width}d}" for n in nums) + f" {sum(nums):11d}")
    totals = [sum(summary.get((s, c), 0) for s in args.splits) for c in classes]
    print(f"{'ALL':6s} " + " ".join(f"{n:>{width}d}" for n in totals) + f" {sum(totals):11d}")

    for label, items in (("mask", missing_masks), ("annotation", missing_annotations)):
        if items:
            print(f"\n缺少 {label}: {len(items)} 个（前 5 个）")
            for p in items[:5]:
                print("  ", p)

    if args.dry_run:
        print("\n(dry-run，未写入任何文件)")
        return 0

    print("\n文件操作:", ", ".join(f"{k}={v}" for k, v in actions.items()))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "image", "class", *classes, "valid_px",
                         "image_out", "mask_out", "annotation_out"])
        writer.writerows(rows)
    print("明细:", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
