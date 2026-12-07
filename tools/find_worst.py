"""在 val 上跑 best.pt，按脏污类别保存预测与 GT 差异超过阈值的帧。

类别名从权重自带的 names 读取，dataset4 的 6 类
（clean/dirt_dot/glare/water/grass_residue/glare_dot）都能直接用。
clean 单独汇总：GT 全 clean 但预测出脏污的帧记到 clean 下（蓝=误检）；
其余脏污类按 miss+false 统计（GT clean 帧的误检同时也会记在对应脏类下）。

输出：
    temp/chayi/<class>/<stem>_iou.._m.._f...png   每张 4 联图：
        原图 | GT 叠加 | 预测叠加 | 该类错误图（红=漏检，蓝=误检，白=命中）
    temp/chayi/selected.csv     达到阈值的清单
    temp/chayi/all_records.csv  所有帧的分类别统计（用于选阈值）
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parents[1]
# 类别名 -> BGR，和 dataset4 的 6 类对应（prelabel.py 的 CLASS_RGB 为 RGB）。
# glare_dot 用品红，和 glare 的黄色区分。
COLORS_BY_NAME = {
    "dirt_dot": (42, 42, 165),      # #a52a2a
    "glare": (0, 255, 255),         # #ffff00
    "water": (255, 0, 0),           # #0000ff
    "grass_residue": (0, 200, 0),   # #00c800
    "glare_dot": (255, 0, 255),     # #ff00ff
}
FALLBACK_COLORS = ((255, 160, 0), (160, 0, 255), (0, 255, 255), (128, 128, 0))
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def crop_box(h: int, w: int, th: int = 384, tw: int = 640) -> tuple[int, int, int, int]:
    target = tw / th
    src = w / h
    if abs(src - target) < 1e-6:
        return 0, 0, h, w
    if src > target:
        nw = round(h * target)
        return 0, (w - nw) // 2, h, nw
    nh = round(w / target)
    return (h - nh) // 2, 0, nh, w


def load_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    img = cv2.imread(str(image_path))
    gt = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if img is None or gt is None:
        return None
    if gt.ndim == 3:
        gt = gt[..., 0]
    if gt.shape != img.shape[:2]:
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    top, left, ch, cw = crop_box(img.shape[0], img.shape[1])
    return img[top:top + ch, left:left + cw], gt[top:top + ch, left:left + cw]


def overlay_classes(img: np.ndarray, mask: np.ndarray,
                    colors: dict[int, tuple[int, int, int]],
                    alpha: float = 0.45) -> np.ndarray:
    out = img.copy()
    for c, color in colors.items():
        sel = mask == c
        if sel.any():
            out[sel] = (out[sel].astype(np.float32) * (1 - alpha)
                        + np.array(color, np.float32) * alpha).astype(np.uint8)
    return out


def put_label(img: np.ndarray, text: str, y: int = 22) -> None:
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def render(rec: dict, image_path: Path, mask_path: Path, pred_path: Path,
           colors: dict[int, tuple[int, int, int]]) -> np.ndarray:
    pair = load_pair(image_path, mask_path)
    if pair is None:
        raise RuntimeError(f"读不了 {image_path}")
    img, gt = pair
    pred = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    c = rec["cls"]

    if rec["name"].lower() == "clean":  # GT 全 clean：所有脏类预测都是误检
        false = pred != 0
        missed = np.zeros_like(false)
        hit = np.zeros_like(false)
    else:
        missed = (gt == c) & (pred != c)
        false = (pred == c) & (gt != c)
        hit = (gt == c) & (pred == c)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    err = cv2.cvtColor((gray * 0.6).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    err[missed] = (0, 0, 255)     # 红：GT 有、预测漏
    err[false] = (255, 0, 0)      # 蓝：预测有、GT 没有
    err[hit] = (255, 255, 255)    # 白：命中

    panels = [img, overlay_classes(img, gt, colors),
              overlay_classes(img, pred, colors), err]
    put_label(panels[0], f"{rec['name']}  {rec['stem']}")
    put_label(panels[1], "GT")
    put_label(panels[2], "pred")
    put_label(panels[3], "err: red=miss blue=false white=hit")
    put_label(panels[3], f"IoU {rec['iou']:.2f}  miss {rec['missed']}  false {rec['false']}", y=46)
    return np.hstack(panels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=PKG / "runs0/1204_y26n_scratch/weights/best.pt")
    ap.add_argument("--images", type=Path, default=PKG / "dataset4/images/val")
    ap.add_argument("--masks", type=Path, default=PKG / "dataset4/masks/val")
    ap.add_argument("--out", type=Path, default=PKG / "temp/chayi")
    ap.add_argument("--min-px", type=int, default=1000,
                    help="每类差异像素阈值（miss+false），超过即保存")
    ap.add_argument("--max-per-class", type=int, default=0, help="每类最多保存张数（0=不限）")
    ap.add_argument("--dry-run", action="store_true", help="只统计、不写对比图")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    raw_names = getattr(model, "names", None) or {}
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}
    # 脏污类参与 miss/false 统计；clean 只做“GT 全 clean 的误检”汇总
    classes = {cid: name for cid, name in sorted(names.items()) if name.lower() != "clean"}
    clean_ids = [cid for cid, name in names.items() if name.lower() == "clean"]
    clean_id = clean_ids[0] if clean_ids else None
    stat_classes = dict(classes)
    if clean_id is not None:
        stat_classes[clean_id] = "clean"
    if not classes:
        raise SystemExit("权重里没有类别名")
    colors: dict[int, tuple[int, int, int]] = {}
    fallback = 0
    for cid, name in classes.items():
        color = COLORS_BY_NAME.get(name.lower())
        if color is None:
            color = FALLBACK_COLORS[fallback % len(FALLBACK_COLORS)]
            fallback += 1
        colors[cid] = color
    print("类别: " + "  ".join(f"{cid}={name}" for cid, name in classes.items()))

    items = []
    for p in sorted(args.images.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        mp = args.masks / f"{p.stem}.png"
        if mp.is_file():
            items.append((p, mp))
    print(f"val 图像 {len(items)} 张")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    preds_dir = out / "_preds"
    preds_dir.mkdir(exist_ok=True)
    for c in stat_classes.values():
        (out / c).mkdir(exist_ok=True)

    records = []
    skipped = 0
    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        crops, metas = [], []
        for ip, mp in chunk:
            pair = load_pair(ip, mp)
            if pair is None:
                skipped += 1
                continue
            crops.append(pair[0])
            metas.append((ip, mp, pair[1]))
        if not crops:
            continue
        results = model.predict(crops, imgsz=args.imgsz, device=args.device,
                                verbose=False, batch=args.batch)
        for res, (ip, mp, gt) in zip(results, metas):
            pred = res.semantic_mask.data.cpu().numpy().astype(np.uint8)
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(preds_dir / f"{ip.stem}.png"), pred)
            for c, name in classes.items():
                gt_c = gt == c
                pr_c = pred == c
                gt_px = int(gt_c.sum())
                pr_px = int(pr_c.sum())
                if gt_px == 0 and pr_px == 0:
                    continue
                inter = int(np.logical_and(gt_c, pr_c).sum())
                missed = gt_px - inter
                false = pr_px - inter
                union = gt_px + pr_px - inter
                records.append({
                    "stem": ip.stem, "cls": c, "name": name,
                    "gt_px": gt_px, "pred_px": pr_px, "inter": inter,
                    "missed": missed, "false": false, "score": missed + false,
                    "iou": round(inter / union, 4) if union else 1.0,
                    "image": str(ip), "mask": str(mp), "detail": "",
                })
            if clean_id is not None:
                gt_dirty = (gt != 0) & (gt != 255)
                pr_dirty = (pred != 0) & (pred != 255)
                if not gt_dirty.any() and pr_dirty.any():
                    fp = int(pr_dirty.sum())
                    detail = " ".join(
                        f"{name}:{int((pred == c).sum())}"
                        for c, name in sorted(classes.items(), key=lambda kv: -int((pred == kv[0]).sum()))
                        if int((pred == c).sum()))
                    records.append({
                        "stem": ip.stem, "cls": clean_id, "name": "clean",
                        "gt_px": 0, "pred_px": fp, "inter": 0,
                        "missed": 0, "false": fp, "score": fp, "iou": 0.0,
                        "image": str(ip), "mask": str(mp), "detail": detail,
                    })
        done = min(start + args.batch, len(items))
        print(f"\r预测 {done}/{len(items)}", end="", flush=True)
    print(f"\n完成预测，跳过 {skipped} 张")

    cols = ["name", "stem", "gt_px", "pred_px", "inter", "missed", "false",
            "score", "iou", "image", "detail"]
    with (out / "all_records.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r["cls"], -r["score"])))

    print("阈值分布（每类超过阈值的帧数）:")
    levels = [500, 1000, 2000, 5000, 10000]
    print("  " + "class".ljust(14) + "".join(f"{lv:>8d}" for lv in levels))
    for c, name in stat_classes.items():
        recs = [r for r in records if r["cls"] == c]
        print("  " + name.ljust(14) + "".join(
            f"{sum(1 for r in recs if r['score'] >= lv):>8d}" for lv in levels))

    selected = []
    for c, name in stat_classes.items():
        recs = [r for r in records if r["cls"] == c and r["score"] >= args.min_px]
        recs.sort(key=lambda r: r["score"], reverse=True)
        if args.max_per_class:
            recs = recs[:args.max_per_class]
        selected.extend(recs)
        print(f"{name:14s} 超过 {args.min_px} px: {len(recs)} 张")

    if args.dry_run:
        for p in preds_dir.glob("*.png"):
            p.unlink()
        preds_dir.rmdir()
        print("dry-run：只统计，未写对比图")
        return

    for name in stat_classes.values():  # 清掉旧的图，避免阈值调整后残留
        for p in (out / name).glob("*.png"):
            p.unlink()

    for rec in selected:
        row = render(rec, Path(rec["image"]), Path(rec["mask"]),
                     preds_dir / f"{rec['stem']}.png", colors)
        fname = (f"{rec['stem']}_iou{rec['iou'] * 100:.0f}"
                 f"_m{rec['missed']}_f{rec['false']}.png")
        cv2.imwrite(str(out / rec["name"] / fname), row)

    with (out / "selected.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for rec in selected:
            writer.writerow({k: rec[k] for k in cols})

    for p in preds_dir.glob("*.png"):
        p.unlink()
    preds_dir.rmdir()
    print(f"对比图 -> {out}（阈值 {args.min_px} px，共 {len(selected)} 张）")


if __name__ == "__main__":
    main()
