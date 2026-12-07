# 割草机镜头脏污检测 — 六类语义分割

基于 Ultralytics **YOLO26n-sem** 的单帧语义分割，输入为居中裁切的 **384×640** 图像。

## 1. 任务与标签

| 索引 | 类别 | 含义 | 预览色 |
|---|---|---|---|
| 0 | `clean` | 干净镜面（背景） | 不叠加 |
| 1 | `dirt_dot` | 点状泥污 / 脏点 / 虫尸 | `#a52a2a` |
| 2 | `glare` | 强光 / 眩光（阳光直射） | `#ffff00` |
| 3 | `water` | 水渍 / 水滴 / 水膜 | `#0000ff` |
| 4 | `grass_residue` | 草屑残留 | `#00c800` |
| 5 | `glare_dot` | 圆形光斑（点状眩光） | `#ff00ff` |

标注规则：较透明的雨滴不标；整帧无水留空作 `clean` 负样本。验收上允许高召回时
亮水滴与光斑混淆，但**干净区域不能被判成脏污**。

## 2. 仓库内容

```text
.
├── configs/
│   ├── data_dataset4.yaml        # 数据路径、crop_hw、6 类类别名
│   └── train_dataset4_y26n.yaml  # 模型、优化器、增强、早停、输出
├── tools/
│   ├── train.py                  # 训练入口（--check / --smoke / --resume）
│   ├── val.py                    # 逐类 IoU 验证
│   ├── prelabel.py               # 模型生成 labelme JSON / mask / 预览
│   ├── annotation_2_mask.py      # labelme JSON → 多类别 mask
│   ├── mask_2_annotation.py      # 多类别 mask → labelme JSON（反向）
│   ├── classify_by_dominant_class.py  # 按 mask 主导类别拆分数据集，逐类复核
│   ├── crop.py / crop_dataset.py # 按部署口径裁切
│   ├── find_worst.py             # 导出 val 上误差最大的帧（含 clean 误报）
│   ├── export_onnx.py            # 导出 ONNX
│   └── make_calib.py             # 生成 RDK 量化校准集（NCHW float32 .raw）
├── runs0/
│   ├── 1203_y26n_epv3/           # 首次完整训练（38 epoch）
│   └── 1203_y26n_v5/             # 从 epv3 best 热启动（35 epoch，早停）
├── data/                         # 校准集与逐类复核目录（不进库）
├── data.zip                      # 完整数据集归档（不进库）
└── environment.yml
```

`runs0/<run>/weights/` 只提交 `best.pt`、`last.pt`、`best.onnx`；`epoch*.pt`
由 `.gitignore` 排除，避免每轮训练让仓库膨胀约 1 GB。

## 3. 数据

 `data.zip` 百度网盘链接: https://pan.baidu.com/s/1RlTGFGZJTjgSPgx7h9ZEuw?pwd=a1b2 提取码: a1b2

```text
data/
├── cal_img               # 校准数据集png文件
├── cal_raw               # 校准数据集二进制文件
├── class_data            # 按照脏污类别整理的数据
└──dataset4/
  ├── labels.txt                    # clean / dirt_dot / glare / water / grass_residue / glare_dot
  ├── images/{train,val}/           # 2837 / 637 张，PNG 或 JPG
  ├── masks/{train,val}/            # 与图片同名的单通道 PNG，像素值 = 类别 ID，255 = ignore
  └── annotations/{train,val}/      # labelme JSON（imagePath 指向 images/）
```

## 4. 环境

已导出 `environment.yml`（conda 环境名 `yolo`，Python 3.12.15、torch 2.6.0+cu124、
ultralytics 8.4.183、numpy 2.5.4、opencv-python 4.11.0、Pillow 12.3.0、PyYAML 6.0.3）：

```bat
conda env create -f environment.yml
conda activate yolo
```

## 5. 训练

在仓库根目录执行（`train.py` 的默认 config 不存在，必须显式传 `--config`）：

```powershell
# 只校验数据、mask 对齐和裁切
python tools\train.py --config configs\train_dataset4_y26n.yaml --check

# 真构造一个 batch，确认入网形状是 384×640
python tools\train.py --config configs\train_dataset4_y26n.yaml --check --smoke

# 正式训练，输出 runs0\1203_y26n_v5
python tools\train.py --config configs\train_dataset4_y26n.yaml

# 从 checkpoint 续训（可用 --patience 放宽早停）
python tools\train.py --config configs\train_dataset4_y26n.yaml --resume runs0\1203_y26n_v5\weights\last.pt
```

当前配置要点：warm start 自 `runs0/1203_y26n_epv3/weights/best.pt`，AdamW，
`lr0=3e-5`、`lrf=0.01`、cosine，batch 32，`rect: true`，`cls_pw: 0.3`，
`patience: 15`。数据增强只保留平移 0.15 / 缩放 0.2 / 水平翻转 0.3 / HSV(S 0.2, V 0.3)；
`mosaic/mixup/copy_paste/erasing` 在 `rect: true` 的 PNG-mask 数据集上本就不生效，保持 0。

## 6. 训练结果

val 637 帧，mIoU 为 GT 中出现过的类别的平均（后六列取最后一轮的逐类 IoU）：

| run | 初始化 | epoch | best mIoU | clean | dirt_dot | glare | water | grass | glare_dot |
|---|---|---|---|---|---|---|---|---|---|
| `1203_y26n_epv3` | epv2 热启动 | 38 | **0.7630**（ep22） | 0.973 | 0.704 | 0.613 | 0.828 | 0.795 | 0.665 |
| `1203_y26n_v5` | epv3 best 热启动 | 35（早停） | 0.7629（ep19） | 0.973 | 0.705 | 0.619 | 0.830 | 0.782 | 0.667 |

两类难点：`glare_dot` 极小且语义头输出 stride 为 8；`glare` 与 `water` 在强光下特征相近。
每轮的逐类 IoU 记录在 `runs0/<run>/per_class_iou.csv`。

## 7. 验证、预处理与导出

```powershell
# 逐类 IoU（按 384×640 裁切，和训练口径一致）
python tools\val.py --config configs\train_dataset4_y26n.yaml `
  --weights runs0\1203_y26n_epv3\weights\best.pt --plots

# 推理并生成预览 / labelme JSON / 预测 mask
python tools\prelabel.py -i "D:\some\images" -p runs\preview `
  -w runs0\1203_y26n_epv3\weights\best.pt --labels dataset4\labels.txt

# labelme JSON → mask（像素值 = 类别 ID）
python tools\annotation_2_mask.py -i dataset4\images\train -o dataset4\annotations\train `
  -m dataset4\masks\train --labels dataset4\labels.txt

# 按主导类别拆出 data\class_data，逐类用 labelme 复核
python tools\classify_by_dominant_class.py --dry-run
python tools\classify_by_dominant_class.py --priority glare_dot --clean-out

# 导出误差最大的 val 帧（含 clean 误报）
python tools\find_worst.py --weights runs0\1203_y26n_v5\weights\best.pt

# 导出 ONNX（默认 1×3×384×640、opset 11、CPU）
python tools\export_onnx.py --weights runs0\1203_y26n_v5\weights\best.pt `
  --output runs0\1203_y26n_v5\weights\best.onnx

# 生成 RDK（hb_mapper）量化校准集
python tools\make_calib.py --source dataset4\images\train --ratio 0.1 `
  --images-out data\cal_img --out data\cal_raw --force
```
