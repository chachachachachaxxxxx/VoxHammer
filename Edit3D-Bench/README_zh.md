下面是 **Edit3D-Bench Evaluation System** 的完整中文翻译（我保持了原有结构，方便你直接替换 README 或理解代码结构）。

---

# Edit3D-Bench 评测系统

一个用于 **Edit3D-Bench 数据集** 的综合评测系统，可计算多种评估指标。

---

# 功能

支持的评估指标包括：

### 1. 图像指标（Image Metrics）

* **PSNR**
* **SSIM**
* **LPIPS**
* **DINO-IF**

### 2. 分布指标（Distribution Metrics）

* **FID**

### 3. 视频指标（Video Metrics）

* **FVD**

### 4. 三维几何指标（3D Geometry Metrics）

* **Chamfer Distance**

### 5. 文本对齐指标（Text Alignment Metrics）

* **CLIP-T**

---

# 系统架构

```
evaluation/
├── eval_main.py              # 主评测程序
├── eval_modules/             # 评测模块
│   ├── __init__.py
│   ├── data_loader.py        # 数据加载模块
│   ├── image_metrics.py      # 图像质量指标
│   ├── distribution_metrics.py # 分布指标
│   ├── video_metrics.py      # 视频指标
│   ├── geometry_metrics.py   # 几何指标
│   └── text_alignment_metrics.py # 文本对齐指标
└── README.md                 # 文档说明
```

---

# 数据组织方式

## Ground Truth 数据

从 Hugging Face 下载 **Edit3D-Bench 数据集**：

[https://huggingface.co/datasets/huanngzh/Edit3D-Bench](https://huggingface.co/datasets/huanngzh/Edit3D-Bench)

```bash
# 确保已经安装 git-lfs
# https://git-lfs.com
git lfs install

# 克隆完整数据集
git clone https://huggingface.co/datasets/huanngzh/Edit3D-Bench

# 如果只克隆指针（不下载大文件）
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/huanngzh/Edit3D-Bench
```

---

## Ground Truth 数据结构

```
data/
├── metadata.json
├── GSO/
│   └── {object_name}/
│       ├── source_model/
│       │   └── model.glb
│       └── prompt_{1,2,3}/
│           ├── render/
│           │   ├── visual_*.png
│           │   ├── mask_*.png
│           │   └── visual3d.mp4
│           ├── 2d_edit.png
│           ├── 3d_edit_region.glb
│           └── prompt.txt (可选)
└── PartObjaverse-Tiny/
    └── ...
```

---

# 预测结果数据结构

你的方法生成的结果需要按如下结构组织：

```
exp_comparison/
└── {method_name}/
    ├── GSO/
    │   └── {object_name}/
    │       └── prompt_{1,2,3}/
    │           ├── images/
    │           │   └── render_*.png
    │           ├── video_rgb.mp4
    │           └── edit.glb
    └── PartObjaverse-Tiny/
        └── ...
```

---

# 重要说明

* `{method_name}` 应该是你的方法名称（唯一标识）
* 目录结构必须 **与 Ground Truth 完全一致**
* 图像命名必须为

```
render_XXXX.png
```

例如：

```
render_0000.png
render_0001.png
```

* 渲染图像数量必须 **与 GT 数据一致**

---

# 安装

```bash
pip install -r requirements.txt
```

---

# 使用方法

## 第一步：准备你的结果

组织你的预测结果如下：

```
exp_comparison/
└── {method_name}/
    ├── GSO/
    │   └── {object_name}/
    │       └── prompt_{1,2,3}/
    │           └── edit.glb
    └── PartObjaverse-Tiny/
        └── ...
```

需要确保：

* 你的编辑模型 **与原始模型在**

  * **位置（position）**
  * **方向（orientation）**
  * **尺度（scale）**

保持一致。

---

## 第二步：渲染多视图图像和视频

运行：

```bash
python render.py --base_dir /path/to/exp_comparison/your_method_name
python render.py \
  --base_dir /cache/wangxinxing/data/temp/vox_hammer_predictions \
  --num_shards 4 \
  --shard_id 0 \
  --skip_existing \
  --quiet_blender

python render.py \
  --base_dir /cache/wangxinxing/data/temp/gt_copy \
  --num_shards 4 \
  --shard_id 0 \
  --skip_existing \
  --quiet_blender
```

该步骤会生成：

* 多视角渲染图
* 渲染视频

渲染可能需要一定时间。

---

# 评测方式

## 方法 1：命令行

```bash
python eval_main.py \
    --gt_root /path/to/Edit3D-Bench/data \
    --pred_root /path/to/exp_comparison/your_method_name \
    --metrics psnr ssim lpips fid dino_if_max dino_if_mean chamfer clip_t \
    --device cuda:0 \
    --image_size 512 512 \
    --output_dir evaluation_results

python eval_main.py \
    --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
    --pred_root /cache/wangxinxing/data/temp/vox_hammer_predictions \
    --metrics psnr ssim lpips dino_if_max dino_if_mean fid chamfer clip_t \
    --device cuda:3 \
    --image_size 512 512 \
    --output_dir evaluation_results 

python eval_main.py \
    --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
    --pred_root /cache/wangxinxing/data/temp/gt_copy \
    --metrics psnr ssim lpips dino_if_max dino_if_mean fid chamfer clip_t \
    --device cuda:3 \
    --image_size 512 512 \
    --output_dir evaluation_results 

python eval_main.py \
    --gt_root /cache/wangxinxing/huggingface/hub/datasets--huanngzh--Edit3D-Bench/snapshots/7ad25a53dd19e6273e9e204862fed64cb11bba33/data \
    --pred_root /cache/wangxinxing/data/temp/vox_hammer_predictions_soft \
    --metrics psnr ssim lpips dino_if_max dino_if_mean fid chamfer clip_t \
    --device cuda:3 \
    --image_size 512 512 \
    --output_dir evaluation_results 
```

参数说明：

| 参数         | 含义                |
| ---------- | ----------------- |
| gt_root    | Ground Truth 数据路径 |
| pred_root  | 预测结果路径            |
| metrics    | 评测指标              |
| device     | 使用设备              |
| image_size | 图像分辨率             |
| output_dir | 输出结果目录            |

---

## 方法 2：Python 脚本调用

```python
from eval_main import EvaluationConfig, EvaluationManager

# 配置评测参数
config = EvaluationConfig(
    gt_root="/path/to/ground/truth",
    pred_root="/path/to/predictions",
    metrics=["psnr", "ssim", "lpips", "fid"],
    device="cuda:0",
    image_size=(512, 512),
    output_dir="evaluation_results"
)

# 运行评测
evaluator = EvaluationManager(config)
results = evaluator.run_evaluation()
```

---

# 输出结果

评测完成后，会生成：

```
evaluation_results/
├── detailed_results.json
└── summary.json
```

---

## detailed_results.json

包含：

* 每个样本的指标分数

---

## summary.json

包含：

* 指标平均值
* 标准差
* 样本数量

---

# 结果格式示例

```json
{
  "config": {
    "gt_root": "/path/to/ground/truth",
    "pred_root": "/path/to/predictions",
    "metrics": ["psnr", "ssim", "lpips", "fid"],
    "device": "cuda:0",
    "image_size": [512, 512]
  },
  "results": {
    "psnr": {
      "mean": 25.1234,
      "std": 2.3456,
      "count": 1000
    },
    "ssim": {
      "mean": 0.8765,
      "std": 0.0456,
      "count": 1000
    },
    "lpips": {
      "mean": 0.1234,
      "std": 0.0234,
      "count": 1000
    },
    "fid": 45.6789
  }
}
```

---

# 常见问题

## 1 CUDA 显存不足

解决方法：

* 减小 `batch_size`
* 或使用 CPU：

```bash
--device cpu
```

---

## 2 文件路径错误

检查：

* 路径是否存在
* 尽量使用 **绝对路径**

---

## 3 模型加载失败

检查：

* 依赖是否正确安装
* 模型文件是否存在

---

## 4 数据匹配失败

检查：

* 数据目录结构是否正确
* 预测结果与 GT 文件名是否一致

---

# 扩展开发

如果要添加新的评测指标：

### 步骤

1️⃣ 在 `eval_modules/` 目录创建新的 evaluator 类

2️⃣ 实现指标计算方法

3️⃣ 在 `eval_main.py` 注册该 evaluator

4️⃣ 更新 `__init__.py`

---

如果你做 **3D Editing 研究（你现在就在做这个）**，这个评测系统其实非常重要，因为它基本覆盖了 **Edit3D 的五类评价维度**：

| 维度    | 指标                  |
| ----- | ------------------- |
| 图像一致性 | PSNR / SSIM / LPIPS |
| 分布一致性 | FID                 |
| 视频一致性 | FVD                 |
| 几何一致性 | Chamfer             |
| 文本一致性 | CLIP-T              |

这基本就是现在 **3D editing benchmark 的标准指标组合**。

---

如果你需要，我可以再帮你讲清楚一个 **很多人第一次用 Edit3D-Bench 会踩的坑**：

**为什么很多论文的 Chamfer Distance 和 LPIPS 会算错（其实是 render pipeline 没对齐）**。

这个在 3D editing 论文里非常常见。
