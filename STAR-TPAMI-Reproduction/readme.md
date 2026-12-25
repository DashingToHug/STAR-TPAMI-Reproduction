# STAR (IEEE TPAMI 2025) Reproduction — Pascal VOC 2012 (Overlapped 15-5)

本仓库记录了 IEEE TPAMI 2025 论文 ***Replay Without Saving: Prototype Derivation and Distribution Rebalance for Class-Incremental Semantic Segmentation (STAR)*** 在 **Pascal VOC 2012 (`overlapped 15-5`)** 协议下的完整复现过程，包含 **STAR-Basic** 与免存储版 **STAR-Lite** 双版本实验对比、现代 Python/PyTorch 环境一键兼容补丁及可视化结果。

- **原论文**：[IEEE TPAMI 2025 (DOI: 10.1109/TPAMI.2025.3545966)](https://ieeexplore.ieee.org/document/10904177)
- **官方代码**：[jinpeng0528/STAR-TPAMI](https://github.com/jinpeng0528/STAR-TPAMI)

---

## 1. 实验环境与工程适配

官方仓库基于较早的 `Python 3.8 + PyTorch 1.12` 开发。本次复现在 **Google Colab (NVIDIA L4 24GB)**、**Python 3.13 + PyTorch 2.x + NumPy 2.x + Pandas 2.2.3** 环境下完成，并通过 `patches/patch_star.py` 解决了以下工程问题：

1. **新版依赖兼容**：修复 `torch.load(..., weights_only=False)`、`torch.amp` 新接口、`np.isin`、`collections.abc.Iterable` 以及 Pandas 2.2.3 下 `MetricTracker` 的链式赋值报错。
2. **数据加载加速 (LUT)**：将 `data_loader/dataset.py` 中逐像素执行的 `apply_` 替换为 256 格查表法（Lookup Table），消除 CPU 读图瓶颈。
3. **断点续训与分段运行**：在 `BaseTrainer` 中加入每轮原子保存 `checkpoint-latest.pth` 与 `STOP_AFTER_EPOCH` / `SKIP_TEST` 开关，并修复 `Trainer_incremental` 中途断网续训时的属性初始化问题。

---

## 2. 复现成绩对比（Pascal VOC 2012, Overlapped 15-5）

- **基础配置**：DeepLabV3 (ResNet-101, `output_stride=16`), `batch_size=24`, `epochs=60` (Step 0 `lr=0.001`, Step 1 `lr=0.0001`), `pos_weight=4`, `L_total = 1 * L_mbce + 5 * L_pkd + 0.05 * L_cont`。
- **测试集**：全量 1,449 张验证集图像（21 类：背景 + 15 旧类 + 5 新类）。

| 模型阶段 | 旧类 `0-15` mIoU | 新类 `16-20` mIoU | 调和平均 (`Harmonic`) | 总平均 `All` (0-20) | 原型/方差存储开销 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Step 0**（基础 15 类） | `80.56%` | — | — | — | — |
| **Step 1 — STAR-Basic** | `79.54%` (-1.02) | **`59.12%`** | `67.82%` | **`74.68%`** | `257` float32 / 类 (~20 KB) |
| **Step 1 — STAR-Lite**（免存储） | **`79.58%`** (-0.98) | `58.97%` | `67.74%` | **`74.67%`** | **`0`**（完全免存储） |

### STAR-Lite 原型推导质量分析
在不保存任何历史原型与方差的前提下，`compute_prototype.py` 通过旧分类器反演 ($R$) 与当前图背景提取 ($E$) 融合推导出的 15 个旧类原型：
- 与 STAR-Basic 真实原型的**平均余弦相似度高达 `0.9783`**（最低 `horse: 0.9516`，最高 `chair: 0.9915`）；
- 平均噪声尺度 `dist_noise`：`STAR-Basic = 0.4273` vs `STAR-Lite = 1.0491`；
- 最终 `STAR-Lite` 总 mIoU 与 `STAR-Basic` 仅相差 **`0.01%`**，验证了“Replay Without Saving”的有效性。

---

## 3. 彩色分割可视化对比

下图展示了代表性测试样本在 **原图 / 真值 / Step 0 / STAR-Basic / STAR-Lite** 下的分割结果对比（旧类稳定保留，新类 `pottedplant / sheep / sofa / train / tvmonitor` 准确分割）：

![STAR-Basic vs STAR-Lite 可视化对比](assets/voc_15-5_basic_vs_lite.png)

---

## 4. 仓库结构

```text
├── README.md                              # 项目说明与复现报告
├── .gitignore                             # 忽略权重与数据集大文件
├── patches/
│   └── patch_star.py                      # 新版环境兼容 + LUT 加速 + 断点续训补丁
├── notebooks/
│   └── star_voc_15_5_colab.ipynb          # Colab 完整运行笔记本
└── assets/
    ├── voc_15-5_step0_vs_step1_basic.png  # Step 0 vs STAR-Basic 对比图
    └── voc_15-5_basic_vs_lite.png         # 五列终极对比图
```