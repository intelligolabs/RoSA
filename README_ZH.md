# Mitigating Saliency Collapse: Robust Saliency-Aware Long-Text Image-Text Alignment

<p align="center">
  <img src="assets/framework.png" width="860" alt="RoSA 方法概览">
</p>

<p align="center">
  <b>NeurIPS 2026</b> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.31005"><img src="https://img.shields.io/badge/arXiv-2610.31005-b31b1b.svg"></a>
  <a href="https://huggingface.co/qiuyuii/RoSA/tree/main"><img src="https://img.shields.io/badge/🤗_Weights-qiuyuii%2FRoSA-f5a623.svg"></a>
  <a href="https://huggingface.co/datasets/qiuyuii/RoSA"><img src="https://img.shields.io/badge/🤗_Dataset-qiuyuii%2FRoSA-e07b00.svg"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-3776ab.svg"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg"></a>
</p>

---

RoSA 对 CLIP 进行微调，用于长文本图文检索。

- **阶段 1：显著性引导的视图分解。** 将每张图像 $I$ 分解为显著视图 $I^s$ 和上下文视图 $I^c$，将每条描述 $T$ 分解为显著文本 $T^s$ 和上下文文本 $T^c$。
- **阶段 2：显著性感知对齐。** 使用 $L = L_{ori} + \lambda_{sal} L_{sal} + \lambda_{ctx} L_{ctx} + \lambda_{anc} L_{anc}$ 微调 CLIP。

| 损失 | 代码参数 |
|---|---|
| $L_{sal}$（$I^s$ ↔ $T^s$） | `--lambda_foreground` |
| $L_{ctx}$（$I^c$ ↔ $T^c$） | `--lambda_background` |
| $L_{anc}$（$v$ ↔ $v^s$） | `--lambda_consistency` |

---

## 🗂️ 目录结构

```
.
├── train.py                  # 微调
├── eval_retrieval.py         # 图文检索评估，R@1/5/10/25/50
├── utils/                    # Long-CLIP 位置编码扩展等工具
├── scripts/main.sh           # 训练并评估单个数据集
├── data/
│   ├── train/<DATASET>_train.json
│   └── test/<DATASET>_test.json
├── ckpt/                     # 模型权重（第 2 步下载）
├── datasets/                 # 图像（第 2 步下载）
└── requirements.txt
```

所有命令都在仓库根目录下运行，`data/*.json` 中的路径都是相对于根目录的。

---

## 快速开始：检索评估

**第 1 步.** 安装

```bash
conda create -n rosa python=3.10 -y
conda activate rosa
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

**第 2 步.** 下载权重和测试图像

```bash
hf download qiuyuii/RoSA DOCCI.pth DCI.pth Sketchy.pth INSECT.pth --local-dir ckpt

for DS in DOCCI DCI Sketchy INSECT; do
  hf download qiuyuii/RoSA ${DS}_test.zip --repo-type dataset --local-dir datasets
  unzip -qo datasets/${DS}_test.zip -d datasets
done
```

**第 3 步.** 评估

```bash
for DS in DOCCI DCI Sketchy INSECT; do
  python eval_retrieval.py --dataset data/test/${DS}_test.json --ckpt ckpt/${DS}.pth
done
```

---

## 训练

**第 1 步.** 下载训练图像、显著视图和 mask

```bash
for DS in DOCCI DCI Sketchy INSECT; do
  hf download qiuyuii/RoSA ${DS}_train.zip --repo-type dataset --local-dir datasets
  unzip -qo datasets/${DS}_train.zip -d datasets
done
```

**第 2 步.** 训练并评估

```bash
WANDB_MODE=disabled bash scripts/main.sh DOCCI   # DOCCI | DCI | Sketchy | INSECT
```

权重和 `eval.txt` 保存在 `output/<DATASET>/` 下。如需记录到 Weights & Biases，设置 `WANDB_MODE=online`。

<details>
<summary><b>训练 JSON 格式</b></summary>

```json
[
  {
    "original_filename": "datasets/DOCCI/images/train_09398.jpg",
    "original_caption":  "full caption",
    "hard_white_bg":     "datasets/DOCCI/fasa/train_09398/hard_white_bg.png",
    "mask":              "datasets/DOCCI/fasa/train_09398/mask.png",
    "T_salient":         ["salient phrase", "..."],
    "T_non_salient":     ["contextual phrase", "..."]
  }
]
```

</details>

---

## 发布进度

**代码**
- [x] 训练（`train.py`）
- [x] 检索评估（`eval_retrieval.py`）

**权重**
- [x] DOCCI / DCI
- [ ] Sketchy / INSECT

**数据**
- [x] 训练 / 测试 JSON 列表
- [ ] 测试图像（`<DATASET>_test.zip`）
- [ ] 训练图像、显著视图和 mask（`<DATASET>_train.zip`）

---

## 🎉 致谢

感谢 [CLIP](https://github.com/openai/CLIP)、[Long-CLIP](https://github.com/beichenzbc/Long-CLIP) 和 [StructXLIP](https://github.com/intelligolabs/StructXLIP) 的作者开源他们的工作，本项目在此基础上构建。

---

## 引用

```bibtex
@inproceedings{rosa2026,
  title     = {Mitigating Saliency Collapse: Robust Saliency-Aware
               Long-Text Image-Text Alignment},
  author    = {Kong, Qiuyu and Ruan, Zanxi and Cristani, Marco and Wang, Yiming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
