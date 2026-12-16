# Mitigating Saliency Collapse: Robust Saliency-Aware Long-Text Image-Text Alignment

<p align="center">
  <img src="assets/framework.png" width="860" alt="RoSA overview">
</p>

<p align="center">
  <b>NeurIPS 2026</b> &nbsp;·&nbsp;
  <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.31005"><img src="https://img.shields.io/badge/arXiv-2610.31005-b31b1b.svg"></a>
  <a href="https://huggingface.co/qiuyuii/RoSA/tree/main"><img src="https://img.shields.io/badge/🤗_Weights-qiuyuii%2FRoSA-f5a623.svg"></a>
  <a href="https://huggingface.co/datasets/qiuyuii/RoSA"><img src="https://img.shields.io/badge/🤗_Dataset-qiuyuii%2FRoSA-e07b00.svg"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-3776ab.svg"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg"></a>
</p>

---

RoSA fine-tunes CLIP for long-text image–text retrieval.

- **Stage 1: Saliency-guided view decomposition.** Each image $I$ is split into a salient view $I^s$ and a contextual view $I^c$. Each caption $T$ is split into salient text $T^s$ and contextual text $T^c$.
- **Stage 2: Saliency-aware alignment.** CLIP is fine-tuned with $L = L_{ori} + \lambda_{sal} L_{sal} + \lambda_{ctx} L_{ctx} + \lambda_{anc} L_{anc}$.

| Loss | Code argument |
|---|---|
| $L_{sal}$ ($I^s$ ↔ $T^s$) | `--lambda_foreground` |
| $L_{ctx}$ ($I^c$ ↔ $T^c$) | `--lambda_background` |
| $L_{anc}$ ($v$ ↔ $v^s$) | `--lambda_consistency` |

---

## 🗂️ Repository Structure

```
.
├── train.py                  # fine-tuning
├── eval_retrieval.py         # image <-> text retrieval, R@1/5/10/25/50
├── utils/                    # Long-CLIP positional-embedding stretch, helpers
├── scripts/main.sh           # train + evaluate one dataset
├── data/
│   ├── train/<DATASET>_train.json
│   └── test/<DATASET>_test.json
├── ckpt/                     # checkpoints (downloaded in Step 2)
├── datasets/                 # images (downloaded in Step 2)
└── requirements.txt
```

Run all commands from the repository root. The paths in `data/*.json` are relative to it.

---

## Quick Start: Retrieval Evaluation

**Step 1.** Install

```bash
conda create -n rosa python=3.10 -y
conda activate rosa
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

**Step 2.** Download the checkpoint and test images

```bash
hf download qiuyuii/RoSA DOCCI.pth --local-dir ckpt
hf download qiuyuii/RoSA DOCCI_test.zip --repo-type dataset --local-dir datasets
unzip -qo datasets/DOCCI_test.zip -d datasets
```

**Step 3.** Evaluate

```bash
python eval_retrieval.py --dataset data/test/DOCCI_test.json --ckpt ckpt/DOCCI.pth
```

---

## Training

**Step 1.** Download training images, salient views and masks

```bash
hf download qiuyuii/RoSA DOCCI_train.zip --repo-type dataset --local-dir datasets
unzip -qo datasets/DOCCI_train.zip -d datasets
```

**Step 2.** Train and evaluate

```bash
WANDB_MODE=disabled bash scripts/main.sh DOCCI
```

The checkpoint and `eval.txt` are written to `output/DOCCI/`. Set `WANDB_MODE=online` to log to Weights & Biases.

<details>
<summary><b>Training JSON format</b></summary>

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

## Release Status

**Code**
- [x] Training (`train.py`)
- [x] Retrieval evaluation (`eval_retrieval.py`)

**Checkpoints**
- [x] DOCCI / DCI
- [ ] Sketchy / INSECT

**Data**
- [x] Train / test JSON lists
- [x] DOCCI images, salient views and masks (`DOCCI_test.zip`, `DOCCI_train.zip`)
- [ ] DCI / Sketchy / INSECT images, salient views and masks

---

## 🎉 Acknowledgements

We thank the authors of [CLIP](https://github.com/openai/CLIP), [Long-CLIP](https://github.com/beichenzbc/Long-CLIP) and [StructXLIP](https://github.com/intelligolabs/StructXLIP) for their open-source work, which this project builds upon.

---

## Citation

```bibtex
@inproceedings{rosa2026,
  title     = {Mitigating Saliency Collapse: Robust Saliency-Aware
               Long-Text Image-Text Alignment},
  author    = {Kong, Qiuyu and Ruan, Zanxi and Cristani, Marco and Wang, Yiming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
