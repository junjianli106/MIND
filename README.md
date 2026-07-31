# MIND: Emulating Diagnostic Reasoning with Nested Descriptions for Few-Shot Whole Slide Image Classification

Official implementation of **MIND (Multi-scale Integration with Nested Descriptions)**, accepted at ACM Multimedia 2026.

MIND is a few-shot whole slide image (WSI) classification framework that organizes pathology knowledge into slide-, entity-, and cell-level nested descriptions. It progressively aligns these semantic anchors with low- and high-magnification WSI features to emulate the coarse-to-fine diagnostic reasoning of pathologists.

<p align="center">
  <img src="./Figs/SFig_MIND.png" alt="Overview of MIND" width="100%">
</p>

## Highlights

- Hierarchical nested descriptions at slide, entity, and cell levels.
- Joint modeling of low- and high-magnification WSI feature bags.
- Slide-specific entity selection and visual grounding.
- Entity-guided aggregation of fine-grained high-magnification evidence.
- Few-shot evaluation on CAMELYON16 and TCGA-NSCLC.

## Repository Scope

This repository contains the MIND model, training and evaluation code, nested-description files, and fold splits for:

- CAMELYON16: normal versus metastatic lymph node classification.
- TCGA-NSCLC: lung adenocarcinoma (LUAD) versus lung squamous cell carcinoma (LUSC) classification.

Raw WSIs, patch extraction code, and pretrained foundation-model checkpoints are not distributed in this repository.

```text
Code-MIND/
├── Cls/                    # Dataset-specific MIND configurations
├── datasets/               # Two-magnification WSI dataset loader
├── models/                 # MIND and training interfaces
├── prompt/                 # Nested descriptions in JSON format
├── scripts/Cls/            # Reproduction scripts
├── splits/4foldcls/        # Included fold-0 splits and few-shot samples
├── Figs/                   # Method overview
├── train.py                # Training and evaluation entry point
└── requirements_few_shot.txt
```

## Installation

The current codebase is intended for Linux, NVIDIA GPUs, and Python 3.9.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_few_shot.txt
```

The provided environment uses PyTorch 2.1.2.


The default configuration uses the TITAN text encoder:

```yaml
Model:
  encoder_model: TITAN
  input_size: 768
```

TITAN is loaded through Hugging Face on first use. Ensure that the execution environment can access the model repository and has accepted any applicable model terms.

The code also supports CONCH. To use it, set `encoder_model: CONCH` and provide the checkpoint path:

```bash
export CONCH_CKPT_PATH=/path/to/conch/pytorch_model.bin
```

The visual feature extractor and text encoder should use compatible embedding spaces.

## Data Preparation

### 1. WSI patching and feature extraction

Following the paper, tessellate each WSI into non-overlapping `448 × 448` patches at two magnifications:

- Low magnification: 10×
- High magnification: 20×

Extract patch embeddings offline and save one PyTorch tensor per slide:

```text
/path/to/features-low/
├── slide_001.pt
├── slide_002.pt
└── ...

/path/to/features-high/
├── slide_001.pt
├── slide_002.pt
└── ...
```

Each file is expected to contain a tensor with shape `[N, D]`, where `N` is the number of patches and `D` matches `Model.input_size` (768 in the provided configurations).

Set the feature directories in the dataset configuration:

```yaml
Data:
  data_low_dir: /path/to/features-low/
  data_high_dir: /path/to/features-high/
```

For TCGA-NSCLC, the loader maps label `0` to `LUAD` and label `1` to `LUSC`. When the configured path contains `NSCLC`, it is replaced with the corresponding cohort name when loading a slide.

### 2. Dataset splits

Each split CSV must contain the following columns:

```text
train_slide_id,train_label,val_slide_id,val_label,test_slide_id,test_label
```

The current repository fold splits as follows:

```text
splits/4foldcls/camelyon16/fold0.csv
splits/4foldcls/tcga_nsclc/fold0.csv
```

Prepared 4-, 8-, and 16-shot training subsets are stored in each dataset's `shot_samples/` directory. CAMELYON16 uses seed 1024 and TCGA-NSCLC uses seed 2025 in the included files.

If a requested few-shot CSV is absent, the dataset loader samples `n_shot` slides per class from the training split using the supplied seed and saves the new subset under `shot_samples/`.

### 3. Nested descriptions

The provided nested descriptions are:

```text
prompt/camelyon16/camelyon16.json
prompt/nsclc/nsclc.json
```

Each JSON file contains:

- `slide_level`: class-level diagnostic patterns.
- `entity_level`: tissue structures and their descriptions.
- `cell_level`: fine-grained morphological descriptions grouped by class.

Configure the file through:

```yaml
Model:
  nested_description_path: prompt/camelyon16/camelyon16.json
```

The order of slide-level classes must match the integer label convention in the corresponding split CSV.

## Training

Run training from the repository root:

```bash
python train.py \
  --stage=train \
  --config=Cls/CAMELYON16/MIND/MIND.yaml \
  --task=cls \
  --gpus=0 \
  --fold=0 \
  --seed=1024 \
  --n_shot=16
```

TCGA-NSCLC example:

```bash
python train.py \
  --stage=train \
  --config=Cls/NSCLC/MIND/MIND.yaml \
  --task=cls \
  --gpus=0 \
  --fold=0 \
  --seed=2025 \
  --n_shot=16
```

Useful command-line options include:

```text
--epochs       maximum number of training epochs
--patience     early-stopping patience
--grad_acc     gradient accumulation steps
--log_path     root directory for checkpoints and results
```

## Evaluation

Use the same dataset, fold, seed, and shot setting used for training:

```bash
python train.py \
  --stage=test \
  --config=Cls/CAMELYON16/MIND/MIND.yaml \
  --task=cls \
  --gpus=0 \
  --fold=0 \
  --seed=1024 \
  --n_shot=16
```

The evaluation stage loads the best epoch checkpoint from the corresponding log directory.

## Reproduce All Fold-0 Few-Shot Settings

The provided script runs CAMELYON16 and TCGA-NSCLC at 4-, 8-, and 16-shot:

```bash
bash scripts/Cls/run_fold0.sh
```

Select another GPU or Python executable when needed:

```bash
GPU_ID=1 PYTHON_BIN=python3 bash scripts/Cls/run_fold0.sh
```

## Outputs

The default output root is `./Reproduce_logs/`. For example:

```text
Reproduce_logs/
└── Cls/
    └── CAMELYON16/
        └── MIND/
            └── MIND/
                └── Shot16/
                    └── fold0/
```

Testing produces:

- `test_metrics.csv`: accuracy, balanced accuracy, macro F1, precision, recall, AUC, and per-class accuracy.
- `all_probs.csv` and `all_probs.npz`: predicted class probabilities.
- `all_labels.csv` and `all_labels.npz`: ground-truth labels.
- `all_logits.csv` and `all_logits.npz`: model logits.

If `test_metrics.csv` already exists for a setting, the current entry point skips that completed run. Use a different `--log_path` or remove the previous run directory before rerunning the experiment.

## Citation

If this work is useful in your research, please cite:

```bibtex
@inproceedings{li2026mind,
  title     = {MIND: Emulating Diagnostic Reasoning with Nested Descriptions
               for Few-Shot Whole Slide Image Classification},
  author    = {Li, Junjian and Kong, Weiyao and Kuang, Hulin and
               Liu, Jin and Wang, Jianxin},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835465}
}
```

## Acknowledgements

This repository builds on open-source components and pretrained models from the computational pathology and vision-language communities, including TITAN, CONCH, and CLIP. Please follow the licenses and terms of the corresponding projects, datasets, and pretrained checkpoints.
