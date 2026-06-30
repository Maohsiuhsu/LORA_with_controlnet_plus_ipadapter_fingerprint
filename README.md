# Fingerprint Style Transfer

Research code for device-aware fingerprint style transfer using Stable Diffusion, LoRA, prompt learning, structural control, and style references.

This public package contains source code only. It intentionally excludes datasets, model weights, generated outputs, experiment reports, quality-assessment pipelines, and machine-specific run artifacts.

## Repository layout

```text
preprocessing/
  extract_minutiae_anchors.py  # classical minutiae-anchor extraction
  build_patch_dataset.py       # patch extraction, balancing, and subject split
lora/
  train_lora.py                # device-style LoRA training
promptlearner/
  prepare_splits.py            # build prompt-learning train/validation folders
  prompt_learner.py            # learnable prompt module
  train.py                     # prompt learner training
inference/
  style_transfer.py            # end-to-end style-transfer inference
```

The internal sample filtering used while constructing a training set remains part of preprocessing. Standalone quality evaluation, classifier, matcher, and reporting code is not included.

## Installation

Python 3.10 or newer is recommended. Create an isolated environment, install a PyTorch build suitable for your platform, and then install the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The base diffusion model, ControlNet, IP-Adapter assets, trained LoRA, and Prompt Learner checkpoint must be supplied separately and used under their respective licenses.

## Data convention

The code does not redistribute biometric data. Use only data for which you have appropriate consent and permission. A typical workflow expects:

1. Full fingerprint images as preprocessing input.
2. Extracted patch images with sidecar captions/metadata.
3. Subject-disjoint train and validation folders.
4. Local or Hugging Face model identifiers passed explicitly on the command line.

Run any entry point with `--help` for its complete schema. Paths below are examples and are deliberately relative.

## 1. Extract minutiae anchors

```bash
python preprocessing/extract_minutiae_anchors.py \
  --input data/raw \
  --output_root outputs/minutiae
```

## 2. Build the patch dataset

`build_patch_dataset.py` provides `extract` and `balance` subcommands.

```bash
python preprocessing/build_patch_dataset.py extract \
  --input data/raw \
  --output_dir outputs/patches \
  --minutiae_root outputs/minutiae \
  --scan_mode hybrid

python preprocessing/build_patch_dataset.py balance \
  --input_root outputs/patches \
  --output_root outputs/balanced \
  --make_lora_split
```

## 3. Train LoRA

```bash
accelerate launch lora/train_lora.py \
  --pretrained_model_name_or_path path/to/base-model \
  --train_data_dir data/train \
  --val_data_dir data/val \
  --output_dir outputs/lora \
  --resolution 224 \
  --mixed_precision bf16
```

## 4. Train the Prompt Learner

Prepare subject-disjoint folders from the same split used for LoRA, then train:

```bash
python promptlearner/prepare_splits.py \
  --input_root outputs/patches \
  --lora_split_root outputs/balanced/lora_dataset_subject_split \
  --output_root outputs/promptlearner_data

accelerate launch promptlearner/train.py \
  --pretrained_model_name_or_path path/to/base-model \
  --train_data_dir outputs/promptlearner_data/train \
  --val_data_dir outputs/promptlearner_data/val \
  --lora_path path/to/lora \
  --output_dir outputs/promptlearner
```

## 5. Run style transfer

The inference entry point is modular. Enable only the components for which you provide assets.

```bash
python inference/style_transfer.py \
  --pretrained_model_name_or_path path/to/base-model \
  --control_image data/example/control.png \
  --style_image data/example/style.png \
  --output_dir outputs/inference \
  --finger_type roll \
  --device_code A \
  --lora_path path/to/lora \
  --enable_lora \
  --enable_controlnet \
  --enable_ip_adapter \
  --enable_mask
```

Use `python inference/style_transfer.py --help` to review ControlNet/IP-Adapter model arguments and optional ridge-alignment settings before running.

## Reproducibility notes

- Keep train/validation splits subject-disjoint to avoid identity leakage.
- Record the base-model revision, dependency versions, random seed, and command line for each run.
- Do not commit datasets, biometric samples, weights, generated images, logs, or reports; the supplied `.gitignore` blocks common forms of these files.
- The source was extracted from an experiment workspace and syntax-checked, but full execution requires the external models and data described above.

## License

No open-source license is assigned in this package yet. Add the license you intend to grant before publishing; without one, reuse rights are not granted by default.
