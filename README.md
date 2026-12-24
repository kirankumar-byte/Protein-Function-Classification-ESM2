# Protein Function Classification with ESM-2

A one-day, beginner-friendly bioinformatics + applied ML project.

## What it does
1. Reads protein sequences and class labels from a CSV.
2. Uses the pretrained ESM-2 protein language model to generate sequence embeddings.
3. Trains a Logistic Regression classifier on the embeddings.
4. Reports accuracy, precision, recall, F1 and a confusion matrix.
5. Uses a GPU automatically when PyTorch detects one; otherwise it runs on CPU.

**Important:** `data/demo_sequences.csv` is a tiny teaching/demo dataset with illustrative labels. It is only for checking that the pipeline runs. Do not report its scores as biological evidence. For a meaningful study, replace it with a curated, experimentally labelled dataset and use a leakage-aware train/test split (for example, split by sequence similarity or protein family).

## Setup

Recommended: Python 3.10 or 3.11 in a clean conda environment.

```bash
conda create -n esm_project python=3.11 -y
conda activate esm_project
pip install -r requirements.txt
```

## Run

```bash
python src/train_classifier.py --data data/demo_sequences.csv
```

The first run downloads the small ESM-2 checkpoint from Hugging Face and therefore needs internet access. Model weights are cached after download.

Outputs are saved in `outputs/`:
- `metrics.txt`
- `classification_report.txt`
- `confusion_matrix.png`
- `embeddings.npy`

## CSV format

The input CSV must contain:
- `sequence`: amino-acid sequence (one-letter codes)
- `label`: class label

Example:

```csv
sequence,label
MKK...AA,enzyme
MNN...VV,non_enzyme
```



## Limitations

- The demo dataset is intentionally tiny and illustrative.
- Random train/test splits can overestimate performance when related protein sequences appear in both sets.
- Use a larger, curated dataset and sequence-cluster split for a research-quality result.
