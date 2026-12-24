import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"


def clean_sequence(sequence: str) -> str:
    """Keep standard amino-acid letters; map uncommon/ambiguous symbols to X."""
    sequence = str(sequence).strip().upper().replace(" ", "")
    allowed = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(ch if ch in allowed else "X" for ch in sequence)


def extract_embeddings(sequences, tokenizer, model, device, batch_size=4):
    vectors = []
    model.eval()
    for start in tqdm(range(0, len(sequences), batch_size), desc="Embedding proteins"):
        batch = sequences[start:start + batch_size]
        encoded = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True,
            max_length=1024, add_special_tokens=True
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            output = model(**encoded)
            hidden = output.last_hidden_state
            # Exclude special tokens and padding; mean-pool residue embeddings.
            attention = encoded["attention_mask"].bool()
            residue_mask = attention.clone()
            residue_mask[:, 0] = False
            lengths = attention.sum(dim=1)
            for i, length in enumerate(lengths):
                if length.item() > 1:
                    residue_mask[i, length.item() - 1] = False
            mask = residue_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(pooled.cpu().numpy())
    return np.vstack(vectors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demo_sequences.csv")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    df = pd.read_csv(data_path)
    required = {"sequence", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain columns named 'sequence' and 'label'.")
    df = df.dropna(subset=["sequence", "label"]).copy()
    df["sequence"] = df["sequence"].map(clean_sequence)
    df = df[df["sequence"].str.len() > 0].reset_index(drop=True)

    if df["label"].nunique() < 2:
        raise ValueError("At least two different labels are required.")
    if df["label"].value_counts().min() < 2:
        raise ValueError("Each class needs at least two examples for a stratified split.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("No CUDA GPU detected; embedding extraction will run on CPU.")

    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)

    embeddings = extract_embeddings(
        df["sequence"].tolist(), tokenizer, model, device, args.batch_size
    )
    np.save(out_dir / "embeddings.npy", embeddings)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"].astype(str))
    # Small demo data may not support a stable holdout. For real datasets,
    # use a sufficiently large, group/sequence-cluster-aware split.
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, y, test_size=0.30, random_state=42, stratify=y
    )

    classifier = LogisticRegression(max_iter=2000, class_weight="balanced")
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=encoder.classes_, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions)

    summary = (
        f"Model: {MODEL_NAME}\n"
        f"Device for embedding extraction: {device}\n"
        f"Number of sequences: {len(df)}\n"
        f"Embedding dimensions: {embeddings.shape[1]}\n"
        f"Labels: {', '.join(encoder.classes_)}\n"
        f"Holdout accuracy: {accuracy:.4f}\n\n"
        f"{report}\n"
    )
    (out_dir / "metrics.txt").write_text(summary)
    (out_dir / "classification_report.txt").write_text(report)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=encoder.classes_, yticklabels=encoder.classes_
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    print("\n" + summary)
    print(f"Saved results to: {out_dir.resolve()}")
    print("Reminder: demo labels are illustrative, not experimentally validated.")


if __name__ == "__main__":
    main()
