# One-day execution checklist

- [ ] Create and activate the conda environment.
- [ ] Install requirements.
- [ ] Run the script once on the demo CSV.
- [ ] Confirm whether PyTorch detects CUDA (`Device: cuda` or `Device: cpu`).
- [ ] Read the code: tokenizer -> ESM model -> residue embeddings -> mean pooling.
- [ ] Explain why we use a pretrained model rather than training ESM from scratch.
- [ ] Replace the demo CSV with a curated, labelled protein dataset.
- [ ] Rerun, inspect `outputs/metrics.txt` and `outputs/confusion_matrix.png`.
- [ ] Add your own observations and limitations to the README.
- [ ] Push the project to GitHub.

## What you can honestly claim after completing the demo
"Implemented an ESM-2-based protein sequence embedding and classification workflow in Python, using a pretrained protein language model and a downstream Logistic Regression classifier. Tested CPU/GPU inference depending on available hardware."

Do not claim model fine-tuning or biological validation unless you actually complete those steps with suitable data.
