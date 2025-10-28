# backend/plot_evaluation.py
import json
import glob
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker

# ---- CONFIG ----
MODEL_DIR = r"D:\VScodefiles\MedReportGen-single\model\fine_tuned_t5_small_sickle_cell_gpu"
OUT_DIR = os.path.join(os.path.dirname(MODEL_DIR), "plots")
os.makedirs(OUT_DIR, exist_ok=True)

# Attempt to find an evaluation json and predictions csv
json_files = glob.glob(os.path.join(os.path.dirname(MODEL_DIR), "evaluation_results_*.json")) + glob.glob(os.path.join(MODEL_DIR, "evaluation_results_*.json")) + glob.glob(os.path.join(MODEL_DIR, "*.json"))
json_file = json_files[0] if json_files else None

csv_files = glob.glob(os.path.join(MODEL_DIR, "eval_predictions.csv")) + glob.glob(os.path.join(MODEL_DIR, "test_predictions.csv"))
csv_file = csv_files[0] if csv_files else None

if not json_file:
    raise FileNotFoundError("No evaluation JSON found. Put your evaluation JSON (evaluation_results_*.json) under model folder or backend/model/...")

print("Using json:", json_file)
with open(json_file, "r") as f:
    metrics = json.load(f)

# 1) Simple metric bar chart (BLEU / ROUGE1 / ROUGE2 / ROUGEL)
def plot_metrics(metrics, outpath):
    labels = []
    values = []
    # search for validation and test keys
    if "validation" in metrics:
        labels += [f"val_{k}" for k in ("bleu","rouge1","rouge2","rougeL")]
        values += [metrics["validation"].get("bleu",0),
                   metrics["validation"].get("rouge1",0),
                   metrics["validation"].get("rouge2",0),
                   metrics["validation"].get("rougeL",0)]
    if "test" in metrics:
        labels += [f"test_{k}" for k in ("bleu","rouge1","rouge2","rougeL")]
        values += [metrics["test"].get("bleu",0),
                   metrics["test"].get("rouge1",0),
                   metrics["test"].get("rouge2",0),
                   metrics["test"].get("rougeL",0)]
    if not labels:
        print("No validation/test metrics found in JSON.")
        return

    x = np.arange(len(labels))
    plt.figure(figsize=(12,5))
    bars = plt.bar(x, values, color=["#4c72b0" if "val" in lab else "#dd8452" for lab in labels])
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylim(0, 1.05 if max(values) <= 1 else max(values)*1.15)
    plt.title("Evaluation Metrics (validation vs test)")
    for b,v in zip(bars, values):
        plt.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    print("Saved", outpath)

plot_metrics(metrics, os.path.join(OUT_DIR, "metrics_bar.png"))

# 2) If predictions CSV exists, compute lengths & simple rouge distributions if present
if csv_file:
    print("Reading predictions CSV:", csv_file)
    df = pd.read_csv(csv_file)
    # compute lengths
    df["ref_len"] = df["reference"].astype(str).apply(lambda s: len(s.split()))
    df["pred_len"] = df["prediction"].astype(str).apply(lambda s: len(s.split()))

    # histogram of lengths
    plt.figure(figsize=(8,4))
    plt.hist(df["ref_len"], bins=30, alpha=0.6, label="reference")
    plt.hist(df["pred_len"], bins=30, alpha=0.6, label="prediction")
    plt.xlabel("Token count (approx)")
    plt.ylabel("Number of examples")
    plt.legend()
    plt.title("Reference vs Predicted length distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "length_histogram.png"))
    plt.close()
    print("Saved length histogram.")

    # If the CSV contains computed rouge columns, plot distribution; otherwise skip
    rouge_cols = [c for c in df.columns if c.lower().startswith("rouge")]
    if rouge_cols:
        plt.figure(figsize=(10,5))
        for c in rouge_cols:
            plt.hist(df[c].dropna(), bins=30, alpha=0.6, label=c)
        plt.legend()
        plt.title("Per-example ROUGE distributions")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "rouge_distributions.png"))
        plt.close()
        print("Saved rouge distributions.")
    else:
        # produce a simple similarity proxy: char-level overlap
        df["char_overlap"] = df.apply(lambda r: len(set(str(r["prediction"])) & set(str(r["reference"]))) / (len(set(str(r["reference"])))+1e-8), axis=1)
        plt.figure(figsize=(8,4))
        plt.hist(df["char_overlap"], bins=30)
        plt.title("Per-example character-overlap proxy distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "char_overlap_hist.png"))
        plt.close()
        print("Saved char_overlap_hist.png")

    # 3) Save worst examples by overlap (lowest char_overlap) for manual inspection
    worst = df.sort_values("char_overlap").head(50)[["structured","reference","prediction","char_overlap","ref_len","pred_len"]]
    worst.to_csv(os.path.join(OUT_DIR, "worst_50_by_overlap.csv"), index=False)
    print("Saved worst_50_by_overlap.csv")
else:
    print("No predictions CSV found; skipping per-example plots.")
