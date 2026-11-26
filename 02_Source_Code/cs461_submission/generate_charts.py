# -*- coding: utf-8 -*-
"""
Generates 5 publication-quality Thai academic figures (300 DPI)
strictly from cs461_submission/results/experiment_results.json and Wisesight CSVs.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.environ.setdefault("PYTHAINLP_DATA_DIR", os.path.join(BASE_DIR, ".pythainlp-data"))
from src.preprocessor import tokenize_thai

RESULTS_JSON = os.path.join(BASE_DIR, "cs461_submission", "results", "experiment_results.json")
FIG_DIR = os.path.join(BASE_DIR, "cs461_submission", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Configure clean Thai typography in Matplotlib
plt.rcParams["font.sans-serif"] = ["Tahoma", "Thonburi", "Sarabun", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#1E3A8A"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"
PURPLE = "#6D28D9"

CLASSES = ["เชิงกลาง", "เชิงบวก", "เชิงลบ"]
CLASS_LABELS_EN = ["เชิงกลาง\n(Neutral)", "เชิงบวก\n(Positive)", "เชิงลบ\n(Negative)"]


def load_results():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def fig1_dataset_eda(data):
    ds = data["dataset"]
    df_tr = pd.read_csv(os.path.join(BASE_DIR, "data", "wisesight_train.csv"))
    lengths = np.array([len(tokenize_thai(str(t), remove_stop=False)) for t in df_tr["review_text"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel A: Class distribution across Train / Val / Test
    splits = [
        ("Train\n(n=20,013)", ds["train_dist"], ds["train_split_count"], NAVY),
        ("Validation\n(n=3,532)", ds["val_dist"], ds["val_split_count"], TEAL),
        ("Test\n(n=2,617)", ds["test_dist"], ds["test_split_count"], AMBER),
    ]
    x = np.arange(len(CLASSES))
    width = 0.25

    for idx, (label, dist, total, color) in enumerate(splits):
        pcts = [100.0 * dist[c] / total for c in CLASSES]
        counts = [dist[c] for c in CLASSES]
        bars = ax1.bar(x + (idx - 1) * width, pcts, width, label=label, color=color, alpha=0.92, edgecolor="white")
        for b, pct, cnt in zip(bars, pcts, counts):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 1.0,
                f"{pct:.1f}%\n({cnt:,})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_LABELS_EN, fontsize=9.5)
    ax1.set_ylabel("สัดส่วนข้อมูล (%)", fontsize=10)
    ax1.set_ylim(0, 68)
    ax1.set_title("(ก) สัดส่วนคลาสความรู้สึกในชุด Train / Val / Test", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Token length distribution (0-150)
    clipped = lengths[lengths <= 150]
    ax2.hist(clipped, bins=50, color=NAVY, alpha=0.78, edgecolor="white", linewidth=0.5)
    med = ds["token_len_stats"]["median"]
    p95 = ds["token_len_stats"]["p95"]
    max_len = ds["max_seq_len"]

    ax2.axvline(med, color=TEAL, linestyle="--", linewidth=1.8, label=f"Median = {med} tokens")
    ax2.axvline(p95, color=AMBER, linestyle="--", linewidth=1.8, label=f"P95 = {p95} tokens")
    ax2.axvline(max_len, color=CORAL, linestyle="-", linewidth=2.0, label=f"MAX_LEN = {max_len} tokens")

    ax2.set_xlabel("จำนวนคำหลังตัดคำด้วย PyThaiNLP newmm (tokens)", fontsize=10)
    ax2.set_ylabel("จำนวนข้อความรีวิว (แสดงช่วง 0–150 tokens)", fontsize=10)
    ax2.set_xlim(0, 152)
    ax2.set_title("(ข) การกระจายความยาวข้อความรีวิว (Wisesight Train+Val)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    out = os.path.join(FIG_DIR, "fig1_dataset_eda.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def fig2_training_curves(data):
    dl_models = {m["model_name"]: m for m in data["deep_learning_models"]}
    target_specs = [
        ("TextCNN (k=2,3,4)", "TextCNN", SLATE),
        ("BiLSTM + Additive Attention", "BiLSTM+Attn", TEAL),
        ("ThaiSentiFusionNet (Proposed)", "ThaiSentiFusionNet (Proposed)", NAVY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.patch.set_facecolor("white")

    for full_name, short_lbl, color in target_specs:
        m = dl_models[full_name]
        hist = m["history"]
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["val_loss"] for h in hist]
        va_f1 = [h["val_macro_f1"] * 100.0 for h in hist]
        va_acc = [h["val_acc"] * 100.0 for h in hist]
        best_ep = m["best_epoch"]

        ax1.plot(epochs, tr_loss, linestyle="--", linewidth=1.6, alpha=0.72, color=color, label=f"{short_lbl} (Train)")
        ax1.plot(epochs, va_loss, linestyle="-", linewidth=2.3, marker="o", markersize=4, color=color, label=f"{short_lbl} (Val)")

        ax2.plot(epochs, va_f1, linestyle="-", linewidth=2.4, marker="o", markersize=4.5, color=color, label=f"{short_lbl} Val Macro F1")
        ax2.plot(epochs, va_acc, linestyle=":", linewidth=1.6, alpha=0.80, color=color, label=f"{short_lbl} Val Acc")

        # Mark best checkpoint
        best_row = next(h for h in hist if h["epoch"] == best_ep)
        ax2.scatter([best_ep], [best_row["val_macro_f1"] * 100.0], marker="*", s=160, color=CORAL if "Proposed" in short_lbl else color, zorder=6, edgecolor="black", linewidth=0.6)
        if "Proposed" in short_lbl:
            xytext = (best_ep - 2.3, best_row["val_macro_f1"] * 100.0 - 2.4)
        elif "TextCNN" in short_lbl:
            xytext = (best_ep - 3.6, best_row["val_macro_f1"] * 100.0 - 2.2)
        else:
            xytext = (best_ep - 1.2, best_row["val_macro_f1"] * 100.0 - 2.3)
        ax2.annotate(
            f"Best Ep {best_ep}: {best_row['val_macro_f1']*100:.2f}%",
            xy=(best_ep, best_row["val_macro_f1"] * 100.0),
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
            fontsize=8.0,
            fontweight="bold" if "Proposed" in short_lbl else "normal",
            color="#0F172A",
        )

    ax1.set_title("(ก) กราฟ Training Loss และ Validation Loss ต่อ Epoch", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Cross-Entropy Loss (Label Smoothing = 0.05)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", ncol=2, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_title("(ข) Validation Macro F1 และ Accuracy ต่อ Epoch (ดาว = Best Checkpoint)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("คะแนน (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.6, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", ncol=2, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    out = os.path.join(FIG_DIR, "fig2_training_curves.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def fig3_model_comparison(data):
    all_models = data["classical_baselines"] + data["deep_learning_models"]
    # Sort ascending so highest Macro F1 is at the top of horizontal bar chart
    all_models_sorted = sorted(all_models, key=lambda m: m["macro_f1"])

    names = []
    for m in all_models_sorted:
        n = m["model_name"]
        n = n.replace("TF-IDF + ", "ML: ").replace(" (Ablation)", "\n(Ablation)").replace(" (Proposed)", "\n(Proposed)")
        names.append(n)

    macro_f1 = [m["macro_f1"] * 100.0 for m in all_models_sorted]
    acc = [m["accuracy"] * 100.0 for m in all_models_sorted]
    neg_rec = [m["neg_recall"] * 100.0 for m in all_models_sorted]

    y = np.arange(len(names))
    h = 0.25

    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    fig.patch.set_facecolor("white")

    b1 = ax.barh(y + h, macro_f1, h, label="Macro F1-Score (%)", color=NAVY, alpha=0.92)
    b2 = ax.barh(y, acc, h, label="Accuracy (%)", color=TEAL, alpha=0.90)
    b3 = ax.barh(y - h, neg_rec, h, label="Negative Recall (%)", color=AMBER, alpha=0.88)

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2.0, f"{w:.2f}%", va="center", ha="left", fontsize=7.8, color="#1E293B")

    # Highlight proposed model row
    for idx, m in enumerate(all_models_sorted):
        if "Proposed" in m["model_name"]:
            ax.axhspan(idx - 0.43, idx + 0.43, color="#EFF6FF", zorder=0)
            ax.get_yticklabels()[idx].set_fontweight("bold") if idx < len(ax.get_yticklabels()) else None

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2)
    for ticklabel, m in zip(ax.get_yticklabels(), all_models_sorted):
        if "Proposed" in m["model_name"]:
            ticklabel.set_fontweight("bold")
            ticklabel.set_color(NAVY)

    ax.set_xlabel("คะแนนบน Official Wisesight Test Set (2,617 ตัวอย่าง) (%)", fontsize=10)
    ax.set_xlim(35, 92)
    ax.set_title("การเปรียบเทียบประสิทธิภาพทั้งหมด 8 โมเดล (Classical ML Baselines vs Ablation vs PyTorch DL)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=9.2, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.5)
    out = os.path.join(FIG_DIR, "fig3_model_comparison.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def fig4_confusion_matrices(data):
    baseline = next(m for m in data["classical_baselines"] if "Logistic Regression" in m["model_name"])
    proposed = next(m for m in data["deep_learning_models"] if "Proposed" in m["model_name"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], baseline, f"(ก) Baseline: {baseline['model_name']}\n(Acc: {baseline['accuracy']*100:.2f}%, Macro F1: {baseline['macro_f1']:.4f})"),
        (axes[1], proposed, f"(ข) Proposed: {proposed['model_name']}\n(Acc: {proposed['accuracy']*100:.2f}%, Macro F1: {proposed['macro_f1']:.4f})"),
    ]

    for idx_ax, (ax, model_info, title) in enumerate(panels):
        cm = np.array(model_info["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = (cm / np.maximum(row_sums, 1.0)) * 100.0

        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=90)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
        ticks = np.arange(len(CLASSES))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(CLASSES, fontsize=9.5)
        ax.set_yticklabels(CLASSES, fontsize=9.5)
        ax.set_xlabel("คลาสที่โมเดลทำนาย (Predicted)", fontsize=9.5)
        if idx_ax == 0:
            ax.set_ylabel("คลาสจริง (Actual)", fontsize=9.5)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                pct = cm_pct[i, j]
                txt_color = "white" if pct >= 52 else "#0F172A"
                ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.84, pad=0.03)
    cbar.set_label("สัดส่วน Recall รายแถว (%)", fontsize=9.5)

    out = os.path.join(FIG_DIR, "fig4_confusion_matrices.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def fig5_per_class_and_attention(data):
    baseline = next(m for m in data["classical_baselines"] if "Logistic Regression" in m["model_name"])
    cnn = next(m for m in data["deep_learning_models"] if "TextCNN" in m["model_name"])
    lstm = next(m for m in data["deep_learning_models"] if "BiLSTM" in m["model_name"])
    fusion = next(m for m in data["deep_learning_models"] if "Proposed" in m["model_name"])

    models_cmp = [
        ("LR Baseline", baseline, SLATE),
        ("TextCNN", cnn, AMBER),
        ("BiLSTM+Attn", lstm, TEAL),
        ("ThaiSentiFusionNet", fusion, NAVY),
    ]

    fig = plt.figure(figsize=(13.2, 5.5))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], hspace=0.48, wspace=0.28)

    # Panel A (left, spans both rows): Per-Class F1-score comparison
    ax_left = fig.add_subplot(gs[:, 0])
    x = np.arange(len(CLASSES))
    width = 0.19
    for idx, (lbl, m, col) in enumerate(models_cmp):
        f1s = [m["classification_report"][c]["f1-score"] * 100.0 for c in CLASSES]
        bars = ax_left.bar(x + (idx - 1.5) * width, f1s, width, label=lbl, color=col, alpha=0.92)
        for b, v in zip(bars, f1s):
            ax_left.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#1E293B")

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(CLASS_LABELS_EN, fontsize=9.5)
    ax_left.set_ylim(0, 88)
    ax_left.set_ylabel("F1-Score รายคลาส (%)", fontsize=10)
    ax_left.set_title("(ก) เปรียบเทียบ F1-Score รายคลาสระหว่างโมเดลหลัก", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax_left.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0", fontsize=8.5, loc="upper right", ncol=2)
    ax_left.grid(axis="y", linestyle="--", alpha=0.35)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    # Panel B (right, 2 stacked sub-axes): Attention Token Weights on 2 Showcase Examples
    showcase = data["showcase_examples"]
    # Pick clean positive Wisesight example and E-Commerce Mixed/Contrast complaint example
    pos_ex = next((ex for ex in showcase if ex.get("true_label") == "เชิงบวก" and ex.get("source") == "Wisesight Test" and len(ex["top_attended_tokens"]) >= 4), showcase[0])
    neg_ex = next((ex for ex in showcase if ex.get("true_label") == "ก่ำกึ่ง (ผสม)" and len(ex["top_attended_tokens"]) >= 4), showcase[-1])

    for row_idx, (ex, bar_col, prefix) in enumerate([(pos_ex, TEAL, "(ข1) ตัวอย่างเชิงบวก"), (neg_ex, CORAL, "(ข2) ตัวอย่างขัดแย้ง/เชิงลบ")]):
        ax_r = fig.add_subplot(gs[row_idx, 1])
        top_toks = ex["top_attended_tokens"][:6]
        tok_labels = [t["token"] for t in top_toks][::-1]
        tok_weights = [t["weight"] * 100.0 for t in top_toks][::-1]

        bars = ax_r.barh(np.arange(len(tok_labels)), tok_weights, color=bar_col, alpha=0.88, height=0.6)
        for b, w in zip(bars, tok_weights):
            ax_r.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2.0, f"{w:.1f}%", va="center", ha="left", fontsize=8.0)

        snippet = ex["text"].replace("\n", " ")
        if len(snippet) > 46:
            snippet = snippet[:43] + "..."
        ax_r.set_yticks(np.arange(len(tok_labels)))
        ax_r.set_yticklabels(tok_labels, fontsize=9.0)
        ax_r.set_xlim(0, max(tok_weights) * 1.28)
        ax_r.set_xlabel("ค่าน้ำหนัก Attention (%)", fontsize=8.8)
        ax_r.set_title(f"{prefix}: \"{snippet}\"", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
        ax_r.grid(axis="x", linestyle="--", alpha=0.35)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)

    out = os.path.join(FIG_DIR, "fig5_per_class_and_attention.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def main():
    data = load_results()
    fig1_dataset_eda(data)
    fig2_training_curves(data)
    fig3_model_comparison(data)
    fig4_confusion_matrices(data)
    fig5_per_class_and_attention(data)
    print("All 5 figures generated successfully.")


if __name__ == "__main__":
    main()
