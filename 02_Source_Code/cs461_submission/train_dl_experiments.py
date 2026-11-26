# -*- coding: utf-8 -*-
"""
CS461 Neural Networks and Deep Learning - Final Project Experiment Suite
Benchmarks 4 Classical ML Baselines + 1 Ablation MLP + 3 PyTorch Deep Learning Models
(TextCNN, BiLSTM+AdditiveAttention, Subword-Lexical Residual MLP, and ThaiSentiFusionNet)
on the official Wisesight Sentiment Corpus (23,545 Train+Val / 2,617 Test).
"""

import os
import sys
import json
import time
import math
import random
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Ensure project root is importable
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Set PyThaiNLP data dir cleanly before importing src modules
os.environ.setdefault("PYTHAINLP_DATA_DIR", os.path.join(BASE_DIR, ".pythainlp-data"))

from src.preprocessor import clean_text, tokenize_thai
from src.model import create_pipeline, SUPPORTED_MODEL_TYPES, analyze_comment
from src.issue_classifier import classify_crm_issue, determine_crm_priority

# ---------------------------------------------------------------------------
# Reproducibility & Constants
# ---------------------------------------------------------------------------
SEED = 42
CLASSES = ["เชิงกลาง", "เชิงบวก", "เชิงลบ"]
LABEL2IDX = {c: i for i, c in enumerate(CLASSES)}
IDX2LABEL = {i: c for i, c in enumerate(CLASSES)}

MAX_LEN = 80
VOCAB_MIN_FREQ = 2
WORD_MAX_FEATURES = 8000
CHAR_MAX_FEATURES = 12000
BATCH_SIZE = 64
MAX_EPOCHS = 18
EARLY_STOP_PATIENCE = 5
GRAD_CLIP_NORM = 1.0

RESULTS_DIR = os.path.join(BASE_DIR, "cs461_submission", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_JSON = os.path.join(RESULTS_DIR, "experiment_results.json")
FUSION_CKPT = os.path.join(RESULTS_DIR, "thai_senti_fusion_net.pt")


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_layer_param_breakdown(model: nn.Module) -> list:
    """Returns non-overlapping submodule parameter breakdown summing to total_params."""
    rows = []
    for name, module in model.named_modules():
        # Leaf modules (no children) plus direct parameters if any
        children = list(module.children())
        if len(children) == 0:
            params = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
            if params > 0 or isinstance(module, (nn.Dropout, nn.LayerNorm)):
                rows.append({
                    "name": name,
                    "module_type": module.__class__.__name__,
                    "params": int(params),
                })
    return rows


# ---------------------------------------------------------------------------
# Dataset & Vocabulary Preparation
# ---------------------------------------------------------------------------
def build_vocab(token_lists, min_freq=VOCAB_MIN_FREQ):
    counter = Counter(tok for toks in token_lists for tok in toks)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab, counter


def encode_sequences(token_lists, vocab, max_len=MAX_LEN):
    n = len(token_lists)
    seq_arr = np.zeros((n, max_len), dtype=np.int64)
    len_arr = np.ones(n, dtype=np.int64)
    unk_idx = vocab["<UNK>"]
    for i, toks in enumerate(token_lists):
        if not toks:
            seq_arr[i, 0] = unk_idx
            len_arr[i] = 1
        else:
            trunc = toks[:max_len]
            seq_arr[i, : len(trunc)] = [vocab.get(t, unk_idx) for t in trunc]
            len_arr[i] = len(trunc)
    return seq_arr, len_arr


class HybridReviewDataset(Dataset):
    def __init__(self, seq_arr, len_arr, lex_sparse, labels):
        self.seq_arr = seq_arr
        self.len_arr = len_arr
        self.lex_sparse = lex_sparse
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.seq_arr[idx], self.len_arr[idx], idx, self.labels[idx]


def make_collate_fn(lex_sparse):
    def collate_fn(batch):
        seqs, lens, row_idxs, labels = zip(*batch)
        seqs_t = torch.tensor(np.stack(seqs), dtype=torch.long)
        lens_t = torch.tensor(lens, dtype=torch.long)
        lex_dense = lex_sparse[list(row_idxs)].toarray().astype(np.float32)
        lex_t = torch.from_numpy(lex_dense)
        labels_t = torch.tensor(labels, dtype=torch.long)
        return seqs_t, lens_t, lex_t, labels_t

    return collate_fn


# ---------------------------------------------------------------------------
# PyTorch Model Architectures
# ---------------------------------------------------------------------------
class TextCNN(nn.Module):
    """Multi-scale 1D Convolutional Network (k=2, 3, 4) for Thai text."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, num_filters: int = 96, num_classes: int = 3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(0.35)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim, num_filters, kernel_size=k),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
            )
            for k in (2, 3, 4)
        ])
        self.classifier = nn.Sequential(
            nn.Dropout(0.50),
            nn.Linear(num_filters * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq, lengths, x_lex=None):
        emb = self.emb_dropout(self.embedding(x_seq))  # (B, T, E)
        emb_t = emb.transpose(1, 2)  # (B, E, T)
        pooled = []
        for conv_block in self.convs:
            feat = conv_block(emb_t)  # (B, C, T-k+1)
            pooled.append(torch.max(feat, dim=2).values)
        concat = torch.cat(pooled, dim=1)  # (B, 288)
        logits = self.classifier(concat)
        return logits, {}


class AdditiveSelfAttention(nn.Module):
    """Bahdanau-style Additive Self-Attention over masked RNN hidden states."""

    def __init__(self, hidden_dim: int, attn_dim: int = 96):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, hidden_states, mask):
        # hidden_states: (B, T, H), mask: (B, T) bool (True for valid tokens)
        energy = torch.tanh(self.proj(hidden_states))  # (B, T, A)
        scores = self.score(energy).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=1)  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), hidden_states).squeeze(1)  # (B, H)
        return context, alpha


class BiLSTMAttention(nn.Module):
    """Bidirectional LSTM + Masked Additive Self-Attention."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 96, num_classes: int = 3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(0.35)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = AdditiveSelfAttention(hidden_dim * 2, attn_dim=96)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.50),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq, lengths, x_lex=None):
        B, T = x_seq.shape
        emb = self.emb_dropout(self.embedding(x_seq))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        rnn_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        mask = torch.arange(T, device=x_seq.device).unsqueeze(0) < lengths.unsqueeze(1)
        context, alpha = self.attention(rnn_out, mask)
        context = self.norm(context)
        logits = self.classifier(context)
        return logits, {"alpha": alpha}


class LexicalResidualBranch(nn.Module):
    """Subword & Word TF-IDF Projection + Residual MLP Block."""

    def __init__(self, lex_dim: int, branch_dim: int = 128, in_dropout: float = 0.45, hid_dropout: float = 0.50):
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout)
        self.proj = nn.Linear(lex_dim, branch_dim)
        self.proj_norm = nn.LayerNorm(branch_dim)
        self.proj_act = nn.GELU()
        self.proj_drop = nn.Dropout(hid_dropout)

        self.res_fc1 = nn.Linear(branch_dim, branch_dim)
        self.res_norm = nn.LayerNorm(branch_dim)
        self.res_act = nn.GELU()
        self.res_drop = nn.Dropout(0.40)
        self.res_fc2 = nn.Linear(branch_dim, branch_dim)

    def forward(self, x_lex):
        h = self.proj_drop(self.proj_act(self.proj_norm(self.proj(self.in_drop(x_lex)))))
        res = self.res_fc2(self.res_drop(self.res_act(self.res_norm(self.res_fc1(h)))))
        return h + res


class SubwordLexicalResidualMLP(nn.Module):
    """Ablation Model: Branch B only (no sequential RNN)."""

    def __init__(self, lex_dim: int, branch_dim: int = 128, num_classes: int = 3):
        super().__init__()
        self.lex_branch = LexicalResidualBranch(lex_dim, branch_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(branch_dim),
            nn.Dropout(0.35),
            nn.Linear(branch_dim, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq, lengths, x_lex):
        z_lex = self.lex_branch(x_lex)
        logits = self.head(z_lex)
        return logits, {}


class ThaiSentiFusionNet(nn.Module):
    """
    Proposed Dual-Branch Hybrid Architecture:
      - Branch A (Sequential Context): Embedding -> BiGRU -> Masked Additive Self-Attention -> Projection
      - Branch B (Subword-Lexical): Word (1-2g) + Char_wb (3-5g) TF-IDF -> Residual MLP Block
      - Gated Multimodal Fusion: g * z_seq + (1 - g) * z_lex
      - Classification Head: LayerNorm -> GELU MLP -> 3 Sentiment Logits
    """

    def __init__(
        self,
        vocab_size: int,
        lex_dim: int,
        embed_dim: int = 128,
        gru_hidden: int = 96,
        branch_dim: int = 128,
        num_classes: int = 3,
    ):
        super().__init__()
        # Branch A: Sequential Context
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(0.40)
        self.bigru = nn.GRU(
            embed_dim,
            gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = AdditiveSelfAttention(gru_hidden * 2, attn_dim=96)
        self.seq_norm = nn.LayerNorm(gru_hidden * 2)
        self.seq_proj = nn.Linear(gru_hidden * 2, branch_dim)
        self.seq_act = nn.GELU()
        self.seq_drop = nn.Dropout(0.45)

        # Branch B: Subword-Lexical Residual
        self.lex_branch = LexicalResidualBranch(lex_dim, branch_dim, in_dropout=0.60, hid_dropout=0.55)

        # Gated Multimodal Fusion
        self.gate_proj = nn.Linear(branch_dim * 2, branch_dim)

        # Classification Head
        self.head = nn.Sequential(
            nn.LayerNorm(branch_dim),
            nn.Dropout(0.35),
            nn.Linear(branch_dim, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq, lengths, x_lex):
        B, T = x_seq.shape
        # Branch A
        emb = self.emb_dropout(self.embedding(x_seq))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.bigru(packed)
        rnn_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        mask = torch.arange(T, device=x_seq.device).unsqueeze(0) < lengths.unsqueeze(1)
        attn_ctx, alpha = self.attention(rnn_out, mask)
        z_seq = self.seq_drop(self.seq_act(self.seq_proj(self.seq_norm(attn_ctx))))

        # Branch B
        z_lex = self.lex_branch(x_lex)

        # Gated Multimodal Fusion
        g = torch.sigmoid(self.gate_proj(torch.cat([z_seq, z_lex], dim=1)))
        z_fused = g * z_seq + (1.0 - g) * z_lex

        logits = self.head(z_fused)
        return logits, {"alpha": alpha, "gate": g}


# ---------------------------------------------------------------------------
# Evaluation & Training Utilities
# ---------------------------------------------------------------------------
def compute_eval_metrics(y_true_idx, y_pred_idx):
    y_true = [IDX2LABEL[int(i)] for i in y_true_idx]
    y_pred = [IDX2LABEL[int(i)] for i in y_pred_idx]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=CLASSES, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "neg_recall": round(float(rep["เชิงลบ"]["recall"]), 4),
        "classification_report": rep,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def evaluate_pytorch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds, all_probs, all_labels = [], [], []
    all_alphas, all_gates = [], []

    for seqs, lens, lex, labels in loader:
        seqs, lens, lex, labels = seqs.to(device), lens.to(device), lex.to(device), labels.to(device)
        logits, aux = model(seqs, lens, lex)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        if "alpha" in aux:
            all_alphas.append(aux["alpha"].cpu().numpy())
        if "gate" in aux:
            all_gates.append(aux["gate"].cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    probs_mat = np.concatenate(all_probs, axis=0)
    avg_loss = total_loss / max(1, total_n)
    acc = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))

    extras = {}
    if all_alphas:
        extras["alphas"] = np.concatenate(all_alphas, axis=0)
    if all_gates:
        extras["gates"] = np.concatenate(all_gates, axis=0)

    return avg_loss, acc, macro_f1, y_true, y_pred, probs_mat, extras


def train_pytorch_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: torch.device = torch.device("cpu"),
    optimizer_groups=None,
    hp_overrides: dict = None,
):
    print(f"\n--- Training {name} (Params: {count_trainable_params(model):,}) ---")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    if optimizer_groups is not None:
        optimizer = torch.optim.AdamW(optimizer_groups)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    history = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_n = 0

        for seqs, lens, lex, labels in train_loader:
            seqs, lens, lex, labels = seqs.to(device), lens.to(device), lex.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(seqs, lens, lex)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
            running_n += bs

        train_loss = running_loss / max(1, running_n)
        train_acc = running_correct / max(1, running_n)

        val_loss, val_acc, val_f1, _, _, _, _ = evaluate_pytorch(model, val_loader, criterion, device)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_f1)
        ep_time = time.perf_counter() - t_ep

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "lr": cur_lr,
            "epoch_time_sec": round(ep_time, 2),
        })

        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} MacroF1: {val_f1:.4f} | "
            f"LR: {cur_lr:.2e} ({ep_time:.1f}s)"
        )

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, Val MacroF1: {best_val_f1:.4f})")
                break

    total_train_time = time.perf_counter() - t_train_start

    # Restore best checkpoint
    model.load_state_dict(best_state)
    model.eval()

    # Timed test inference
    t_inf_start = time.perf_counter()
    test_loss, test_acc, test_f1, y_true, y_pred, test_probs, test_extras = evaluate_pytorch(
        model, test_loader, criterion, device
    )
    inf_elapsed = time.perf_counter() - t_inf_start
    inf_ms_per_1000 = (inf_elapsed / len(y_true)) * 1000.0 * 1000.0

    # Validation metrics at best checkpoint
    _, val_acc_best, val_f1_best, y_val_true, y_val_pred, _, _ = evaluate_pytorch(
        model, val_loader, criterion, device
    )

    metrics = compute_eval_metrics(y_true, y_pred)
    metrics.update({
        "model_name": name,
        "family": "Deep Learning (PyTorch)",
        "total_params": int(count_trainable_params(model)),
        "layer_breakdown": get_layer_param_breakdown(model),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "best_val_acc": round(float(val_acc_best), 4),
        "best_val_macro_f1": round(float(val_f1_best), 4),
        "test_loss": round(float(test_loss), 4),
        "train_time_sec": round(float(total_train_time), 2),
        "inference_ms_per_1000": round(float(inf_ms_per_1000), 2),
        "hyperparameters": {
            "optimizer": "AdamW",
            "initial_lr": lr,
            "weight_decay": weight_decay,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "label_smoothing": 0.05,
            "grad_clip": GRAD_CLIP_NORM,
            "class_weighting": "soft_inverse_sqrt",
            **(hp_overrides or {}),
        },
        "history": history,
    })
    print(
        f"  => Test Result [{name}]: Acc={metrics['accuracy']:.4f}, "
        f"MacroF1={metrics['macro_f1']:.4f}, WeightedF1={metrics['weighted_f1']:.4f}, "
        f"NegRecall={metrics['neg_recall']:.4f}"
    )
    return model, metrics, y_true, y_pred, test_probs, test_extras


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    t_all = time.perf_counter()
    device = torch.device("cpu")

    print("=" * 72)
    print("CS461 Deep Learning & Baseline Benchmark Suite")
    print("=" * 72)

    # 1. Load Raw & Clean Dataset Stats
    df_train_full = pd.read_csv(os.path.join(BASE_DIR, "data", "wisesight_train.csv"))
    df_test = pd.read_csv(os.path.join(BASE_DIR, "data", "wisesight_test.csv"))
    with open(os.path.join(BASE_DIR, "data", "train_label.txt"), encoding="utf-8") as f:
        raw_train_labels = [l.strip() for l in f if l.strip()]
    with open(os.path.join(BASE_DIR, "data", "test_label.txt"), encoding="utf-8") as f:
        raw_test_labels = [l.strip() for l in f if l.strip()]

    raw_train_cnt = dict(Counter(raw_train_labels))
    raw_test_cnt = dict(Counter(raw_test_labels))

    # 2. Stratified Train (85%) / Val (15%) Split on Official Train Set
    idx_all = np.arange(len(df_train_full))
    y_full = df_train_full["sentiment_th"].map(LABEL2IDX).values
    idx_tr, idx_va = train_test_split(
        idx_all, test_size=0.15, stratify=y_full, random_state=SEED
    )

    df_tr = df_train_full.iloc[idx_tr].reset_index(drop=True)
    df_va = df_train_full.iloc[idx_va].reset_index(drop=True)
    y_tr = df_tr["sentiment_th"].map(LABEL2IDX).values
    y_va = df_va["sentiment_th"].map(LABEL2IDX).values
    y_te = df_test["sentiment_th"].map(LABEL2IDX).values

    # 3. Tokenize & Clean (once for speed, preserving negation & GenZ words)
    print("Tokenizing Wisesight corpus with PyThaiNLP newmm + CUSTOM_DICT...")
    t_tok = time.perf_counter()
    tr_clean_text = [clean_text(str(t)).lower() for t in df_tr["review_text"]]
    va_clean_text = [clean_text(str(t)).lower() for t in df_va["review_text"]]
    te_clean_text = [clean_text(str(t)).lower() for t in df_test["review_text"]]

    tr_tokens = [[tok.lower() for tok in tokenize_thai(str(t), remove_stop=False)] for t in df_tr["review_text"]]
    va_tokens = [[tok.lower() for tok in tokenize_thai(str(t), remove_stop=False)] for t in df_va["review_text"]]
    te_tokens = [[tok.lower() for tok in tokenize_thai(str(t), remove_stop=False)] for t in df_test["review_text"]]
    print(f"Tokenization complete in {time.perf_counter() - t_tok:.2f}s")

    all_train_full_lens = np.array([len(t) for t in tr_tokens + va_tokens])
    empty_train_count = int((all_train_full_lens == 0).sum())
    empty_test_count = int(sum(1 for t in te_tokens if len(t) == 0))

    # 4. Fit Vocabulary & Dual TF-IDF Strictly on 20,013 Train Split (Zero Leakage)
    vocab, token_counter = build_vocab(tr_tokens, min_freq=VOCAB_MIN_FREQ)
    vocab_size = len(vocab)
    print(f"Train-split Vocabulary size (min_freq={VOCAB_MIN_FREQ}): {vocab_size:,} (total unique={len(token_counter):,})")

    X_tr_seq, L_tr = encode_sequences(tr_tokens, vocab, MAX_LEN)
    X_va_seq, L_va = encode_sequences(va_tokens, vocab, MAX_LEN)
    X_te_seq, L_te = encode_sequences(te_tokens, vocab, MAX_LEN)

    word_vec = TfidfVectorizer(
        tokenizer=lambda x: x,
        preprocessor=lambda x: x,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        max_features=WORD_MAX_FEATURES,
        min_df=2,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=CHAR_MAX_FEATURES,
        min_df=3,
        sublinear_tf=True,
    )
    X_tr_word = word_vec.fit_transform(tr_tokens)
    X_va_word = word_vec.transform(va_tokens)
    X_te_word = word_vec.transform(te_tokens)

    X_tr_char = char_vec.fit_transform(tr_clean_text)
    X_va_char = char_vec.transform(va_clean_text)
    X_te_char = char_vec.transform(te_clean_text)

    X_tr_lex = sparse.hstack([X_tr_word, X_tr_char]).tocsr()
    X_va_lex = sparse.hstack([X_va_word, X_va_char]).tocsr()
    X_te_lex = sparse.hstack([X_te_word, X_te_char]).tocsr()
    lex_dim = X_tr_lex.shape[1]
    print(f"Dual TF-IDF Feature Dimension: {X_tr_word.shape[1]:,} word + {X_tr_char.shape[1]:,} char_wb = {lex_dim:,}")

    # Soft-balanced class weights: w_c = (N / (3 * N_c)) ** 0.5
    counts_tr = np.bincount(y_tr, minlength=3).astype(np.float64)
    raw_weights = (len(y_tr) / (3.0 * counts_tr)) ** 0.5
    class_weights_t = torch.tensor(raw_weights, dtype=torch.float32)
    print("Soft-balanced class weights:", {CLASSES[i]: round(float(raw_weights[i]), 4) for i in range(3)})

    # DataLoaders
    train_ds = HybridReviewDataset(X_tr_seq, L_tr, X_tr_lex, y_tr)
    val_ds = HybridReviewDataset(X_va_seq, L_va, X_va_lex, y_va)
    test_ds = HybridReviewDataset(X_te_seq, L_te, X_te_lex, y_te)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_collate_fn(X_tr_lex))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=make_collate_fn(X_va_lex))
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=make_collate_fn(X_te_lex))

    update_fusion_only = "--update-fusion" in sys.argv and os.path.exists(RESULTS_JSON)
    if update_fusion_only:
        print("\n[--update-fusion] Loading existing Classical ML & DL-1..3 results from JSON...")
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            prev_payload = json.load(f)
        classical_results = prev_payload["classical_baselines"]
        dl_results = [m for m in prev_payload["deep_learning_models"] if "Proposed" not in m["model_name"]]
    else:
        # 5. Train & Evaluate All 4 Classical ML Baselines (on full 23,545 -> 2,617)
        print("\n" + "=" * 72)
        print("Evaluating 4 Classical ML Baselines (src.model.create_pipeline)")
        print("=" * 72)
        X_full_tr_text = df_train_full["review_text"].astype(str).tolist()
        y_full_tr_lbl = df_train_full["sentiment_th"].tolist()
        X_te_text = df_test["review_text"].astype(str).tolist()

        classical_results = []
        for m_type in SUPPORTED_MODEL_TYPES:
            t0 = time.perf_counter()
            pipe = create_pipeline(model_type=m_type, max_features=8000, ngram_range=(1, 2), c_value=1.0, n_estimators=100)
            pipe.fit(X_full_tr_text, y_full_tr_lbl)
            t_fit = time.perf_counter() - t0

            t_inf0 = time.perf_counter()
            y_pred_lbl = pipe.predict(X_te_text)
            t_inf = time.perf_counter() - t_inf0
            inf_ms = (t_inf / len(X_te_text)) * 1000.0 * 1000.0

            y_pred_idx = [LABEL2IDX[l] for l in y_pred_lbl]
            clf = pipe.named_steps["clf"]
            if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
                n_params = int(clf.coef_.size + clf.intercept_.size)
            elif hasattr(clf, "feature_log_prob_"):
                n_params = int(clf.feature_log_prob_.size + clf.class_log_prior_.size)
            elif hasattr(clf, "calibrated_classifiers_"):
                n_params = int(sum(
                    c.estimator.coef_.size + c.estimator.intercept_.size for c in clf.calibrated_classifiers_
                ))
            elif hasattr(clf, "estimators_"):
                n_params = int(sum(est.tree_.node_count for est in clf.estimators_))
            else:
                n_params = 0

            res = compute_eval_metrics(y_te, y_pred_idx)
            res.update({
                "model_name": f"TF-IDF + {m_type}",
                "short_name": m_type,
                "family": "Classical ML Baseline",
                "total_params": n_params,
                "train_time_sec": round(float(t_fit), 2),
                "inference_ms_per_1000": round(float(inf_ms), 2),
            })
            classical_results.append(res)
            print(
                f"  [{m_type}] Acc={res['accuracy']:.4f}, MacroF1={res['macro_f1']:.4f}, "
                f"WeightedF1={res['weighted_f1']:.4f}, NegRecall={res['neg_recall']:.4f} ({t_fit:.1f}s)"
            )

        # 6. Train & Evaluate PyTorch Models
        print("\n" + "=" * 72)
        print("Training PyTorch Deep Learning Models")
        print("=" * 72)

        dl_results = []

        # DL-1: TextCNN
        set_seed(SEED)
        textcnn = TextCNN(vocab_size=vocab_size, embed_dim=128, num_filters=96, num_classes=3)
        _, res_cnn, _, _, _, _ = train_pytorch_model(
            "TextCNN (k=2,3,4)", textcnn, train_loader, val_loader, test_loader,
            class_weights_t, lr=1e-3, weight_decay=1e-2, device=device
        )
        dl_results.append(res_cnn)

        # DL-2: BiLSTM + Additive Self-Attention
        set_seed(SEED)
        bilstm = BiLSTMAttention(vocab_size=vocab_size, embed_dim=128, hidden_dim=96, num_classes=3)
        _, res_lstm, _, _, _, _ = train_pytorch_model(
            "BiLSTM + Additive Attention", bilstm, train_loader, val_loader, test_loader,
            class_weights_t, lr=1e-3, weight_decay=1e-2, device=device
        )
        dl_results.append(res_lstm)

        # DL-3 (Ablation): Subword-Lexical Residual MLP (Branch B only)
        set_seed(SEED)
        lex_mlp = SubwordLexicalResidualMLP(lex_dim=lex_dim, branch_dim=128, num_classes=3)
        _, res_lex, _, _, _, _ = train_pytorch_model(
            "Subword-Lexical Residual MLP (Ablation)", lex_mlp, train_loader, val_loader, test_loader,
            class_weights_t, lr=1e-3, weight_decay=2e-2, device=device
        )
        dl_results.append(res_lex)

    # DL-4 (Proposed Main Model): ThaiSentiFusionNet with differential LR & strong lexical regularization
    set_seed(SEED)
    fusion_net = ThaiSentiFusionNet(
        vocab_size=vocab_size, lex_dim=lex_dim, embed_dim=128, gru_hidden=96, branch_dim=128, num_classes=3
    )
    lex_params = list(fusion_net.lex_branch.parameters())
    lex_ids = {id(p) for p in lex_params}
    seq_fusion_params = [p for p in fusion_net.parameters() if id(p) not in lex_ids]
    fusion_opt_groups = [
        {"params": seq_fusion_params, "lr": 8e-4, "weight_decay": 2e-2},
        {"params": lex_params, "lr": 2.5e-4, "weight_decay": 6e-2},
    ]
    fusion_net, res_fusion, y_te_true, y_te_pred, te_probs, te_extras = train_pytorch_model(
        "ThaiSentiFusionNet (Proposed)", fusion_net, train_loader, val_loader, test_loader,
        class_weights_t, lr=8e-4, weight_decay=2e-2, device=device,
        optimizer_groups=fusion_opt_groups,
        hp_overrides={"lex_branch_lr": 2.5e-4, "lex_branch_weight_decay": 6e-2, "lex_in_dropout": 0.60},
    )

    # Save checkpoint of proposed model
    torch.save({
        "state_dict": fusion_net.state_dict(),
        "vocab_size": vocab_size,
        "lex_dim": lex_dim,
        "classes": CLASSES,
    }, FUSION_CKPT)

    # 7. Analyze Gated Fusion Behavior & Extract Attention / Error Examples
    gates_mat = te_extras["gates"]  # (2617, 128)
    alphas_mat = te_extras["alphas"]  # (2617, 80)
    gate_per_sample = gates_mat.mean(axis=1)
    short_mask = L_te <= 10
    long_mask = L_te > 10
    res_fusion["gate_analysis"] = {
        "mean_gate_seq_weight": round(float(gate_per_sample.mean()), 4),
        "std_gate_seq_weight": round(float(gate_per_sample.std()), 4),
        "short_reviews_le10_mean_gate": round(float(gate_per_sample[short_mask].mean()), 4),
        "long_reviews_gt10_mean_gate": round(float(gate_per_sample[long_mask].mean()), 4),
    }
    dl_results.append(res_fusion)

    # Helper to format top attended tokens for any test index
    def get_top_tokens(toks, alpha_row, top_k=5):
        valid_len = min(len(toks), MAX_LEN)
        if valid_len == 0:
            return []
        pairs = [(toks[j], round(float(alpha_row[j]), 4)) for j in range(valid_len)]
        pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
        return [{"token": t, "weight": w} for t, w in pairs_sorted[:top_k]]

    # 8. Extract Showcase Correct Examples (Wisesight Test + E-Commerce Sample Reviews)
    showcase_examples = []
    # 3 strong Wisesight test examples (one per class)
    for cls_idx, cls_name in enumerate(CLASSES):
        cands = [
            i for i in range(len(df_test))
            if y_te_true[i] == cls_idx and y_te_pred[i] == cls_idx and 4 <= len(te_tokens[i]) <= 28
        ]
        # pick highest confidence among reasonably readable lengths
        cands.sort(key=lambda i: float(te_probs[i, cls_idx]), reverse=True)
        if cands:
            idx = cands[0]
            txt = str(df_test.loc[idx, "review_text"])
            issue_cat, matched_kw = classify_crm_issue(txt)
            prio = determine_crm_priority(cls_name, issue_cat)
            showcase_examples.append({
                "source": "Wisesight Test",
                "text": txt,
                "true_label": cls_name,
                "pred_label": cls_name,
                "probabilities": {CLASSES[c]: round(float(te_probs[idx, c]), 4) for c in range(3)},
                "top_attended_tokens": get_top_tokens(te_tokens[idx], alphas_mat[idx], top_k=6),
                "gate_seq_weight": round(float(gate_per_sample[idx]), 4),
                "crm_issue": issue_cat,
                "crm_priority": prio["level"],
            })

    # Plus 4 real E-Commerce / Gen Z / Mixed examples from sample_customer_reviews.csv
    sample_df = pd.read_csv(os.path.join(BASE_DIR, "data", "sample_customer_reviews.csv"))
    baseline_pipe = joblib.load(os.path.join(BASE_DIR, "models", "baseline_model.pkl"))
    pick_indices = []
    for target_lbl in ["เชิงบวก", "เชิงลบ", "เชิงกลาง", "ก่ำกึ่ง (ผสม)"]:
        sub = sample_df[sample_df["หมวดหมู่จริง"] == target_lbl]
        if not sub.empty:
            pick_indices.append(int(sub.index[0]))

    if pick_indices:
        s_texts = [str(sample_df.loc[i, "ข้อความรีวิว"]) for i in pick_indices]
        s_toks = [[tok.lower() for tok in tokenize_thai(t, remove_stop=False)] for t in s_texts]
        s_clean = [clean_text(t).lower() for t in s_texts]
        s_seq, s_len = encode_sequences(s_toks, vocab, MAX_LEN)
        s_lex = sparse.hstack([word_vec.transform(s_toks), char_vec.transform(s_clean)]).tocsr()
        with torch.no_grad():
            logits_s, aux_s = fusion_net(
                torch.tensor(s_seq, dtype=torch.long),
                torch.tensor(s_len, dtype=torch.long),
                torch.from_numpy(s_lex.toarray().astype(np.float32)),
            )
            probs_s = torch.softmax(logits_s, dim=1).numpy()
            alphas_s = aux_s["alpha"].numpy()
            gates_s = aux_s["gate"].numpy().mean(axis=1)

        for k, s_idx in enumerate(pick_indices):
            txt = s_texts[k]
            true_lbl = str(sample_df.loc[s_idx, "หมวดหมู่จริง"])
            dl_pred = IDX2LABEL[int(np.argmax(probs_s[k]))]
            hybrid_res = analyze_comment(baseline_pipe, txt)
            issue_cat, _ = classify_crm_issue(txt, negative_clauses=hybrid_res.get("negative_parts"))
            prio = determine_crm_priority(hybrid_res["prediction"], issue_cat)
            showcase_examples.append({
                "source": f"E-Commerce Demo ({sample_df.loc[s_idx, 'ช่องทาง']})",
                "text": txt,
                "true_label": true_lbl,
                "dl_pred_label": dl_pred,
                "hybrid_crm_pred": hybrid_res["prediction"],
                "probabilities": {CLASSES[c]: round(float(probs_s[k, c]), 4) for c in range(3)},
                "top_attended_tokens": get_top_tokens(s_toks[k], alphas_s[k], top_k=6),
                "gate_seq_weight": round(float(gates_s[k]), 4),
                "crm_issue": issue_cat,
                "crm_priority": prio["level"],
            })

    # 9. Extract Real Misclassified Examples from Wisesight Test Set for Error Analysis
    error_examples = []
    pairs = [
        (1, 0),  # pos -> neu
        (2, 0),  # neg -> neu
        (0, 2),  # neu -> neg
        (0, 1),  # neu -> pos
        (1, 2),  # pos -> neg
        (2, 1),  # neg -> pos
    ]
    for t_c, p_c in pairs:
        errs = [i for i in range(len(df_test)) if y_te_true[i] == t_c and y_te_pred[i] == p_c]
        # Prefer diverse readable lengths (not only 1000-char spam)
        errs_readable = [i for i in errs if 15 <= len(str(df_test.loc[i, "review_text"])) <= 220]
        errs_sorted = sorted(
            errs_readable if len(errs_readable) >= 4 else errs,
            key=lambda i: float(te_probs[i, p_c]),
            reverse=True,
        )
        for i in errs_sorted[:4]:
            error_examples.append({
                "test_index": int(i),
                "text": str(df_test.loc[i, "review_text"]),
                "true_label": IDX2LABEL[t_c],
                "pred_label": IDX2LABEL[p_c],
                "token_count": int(len(te_tokens[i])),
                "probabilities": {CLASSES[c]: round(float(te_probs[i, c]), 4) for c in range(3)},
                "top_attended_tokens": get_top_tokens(te_tokens[i], alphas_mat[i], top_k=5),
                "gate_seq_weight": round(float(gate_per_sample[i]), 4),
            })

    # Also compute per-error-pair counts in confusion matrix
    cm_fusion = res_fusion["confusion_matrix"]
    total_errors = int(sum(sum(row) for row in cm_fusion) - sum(cm_fusion[i][i] for i in range(3)))

    # 10. Save All Structured Results
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "dataset": {
            "name": "Wisesight Sentiment Corpus",
            "raw_train_total": len(raw_train_labels),
            "raw_test_total": len(raw_test_labels),
            "raw_total": len(raw_train_labels) + len(raw_test_labels),
            "raw_train_counts": raw_train_cnt,
            "raw_test_counts": raw_test_cnt,
            "usable_3class_total": len(df_train_full) + len(df_test),
            "official_train_3class": len(df_train_full),
            "train_split_count": len(df_tr),
            "val_split_count": len(df_va),
            "test_split_count": len(df_test),
            "train_dist": df_tr["sentiment_th"].value_counts().to_dict(),
            "val_dist": df_va["sentiment_th"].value_counts().to_dict(),
            "test_dist": df_test["sentiment_th"].value_counts().to_dict(),
            "max_seq_len": MAX_LEN,
            "vocab_min_freq": VOCAB_MIN_FREQ,
            "vocab_size": vocab_size,
            "total_unique_train_tokens": len(token_counter),
            "word_tfidf_dim": int(X_tr_word.shape[1]),
            "char_tfidf_dim": int(X_tr_char.shape[1]),
            "total_lex_dim": int(lex_dim),
            "token_len_stats": {
                "mean": round(float(all_train_full_lens.mean()), 2),
                "median": int(np.median(all_train_full_lens)),
                "p75": int(np.percentile(all_train_full_lens, 75)),
                "p90": int(np.percentile(all_train_full_lens, 90)),
                "p95": int(np.percentile(all_train_full_lens, 95)),
                "p99": int(np.percentile(all_train_full_lens, 99)),
                "max": int(all_train_full_lens.max()),
                "empty_after_clean_train": empty_train_count,
                "empty_after_clean_test": empty_test_count,
            },
            "soft_class_weights": {CLASSES[i]: round(float(raw_weights[i]), 4) for i in range(3)},
        },
        "classical_baselines": classical_results,
        "deep_learning_models": dl_results,
        "showcase_examples": showcase_examples,
        "error_analysis": {
            "total_test_samples": len(df_test),
            "total_errors_fusion": total_errors,
            "error_rate_fusion": round(total_errors / len(df_test), 4),
            "examples": error_examples,
        },
        "total_pipeline_runtime_sec": round(time.perf_counter() - t_all, 2),
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"All experiments complete in {payload['total_pipeline_runtime_sec']:.1f}s")
    print(f"Results saved to: {RESULTS_JSON}")
    print("=" * 72)


if __name__ == "__main__":
    main()
