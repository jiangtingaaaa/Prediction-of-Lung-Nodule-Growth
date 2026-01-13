
import os
import sys
import math
import gc
import random
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

import SimpleITK as sitk

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
)

# =========================================================
# Plot style (paper-friendly)
# =========================================================
mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "font.size": 14,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 13,
    "lines.linewidth": 3.2,
    "lines.markersize": 7,
})

# =========================================================
# 1) IMPORT NETWORKS
# =========================================================
from net_classify import ClassifyNet, ClassifyNet_O, ClassifyNet_M, ClassifyNet_R

# =========================================================
# 2) CONFIGURATION
# =========================================================
TRAIN_IMG_PATH = r"/media/DataA/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIs"
TRAIN_CSV_PATH = r"testing_Radiomics_Feature3.csv"

TEST_INT_IMG_PATH = r"/media/DataA/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIst"
TEST_INT_CSV_PATH = r"testing_internal_52_157.csv"

TEST_EXT_IMG_PATH = r"/media/DataA/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIst"
TEST_EXT_CSV_PATH = r"testing_external_rest.csv"

SAVE_DIR = "./DL_4Models_5fold_InternalExternal_PPVBias_DeLong"
os.makedirs(SAVE_DIR, exist_ok=True)

N_FOLDS = 5
EPOCHS = 50
PATIENCE = 10
BATCH_SIZE = 2
LEARNING_RATE = 1e-3
XYZ_DOWN_SCALE = (64, 64, 64)
NUM_WORKERS = 0
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_TO_RUN = {
    "ClassifyNet_O": ClassifyNet_O,
    "ClassifyNet_M": ClassifyNet_M,
    "ClassifyNet_R": ClassifyNet_R,
    "ClassifyNet_All": ClassifyNet,  # in net_classify1: All is PNQuant-like
}

# Your palette (keep as-is)
COLORS = ['#F8B195', '#B2DFDB', '#D8BFD8', '#AEC6CF']

# Baselines keep ordinary threshold
THRESH_MODE_BASELINE = "youden"
# All model: bias to improve PPV (precision) => F0.5 threshold on OOF
THRESH_MODE_ALL = "f0.5"

# stronger training only for All
USE_STRONG_TRAINING_FOR_ALL = True
USE_CBFocal_FOR_ALL = True  # if you want, keep True. If still too SEN-heavy, set False.

# =========================================================
# 3) Reproducibility
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_seed(SEED)

# =========================================================
# 4) DATASET
# =========================================================
class GGODataGenerator(Dataset):
    def __init__(self, img_path, csv_path, target_size=(64, 64, 64)):
        self.img_path = img_path
        self.target_size = target_size
        self.df = pd.read_csv(csv_path)
        self.image_names = self.df['Name'].tolist()
        self.labels = self.df['Class'].to_numpy(dtype=np.int64)

        non_feature_columns = ['Name', 'Histopathology', 'Class']
        feature_columns = [c for c in self.df.columns if c not in non_feature_columns]
        self.all_radiomics_features = self.df[feature_columns].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]
        radiomics = self.all_radiomics_features[idx]
        label = self.labels[idx]

        roi_path = os.path.join(self.img_path, f'ROI_{name}.nii.gz')
        mask_path = os.path.join(self.img_path, f'Mask_{name}.nii.gz')

        roi_img = sitk.ReadImage(roi_path)
        mask_img = sitk.ReadImage(mask_path)

        roi = sitk.GetArrayFromImage(roi_img).transpose(2, 1, 0).astype(np.float32)
        roi = (roi - 128.0) / 128.0

        mask = sitk.GetArrayFromImage(mask_img).transpose(2, 1, 0).astype(np.float32)

        roi_t = torch.from_numpy(np.ascontiguousarray(roi)).unsqueeze(0).unsqueeze(0)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).unsqueeze(0)

        roi_rs = F.interpolate(roi_t, size=self.target_size, mode='trilinear', align_corners=False).squeeze(0)
        mask_rs = F.interpolate(mask_t, size=self.target_size, mode='nearest').squeeze(0)

        return roi_rs, mask_rs, radiomics, label

# =========================================================
# 5) Metrics
# =========================================================
def calculate_metrics(y_true, y_pred_class, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_pred_class = np.asarray(y_pred_class).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()

    acc = accuracy_score(y_true, y_pred_class)
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    f1 = f1_score(y_true, y_pred_class, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred_class)

    # Haldane-Anscombe correction for OR
    or_val = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))

    try:
        auc_val = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc_val = 0.5

    return {
        'Accuracy': float(acc),
        'Sensitivity': float(sen),
        'Specificity': float(spe),
        'Precision': float(ppv),
        'NPV': float(npv),
        'F1 score': float(f1),
        'MCC': float(mcc),
        'OR': float(or_val),
        'AUC': float(auc_val),
    }

# =========================================================
# 6) Threshold selection
# =========================================================
def find_best_threshold(y_true, y_prob, mode="youden"):
    """
    mode:
      - youden: maximize (TPR-FPR)
      - mcc / f1 / f0.5 / f2 / acc / precision
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    fpr, tpr, thr = roc_curve(y_true, y_prob)

    if mode == "youden":
        j = tpr - fpr
        k = int(np.argmax(j))
        return float(thr[k]), float(j[k])

    best_t, best_v = 0.5, -1e18

    def fbeta(y, pred, beta):
        prec = precision_score(y, pred, zero_division=0)
        rec = (np.sum((y == 1) & (pred == 1)) / max(np.sum(y == 1), 1))
        b2 = beta * beta
        denom = (b2 * prec + rec)
        return 0.0 if denom == 0 else (1 + b2) * prec * rec / denom

    for t in thr:
        pred = (y_prob >= t).astype(int)
        if mode == "acc":
            v = accuracy_score(y_true, pred)
        elif mode == "mcc":
            v = matthews_corrcoef(y_true, pred)
        elif mode == "f1":
            v = f1_score(y_true, pred, zero_division=0)
        elif mode == "f0.5":
            v = fbeta(y_true, pred, beta=0.5)  # bias precision/PPV
        elif mode == "f2":
            v = fbeta(y_true, pred, beta=2.0)  # bias sensitivity
        elif mode == "precision":
            v = precision_score(y_true, pred, zero_division=0)
        else:
            raise ValueError("Unknown threshold mode")

        if v > best_v:
            best_v = float(v)
            best_t = float(t)

    return best_t, best_v

# =========================================================
# 7) DeLong (CPU) - robust scalar cov
# =========================================================
def _compute_midrank(x):
    x = np.asarray(x)
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2

def _fast_delong(pred_sorted_T, m):
    m = int(m)
    n = pred_sorted_T.shape[1] - m
    k = pred_sorted_T.shape[0]
    if m <= 0 or n <= 0:
        return np.full((k,), np.nan), np.full((k, k), np.nan)

    pos = pred_sorted_T[:, :m]
    neg = pred_sorted_T[:, m:]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(pred_sorted_T[r, :])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    cov = np.atleast_2d(cov)
    return aucs, cov

def delong_auc_ci(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan, np.nan, np.nan

    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    m = int(y_sorted.sum())

    preds = y_score[order][None, :]
    aucs, cov = _fast_delong(preds, m)
    cov = np.atleast_2d(cov)

    auc_val = float(aucs[0])
    var = float(cov[0, 0]) if np.isfinite(cov[0, 0]) else np.nan
    se = math.sqrt(max(var, 1e-12)) if np.isfinite(var) else np.nan

    z = 1.959963984540054
    lo = max(0.0, auc_val - z * se) if np.isfinite(se) else np.nan
    hi = min(1.0, auc_val + z * se) if np.isfinite(se) else np.nan
    return auc_val, lo, hi, se

def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def delong_pvalue(y_true, pred_a, pred_b):
    y_true = np.asarray(y_true).astype(int)
    pred_a = np.asarray(pred_a).astype(float)
    pred_b = np.asarray(pred_b).astype(float)
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan

    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    m = int(y_sorted.sum())

    preds = np.vstack([pred_a, pred_b])[:, order]
    aucs, cov = _fast_delong(preds, m)
    cov = np.atleast_2d(cov)

    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if (not np.isfinite(var)) or var <= 0:
        return 1.0, 0.0
    z = diff / math.sqrt(var)
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return float(p), float(z)

# =========================================================
# 8) Losses (All only)
# =========================================================
class CBFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss (binary via 2-class logits)
    """
    def __init__(self, class_counts, beta=0.9999, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        counts = np.asarray(class_counts, dtype=np.float32)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / (effective_num + 1e-12)
        weights = weights / weights.sum() * 2.0
        self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits, targets):
        targets = targets.long()

        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth = self.label_smoothing
                true_dist = torch.zeros_like(logits).float()
                true_dist.fill_(smooth / (logits.size(1) - 1))
                true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - smooth)
        else:
            true_dist = None

        logp = F.log_softmax(logits, dim=1)
        p = torch.exp(logp)

        if true_dist is None:
            ce = F.nll_loss(logp, targets, weight=self.w, reduction='none')
            pt = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        else:
            ce = -(true_dist * logp).sum(dim=1)
            pt = (true_dist * p).sum(dim=1)

        focal = (1.0 - pt).pow(self.gamma)
        return (focal * ce).mean()

# =========================================================
# 9) Train / Eval
# =========================================================
try:
    from torch.cuda.amp import autocast as amp_autocast
    from torch.cuda.amp import GradScaler as AmpGradScaler
except Exception:
    amp_autocast = None
    AmpGradScaler = None

def train_one_epoch(model, loader, optimizer, criterion, scaler=None, clip_grad=1.0):
    model.train()
    total_loss = 0.0

    for data, mask, radiomics, target in loader:
        data = data.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        radiomics = radiomics.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None and amp_autocast is not None:
            with amp_autocast():
                out = model(data, radiomics, mask)
                loss = criterion(out, target)
            scaler.scale(loss).backward()
            if clip_grad is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(data, radiomics, mask)
            loss = criterion(out, target)
            loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)

@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    all_targets, all_probs, all_preds = [], [], []

    for data, mask, radiomics, target in loader:
        data = data.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        radiomics = radiomics.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)

        out = model(data, radiomics, mask)
        prob = F.softmax(out, dim=1)[:, 1]
        pred = torch.argmax(out, dim=1)

        all_targets.extend(target.detach().cpu().numpy().tolist())
        all_probs.extend(prob.detach().cpu().numpy().tolist())
        all_preds.extend(pred.detach().cpu().numpy().tolist())

    return np.array(all_targets), np.array(all_preds), np.array(all_probs)

# =========================================================
# 10) Visualization helpers
# =========================================================
def plot_cv_auc_boxplot(model_names, cv_results, out_path):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    data_auc = [cv_results[m]['val_aucs'] for m in model_names]
    ax.boxplot(data_auc, tick_labels=model_names, showmeans=True)
    ax.set_ylabel('Validation AUC')
    ax.set_title('5-fold Cross-Validation AUC Stability (Validation)')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)

def plot_cv_mean_roc_pm1sd(model_names, cv_results, colors, out_path):
    fig, ax = plt.subplots(figsize=(9, 7))
    fpr_grid = np.linspace(0.0, 1.0, 200)

    for mname, color in zip(model_names, colors):
        fprs = cv_results[mname]['fprs']
        tprs = cv_results[mname]['tprs']

        tprs_interp = []
        for fpr_arr, tpr_arr in zip(fprs, tprs):
            t = np.interp(fpr_grid, fpr_arr, tpr_arr)
            t[0] = 0.0
            tprs_interp.append(t)

        tprs_interp = np.vstack(tprs_interp)
        mean_tpr = tprs_interp.mean(axis=0)
        std_tpr  = tprs_interp.std(axis=0)

        lo = np.clip(mean_tpr - std_tpr, 0.0, 1.0)
        hi = np.clip(mean_tpr + std_tpr, 0.0, 1.0)

        mean_auc = float(np.mean(cv_results[mname]['val_aucs']))
        ax.plot(fpr_grid, mean_tpr, lw=3.2, label=f"{mname} (mean AUC={mean_auc:.3f})", color=color)
        ax.fill_between(fpr_grid, lo, hi, alpha=0.18, color=color)

    ax.plot([0, 1], [0, 1], 'k--', lw=2.0)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Mean ROC Curves with ±1 SD (Validation, 5-fold CV)')
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)

def plot_roc_with_delong(model_names, final_summary, colors, title, out_png, out_csv):
    """
    CI + p-values vs best are shown on the RIGHT side OUTSIDE the axes to avoid occlusion.
    Legend stays clean: only model + AUC.
    """

    # ---- AUC + CI ----
    auc_ci = {}
    for m in model_names:
        y = final_summary[m]['test_targets']
        p = final_summary[m]['test_probs']
        a, lo, hi, se = delong_auc_ci(y, p)
        auc_ci[m] = (a, lo, hi, se)

    # ---- Best model ----
    best_model = max(
        model_names,
        key=lambda mm: auc_ci[mm][0] if np.isfinite(auc_ci[mm][0]) else -1e9
    )
    y_best = final_summary[best_model]['test_targets']
    p_best = final_summary[best_model]['test_probs']

    # ---- p-values ----
    p_vs_best = {best_model: 1.0}
    for m in model_names:
        if m == best_model:
            continue
        pval, _ = delong_pvalue(y_best, p_best, final_summary[m]['test_probs'])
        p_vs_best[m] = pval

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(12.8, 8.2))

    rows = []
    for m, color in zip(model_names, colors):
        y = final_summary[m]['test_targets']
        p = final_summary[m]['test_probs']
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=3.2, color=color)

        a, lo, hi, se = auc_ci[m]
        ax.plot([], [], lw=3.2, color=color, label=f"{m} (AUC={a:.4f})")

        pval = 1.0 if m == best_model else p_vs_best[m]
        rows.append([m, a, lo, hi, se, pval])

    ax.plot([0, 1], [0, 1], 'k--', lw=2.0)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=True)

    # ---- Right-side OUTSIDE textbox ----
    def _p_to_star(p):
        if p is None or (isinstance(p, float) and (np.isnan(p) or np.isinf(p))):
            return ""
        if p < 1e-3:
            return "***"
        if p < 1e-2:
            return "**"
        if p < 5e-2:
            return "*"
        return "ns"

    # reserve right margin
    fig.subplots_adjust(right=0.66)

    lines = []
    lines.append("DeLong AUC (95% CI)\n& p-value vs Best\n")
    lines.append(f"Best model: {best_model}\n")
    header = f"{'Model':<18} {'AUC':>7}  {'95% CI':<19}  {'p vs Best':>10}  {'Sig':>4}"
    lines.append(header)
    lines.append("-" * len(header))

    for m in model_names:
        a, lo, hi, _ = auc_ci[m]
        ci_str = f"[{lo:.4f}, {hi:.4f}]" if (np.isfinite(lo) and np.isfinite(hi)) else "[nan, nan]"
        if m == best_model:
            pval = 1.0
            sig = "ref"
        else:
            pval = p_vs_best[m]
            sig = _p_to_star(pval)
        lines.append(f"{m:<18} {a:>7.4f}  {ci_str:<19}  {pval:>10.3g}  {sig:>4}")

    fig.text(
        0.68, 0.98, "\n".join(lines),
        va="top", ha="left",
        fontsize=13,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.95, edgecolor="0.7")
    )

    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(rows, columns=["Model", "AUC", "CI95_L", "CI95_U", "SE", "p_vs_best"]).to_csv(out_csv, index=False)

def plot_confusion_matrices(model_names, final_summary, colors, out_png, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, m in enumerate(model_names):
        ax = axes[i]
        y = final_summary[m]['test_targets']
        p = final_summary[m]['test_probs']
        thr = final_summary[m]['best_threshold']
        pred = (p >= thr).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])

        cmap = LinearSegmentedColormap.from_list('custom_map', ['#FFFFFF', colors[i]])
        ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.set_title(m, fontsize=16)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Not Grow', 'Grow'])
        ax.set_yticklabels(['Not Grow', 'Grow'])

        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=16)

        ax.set_xlabel('Predicted label')
        ax.set_ylabel('True label')

    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

def plot_radar(model_names, final_summary, colors, out_png, title):
    labels = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1 score']
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), subplot_kw=dict(polar=True))
    axes = axes.flatten()

    for i, m in enumerate(model_names):
        ax = axes[i]
        metrics = final_summary[m]['test_metrics']
        values = [metrics[k] for k in labels]
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        values += values[:1]

        ax.plot(angles, values, color=colors[i], lw=3.0)
        ax.fill(angles, values, color=colors[i], alpha=0.35)

        tick_labels = [f"{lab}\n({metrics[lab]:.2f})" for lab in labels]
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(tick_labels, size=12)
        ax.set_ylim(0, 1.0)
        ax.set_title(m, size=16, color=colors[i], y=1.10)

    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=600)
    plt.close(fig)

# =========================================================
# 11) MAIN
# =========================================================
if __name__ == '__main__':

    # ---------- logging ----------
    log_path = os.path.join(SAVE_DIR, 'train_val_test_log.txt')
    log_file = open(log_path, 'w', buffering=1)

    class Tee(object):
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
        def flush(self):
            for f in self.files:
                f.flush()

    sys.stdout = Tee(sys.stdout, log_file)
    print(f"Logging to {log_path}\n")
    print(f"Device: {DEVICE}\n")

    # ---------- data ----------
    train_full_dataset = GGODataGenerator(TRAIN_IMG_PATH, TRAIN_CSV_PATH, XYZ_DOWN_SCALE)
    int_test_dataset = GGODataGenerator(TEST_INT_IMG_PATH, TEST_INT_CSV_PATH, XYZ_DOWN_SCALE)
    ext_test_dataset = GGODataGenerator(TEST_EXT_IMG_PATH, TEST_EXT_CSV_PATH, XYZ_DOWN_SCALE)

    int_test_loader = DataLoader(int_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    ext_test_loader = DataLoader(ext_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    metrics_order = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision',
                     'NPV', 'F1 score', 'MCC', 'OR', 'AUC']

    # tables
    train_mean_table = pd.DataFrame(index=metrics_order)
    train_std_table = pd.DataFrame(index=metrics_order)
    val_mean_table = pd.DataFrame(index=metrics_order)
    val_std_table = pd.DataFrame(index=metrics_order)

    int_test_table = pd.DataFrame(index=metrics_order)
    ext_test_table = pd.DataFrame(index=metrics_order)

    summary_rows = []
    cv_results = {}
    final_summary_internal = {}
    final_summary_external = {}

    weights_root = os.path.join(SAVE_DIR, 'weights_bestfold_only')
    os.makedirs(weights_root, exist_ok=True)

    metrics_dir = os.path.join(SAVE_DIR, 'metrics_tables')
    os.makedirs(metrics_dir, exist_ok=True)

    vis_dir = os.path.join(SAVE_DIR, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    kfold = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # =========================
    # Train each model
    # =========================
    for model_name, model_class in MODELS_TO_RUN.items():
        print(f"\n{'='*30}\nProcessing Model: {model_name}\n{'='*30}")

        fold_train_metrics_list = []
        fold_val_metrics_list = []

        cv_val_aucs = []
        cv_val_fprs = []
        cv_val_tprs = []

        oof_val_targets = []
        oof_val_probs = []

        # per-fold test probs (for ensemble) -> stored on CPU only
        fold_probs_int = []
        fold_probs_ext = []
        y_int_ref = None
        y_ext_ref = None

        # keep best fold state only
        best_fold_auc = -1.0
        best_fold_idx = -1
        best_fold_state = None

        for fold, (train_ids, val_ids) in enumerate(
            kfold.split(np.zeros(len(train_full_dataset)), train_full_dataset.labels)
        ):
            print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")

            train_subset = Subset(train_full_dataset, train_ids)
            val_subset = Subset(train_full_dataset, val_ids)

            train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
            val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

            # class weights from fold
            y_fold = train_full_dataset.labels[train_ids]
            num_pos = int(np.sum(y_fold == 1))
            num_neg = int(np.sum(y_fold == 0))
            num_total = len(y_fold)
            w_neg = num_total / (2.0 * max(num_neg, 1))
            w_pos = num_total / (2.0 * max(num_pos, 1))
            class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=DEVICE)
            print(f"Fold {fold+1} class weights: neg={w_neg:.3f}, pos={w_pos:.3f}")

            # model
            model = model_class().to(DEVICE)

            is_all = (model_name == "ClassifyNet_All") and USE_STRONG_TRAINING_FOR_ALL

            # optimizer/loss
            if is_all:
                optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
                warmup_epochs = 5

                def set_warmup_lr(ep):
                    if ep <= warmup_epochs:
                        lr = 1e-6 + (LEARNING_RATE - 1e-6) * (ep / warmup_epochs)
                        for pg in optimizer.param_groups:
                            pg['lr'] = lr

                if USE_CBFocal_FOR_ALL:
                    criterion = CBFocalLoss(
                        class_counts=[num_neg, num_pos],
                        beta=0.9999,
                        gamma=2.0,
                        label_smoothing=0.05
                    ).to(DEVICE)
                else:
                    criterion = nn.CrossEntropyLoss(weight=class_weights).to(DEVICE)

                scaler = AmpGradScaler() if (DEVICE == "cuda" and AmpGradScaler is not None) else None
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
                scheduler = None
                criterion = nn.CrossEntropyLoss(weight=class_weights).to(DEVICE)
                scaler = None

            # early stopping
            best_state = None
            best_val_auc = -1.0
            patience_cnt = 0

            for epoch in range(1, EPOCHS + 1):
                if is_all:
                    set_warmup_lr(epoch)

                loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler=scaler, clip_grad=1.0)

                # val
                val_t, val_pred, val_p = evaluate_model(model, val_loader)
                val_metrics = calculate_metrics(val_t, val_pred, val_p)
                this_auc = val_metrics['AUC']

                print(f"Epoch {epoch:03d} | loss={loss:.4f} | VAL AUC={this_auc:.4f}")

                if this_auc > best_val_auc + 1e-4:
                    best_val_auc = this_auc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_cnt = 0
                else:
                    patience_cnt += 1

                if scheduler is not None:
                    scheduler.step()

                if patience_cnt >= PATIENCE:
                    print(f"Early stopping at epoch {epoch}")
                    break

            # load best fold weights
            if best_state is not None:
                model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

            # compute train/val metrics with best model
            tr_t, tr_pred, tr_p = evaluate_model(model, train_loader)
            va_t, va_pred, va_p = evaluate_model(model, val_loader)

            tr_metrics = calculate_metrics(tr_t, tr_pred, tr_p)
            va_metrics = calculate_metrics(va_t, va_pred, va_p)

            fold_train_metrics_list.append(tr_metrics)
            fold_val_metrics_list.append(va_metrics)

            # OOF store
            oof_val_targets.extend(va_t.tolist())
            oof_val_probs.extend(va_p.tolist())

            # CV ROC store
            cv_val_aucs.append(va_metrics['AUC'])
            fprv, tprv, _ = roc_curve(va_t, va_p)
            cv_val_fprs.append(fprv)
            cv_val_tprs.append(tprv)

            # internal/external probs for ensemble (fold-by-fold)
            y_int, _, p_int = evaluate_model(model, int_test_loader)
            y_ext, _, p_ext = evaluate_model(model, ext_test_loader)
            if y_int_ref is None:
                y_int_ref = y_int.copy()
            if y_ext_ref is None:
                y_ext_ref = y_ext.copy()
            fold_probs_int.append(p_int.astype(np.float32))
            fold_probs_ext.append(p_ext.astype(np.float32))

            # update best fold for saving
            if best_val_auc > best_fold_auc:
                best_fold_auc = best_val_auc
                best_fold_idx = fold + 1
                best_fold_state = best_state  # cpu dict

            print(f"Fold {fold+1} TRAIN AUC={tr_metrics['AUC']:.4f} ACC={tr_metrics['Accuracy']:.4f}")
            print(f"Fold {fold+1} VAL   AUC={va_metrics['AUC']:.4f} ACC={va_metrics['Accuracy']:.4f}")

            # --------- FREE MEMORY (critical) ---------
            del model, optimizer, criterion, train_loader, val_loader, train_subset, val_subset
            if scheduler is not None:
                del scheduler
            if scaler is not None:
                del scaler
            torch.cuda.empty_cache()
            gc.collect()

        # =========================
        # per-fold csv
        # =========================
        df_train = pd.DataFrame(fold_train_metrics_list)
        df_val = pd.DataFrame(fold_val_metrics_list)
        df_train.to_csv(os.path.join(metrics_dir, f'{model_name}_train_metrics_per_fold.csv'), index=False)
        df_val.to_csv(os.path.join(metrics_dir, f'{model_name}_val_metrics_per_fold.csv'), index=False)

        # mean/std
        mean_train, std_train = df_train.mean(), df_train.std()
        mean_val, std_val = df_val.mean(), df_val.std()

        # choose threshold from OOF
        oof_val_targets = np.asarray(oof_val_targets, dtype=int)
        oof_val_probs = np.asarray(oof_val_probs, dtype=float)

        thr_mode = THRESH_MODE_ALL if model_name == "ClassifyNet_All" else THRESH_MODE_BASELINE
        best_thr, best_thr_score = find_best_threshold(oof_val_targets, oof_val_probs, mode=thr_mode)
        print(f"\nOptimal threshold for {model_name} ({thr_mode}): {best_thr:.4f} (score={best_thr_score:.4f})")

        # ensemble internal/external
        fold_probs_int = np.stack(fold_probs_int, axis=0)  # (K,N)
        fold_probs_ext = np.stack(fold_probs_ext, axis=0)

        p_int_ens = np.mean(fold_probs_int, axis=0)
        p_ext_ens = np.mean(fold_probs_ext, axis=0)

        pred_int = (p_int_ens >= best_thr).astype(int)
        pred_ext = (p_ext_ens >= best_thr).astype(int)

        met_int = calculate_metrics(y_int_ref, pred_int, p_int_ens)
        met_ext = calculate_metrics(y_ext_ref, pred_ext, p_ext_ens)

        # store tables
        train_mean_table[model_name] = [mean_train[m] for m in metrics_order]
        train_std_table[model_name] = [std_train[m] for m in metrics_order]
        val_mean_table[model_name] = [mean_val[m] for m in metrics_order]
        val_std_table[model_name] = [std_val[m] for m in metrics_order]
        int_test_table[model_name] = [met_int[m] for m in metrics_order]
        ext_test_table[model_name] = [met_ext[m] for m in metrics_order]

        # summary rows
        def fmt_ms(m, s): return f"{m:.4f}±{s:.4f}"

        best_fold_row_train = df_train.iloc[int(df_val['AUC'].idxmax())]

        row_train = {'Model': model_name, 'Dataset': 'Train'}
        row_val = {'Model': model_name, 'Dataset': 'Validate'}
        row_ti = {'Model': model_name, 'Dataset': 'Test-internal'}
        row_te = {'Model': model_name, 'Dataset': 'Test-external'}

        for m in metrics_order:
            row_train[m] = f"{best_fold_row_train[m]:.4f}"
            row_val[m] = fmt_ms(mean_val[m], std_val[m])
            row_ti[m] = f"{met_int[m]:.4f}"
            row_te[m] = f"{met_ext[m]:.4f}"

        summary_rows.extend([row_train, row_val, row_ti, row_te])

        # cv results store
        cv_results[model_name] = {
            'val_aucs': np.array(cv_val_aucs, dtype=float),
            'fprs': cv_val_fprs,
            'tprs': cv_val_tprs
        }

        # for visualization (internal/external)
        final_summary_internal[model_name] = {
            'test_targets': y_int_ref,
            'test_probs': p_int_ens,
            'best_threshold': best_thr,
            'test_metrics': met_int
        }
        final_summary_external[model_name] = {
            'test_targets': y_ext_ref,
            'test_probs': p_ext_ens,
            'best_threshold': best_thr,
            'test_metrics': met_ext
        }

        # save best fold weights only (1 file/model)
        if best_fold_state is not None:
            save_path = os.path.join(
                weights_root,
                f"{model_name}_bestFold{best_fold_idx}_VALAUC{best_fold_auc:.4f}.pth"
            )
            torch.save(best_fold_state, save_path)
            print(f"\nSaved ONLY best-fold weights for {model_name} to: {save_path}")

        print(f"\n--- INTERNAL Test ({model_name}) ---")
        for k in metrics_order:
            print(f"{k:<12}: {met_int[k]:.4f}")
        print(f"\n--- EXTERNAL Test ({model_name}) ---")
        for k in metrics_order:
            print(f"{k:<12}: {met_ext[k]:.4f}")

        # free CPU arrays a bit
        del fold_probs_int, fold_probs_ext
        gc.collect()

    # =========================
    # Save metric tables
    # =========================
    train_mean_table.to_csv(os.path.join(metrics_dir, 'train_metrics_mean_4Models.csv'))
    train_std_table.to_csv(os.path.join(metrics_dir, 'train_metrics_std_4Models.csv'))
    val_mean_table.to_csv(os.path.join(metrics_dir, 'val_metrics_mean_4Models.csv'))
    val_std_table.to_csv(os.path.join(metrics_dir, 'val_metrics_std_4Models.csv'))
    int_test_table.to_csv(os.path.join(metrics_dir, 'test_metrics_internal_4Models.csv'))
    ext_test_table.to_csv(os.path.join(metrics_dir, 'test_metrics_external_4Models.csv'))

    summary_df = pd.DataFrame(summary_rows)
    summary_cols = ['Model', 'Dataset'] + metrics_order
    summary_df = summary_df[summary_cols]
    summary_df.to_csv(os.path.join(metrics_dir, 'summary_table_train_val_internal_external.csv'), index=False)

    print("\nSaved metric tables to:", metrics_dir)

    # =========================
    # Visualizations
    # =========================
    model_names = list(MODELS_TO_RUN.keys())
    colors = COLORS[:len(model_names)]

    cv_dir = os.path.join(vis_dir, 'cross_validation')
    os.makedirs(cv_dir, exist_ok=True)

    plot_cv_auc_boxplot(model_names, cv_results, os.path.join(cv_dir, 'cv_val_auc_boxplot.png'))
    plot_cv_mean_roc_pm1sd(model_names, cv_results, colors, os.path.join(cv_dir, 'cv_val_mean_roc_pm1sd.png'))

    # INTERNAL ROC + DeLong (RIGHT outside)
    plot_roc_with_delong(
        model_names, final_summary_internal, colors,
        title='ROC Curve on INTERNAL Test Set (AUC 95%CI + DeLong vs Best)',
        out_png=os.path.join(vis_dir, 'roc_internal_with_delong.png'),
        out_csv=os.path.join(vis_dir, 'delong_internal_results.csv')
    )

    # EXTERNAL ROC + DeLong (RIGHT outside)
    plot_roc_with_delong(
        model_names, final_summary_external, colors,
        title='ROC Curve on EXTERNAL Test Set (AUC 95%CI + DeLong vs Best)',
        out_png=os.path.join(vis_dir, 'roc_external_with_delong.png'),
        out_csv=os.path.join(vis_dir, 'delong_external_results.csv')
    )

    # Confusion matrices
    plot_confusion_matrices(
        model_names, final_summary_internal, colors,
        out_png=os.path.join(vis_dir, 'confusion_matrices_internal.png'),
        title='Confusion Matrices (Internal Test)'
    )
    plot_confusion_matrices(
        model_names, final_summary_external, colors,
        out_png=os.path.join(vis_dir, 'confusion_matrices_external.png'),
        title='Confusion Matrices (External Test)'
    )

    # Radar
    plot_radar(
        model_names, final_summary_internal, colors,
        out_png=os.path.join(vis_dir, 'radar_internal.png'),
        title='Radar Plot (Internal Test)'
    )
    plot_radar(
        model_names, final_summary_external, colors,
        out_png=os.path.join(vis_dir, 'radar_external.png'),
        title='Radar Plot (External Test)'
    )

    print("\nAll done. Visualizations saved to:", vis_dir)
    log_file.close()
