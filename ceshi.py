# -*- coding: utf-8 -*-
"""
Test only script (no training):
- Load best weights for each fold and each model.
- Ensemble the 5 folds (mean probs) to evaluate on:
    * Internal test set
    * External test set
- Use a fixed threshold (default 0.5) to get class predictions.
- Save two metric tables:
    * test_metrics_internal_4Models_bs4.csv
    * test_metrics_external_4Models_bs4.csv

Modifications:
- Adds TP, TN, FP, FN to the saved metric tables.
- Prints and saves per-fold metrics.
- Keeps the 5-fold mean ensemble metrics.
- NEW: Save ensemble probabilities and draw ROC curves for
       internal / external test sets (colors match confusion matrices).
"""

import os
import sys
import numpy as np
import pandas as pd
import SimpleITK as sitk

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_curve,
    roc_auc_score,
    accuracy_score
)

# ==== NEW: for ROC plotting ====
import matplotlib
matplotlib.use("Agg")          # 后端设为 Agg，方便服务器无界面环境
import matplotlib.pyplot as plt

# ===================================================================
# 1. IMPORT YOUR NETWORKS
# ===================================================================
from net_classify import ClassifyNet, ClassifyNet_O, ClassifyNet_M, ClassifyNet_R

# ===================================================================
# 2. CONFIGURATION
# ===================================================================

N_FOLDS = 5
BATCH_SIZE = 4
XYZ_DOWN_SCALE = (64, 64, 64)

WEIGHTS_ROOT = r'/media/DataA/wuyx/DL_Radiomics_Fusion-master/DL_4Models_5fold_InternalExternal_bs4/weights/'

TEST_INT_IMG_PATH = r'/media/DataA/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIst'
TEST_INT_CSV_PATH = r'testing_internal_52_157.csv'

TEST_EXT_IMG_PATH = r'/media/DataA/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIst'
TEST_EXT_CSV_PATH = r'testing_external_rest.csv'

SAVE_DIR = './DL_4Models_TestOnly_InternalExternal'
os.makedirs(SAVE_DIR, exist_ok=True)

MODELS_TO_RUN = {
    "ClassifyNet_O": ClassifyNet_O,
    "ClassifyNet_M": ClassifyNet_M,
    "ClassifyNet_R": ClassifyNet_R,
    "ClassifyNet_All": ClassifyNet
}

DEFAULT_THRESHOLD = 0.5

# ==== NEW: 颜色和混淆矩阵对应 ====
MODEL_COLORS = {
    "ClassifyNet_O": "#F4A582",   # 柔和橙色
    "ClassifyNet_M": "#80CDC1",   # 青绿色
    "ClassifyNet_R": "#998EC3",   # 淡紫色
    "ClassifyNet_All": "#8DA0CB"  # 蓝灰色
}

# ===================================================================
# 3. DATASET
# ===================================================================
class GGODataGenerator(Dataset):
    def __init__(self, img_path, csv_path, target_size=(64, 64, 64)):
        self.img_path = img_path
        self.target_size = target_size
        self.df = pd.read_csv(csv_path)
        self.image_names = self.df['Name'].tolist()
        self.labels = self.df['Class'].to_numpy(dtype=np.int64)

        non_feature_columns = ['Name', 'Histopathology', 'Class']
        feature_columns = [col for col in self.df.columns if col not in non_feature_columns]
        self.all_radiomics_features = self.df[feature_columns].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        radiomics_features = self.all_radiomics_features[idx]
        label = self.labels[idx]

        roi_path = os.path.join(self.img_path, 'ROI_' + str(image_name) + '.nii.gz')
        mask_path = os.path.join(self.img_path, 'Mask_' + str(image_name) + '.nii.gz')

        try:
            roi_img = sitk.ReadImage(roi_path)
            mask_img = sitk.ReadImage(mask_path)
        except RuntimeError as e:
            print(f"\nERROR reading file for sample: {image_name} in path: {self.img_path}")
            raise e

        roi_array = sitk.GetArrayFromImage(roi_img).transpose(2, 1, 0)
        roi_array = (roi_array.astype(np.float32) - 128) / 128
        mask_array = sitk.GetArrayFromImage(mask_img).transpose(2, 1, 0)
        mask_array = mask_array.astype(np.float32)

        roi_tensor = torch.from_numpy(np.ascontiguousarray(roi_array)).unsqueeze(0).unsqueeze(0)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_array)).unsqueeze(0).unsqueeze(0)

        roi_resized = F.interpolate(
            roi_tensor, size=self.target_size, mode='trilinear', align_corners=False
        ).squeeze(0)
        mask_resized = F.interpolate(
            mask_tensor, size=self.target_size, mode='nearest'
        ).squeeze(0)

        return roi_resized, mask_resized, radiomics_features, label

# ===================================================================
# 4. HELPER FUNCTIONS
# ===================================================================
def calculate_metrics(y_true, y_pred_class, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class).ravel()

    accuracy = accuracy_score(y_true, y_pred_class)
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    f1 = f1_score(y_true, y_pred_class, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred_class)

    or_val = (tp * tn) / (fp * fn) if (fp * fn) > 0 else float('inf')

    try:
        auc_val = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc_val = 0.5

    return {
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'Accuracy': accuracy,
        'Sensitivity': sen,
        'Specificity': spe,
        'Precision': ppv,
        'NPV': npv,
        'F1 score': f1,
        'MCC': mcc,
        'OR': or_val,
        'AUC': auc_val
    }

def evaluate_model(model, loader):
    model.eval()
    all_targets, all_probs = [], []
    with torch.no_grad():
        for data, mask, radiomics, target in loader:
            data, mask, radiomics, target = data.cuda(), mask.cuda(), radiomics.cuda(), target.cuda()
            output = model(data, radiomics, mask)
            probs = F.softmax(output, dim=1)[:, 1]
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_targets), np.array(all_probs)

# ===================================================================
# 5. MAIN
# ===================================================================
if __name__ == '__main__':

    log_path = os.path.join(SAVE_DIR, 'test_log.txt')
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

    int_test_dataset = GGODataGenerator(TEST_INT_IMG_PATH, TEST_INT_CSV_PATH, target_size=XYZ_DOWN_SCALE)
    ext_test_dataset = GGODataGenerator(TEST_EXT_IMG_PATH, TEST_EXT_CSV_PATH, target_size=XYZ_DOWN_SCALE)

    int_test_loader = DataLoader(int_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ext_test_loader = DataLoader(ext_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    metrics_order = ['TP', 'TN', 'FP', 'FN',
                     'Accuracy', 'Sensitivity', 'Specificity', 'Precision',
                     'NPV', 'F1 score', 'MCC', 'OR', 'AUC']

    int_test_table = pd.DataFrame(index=metrics_order)
    ext_test_table = pd.DataFrame(index=metrics_order)

    # ==== NEW: 用于存储 ROC 所需的概率 ====
    roc_int_probs = {}   # {model_name: ensemble_probs_internal}
    roc_ext_probs = {}   # {model_name: ensemble_probs_external}
    int_targets = None   # 真实标签（internal）
    ext_targets = None   # 真实标签（external）

    # ==============================
    # 模型循环
    # ==============================
    for model_name, model_class in MODELS_TO_RUN.items():
        print(f"\n{'=' * 30}\nTesting Model: {model_name}\n{'=' * 30}")

        all_int_probs_folds = []
        all_ext_probs_folds = []

        # 存每折指标
        int_fold_metrics_list = []
        ext_fold_metrics_list = []

        for fold in range(1, N_FOLDS + 1):
            weight_path = os.path.join(
                WEIGHTS_ROOT,
                model_name,
                f'{model_name}_fold{fold}_best.pth'
            )
            if not os.path.isfile(weight_path):
                raise FileNotFoundError(f"Weight file not found: {weight_path}")

            print(f"\nLoading weights: {weight_path}")
            state_dict = torch.load(weight_path, map_location='cpu')
            model = model_class()
            model.load_state_dict(state_dict)
            model = model.cuda()

            # internal
            int_targets_tmp, int_probs_tmp = evaluate_model(model, int_test_loader)
            all_int_probs_folds.append(int_probs_tmp)

            # external
            ext_targets_tmp, ext_probs_tmp = evaluate_model(model, ext_test_loader)
            all_ext_probs_folds.append(ext_probs_tmp)

            # 只在第一次循环时记录真实标签（所有模型/折都一样）
            if int_targets is None:
                int_targets = int_targets_tmp.copy()
            if ext_targets is None:
                ext_targets = ext_targets_tmp.copy()

            # ----------------- 每折指标 -----------------
            int_fold_preds = (int_probs_tmp >= DEFAULT_THRESHOLD).astype(int)
            ext_fold_preds = (ext_probs_tmp >= DEFAULT_THRESHOLD).astype(int)

            int_fold_metrics = calculate_metrics(int_targets_tmp, int_fold_preds, int_probs_tmp)
            ext_fold_metrics = calculate_metrics(ext_targets_tmp, ext_fold_preds, ext_probs_tmp)

            print(f"\n--- INTERNAL metrics for {model_name} fold {fold} ---")
            for k, v in int_fold_metrics.items():
                if isinstance(v, float):
                    print(f"{k:<20}: {v:.4f}")
                else:
                    print(f"{k:<20}: {v}")

            print(f"\n--- EXTERNAL metrics for {model_name} fold {fold} ---")
            for k, v in ext_fold_metrics.items():
                if isinstance(v, float):
                    print(f"{k:<20}: {v:.4f}")
                else:
                    print(f"{k:<20}: {v}")

            int_fold_metrics_list.append(int_fold_metrics)
            ext_fold_metrics_list.append(ext_fold_metrics)

            # 写入每折指标到表格
            int_test_table[f'{model_name}_fold{fold}'] = [int_fold_metrics[m] for m in metrics_order]
            ext_test_table[f'{model_name}_fold{fold}'] = [ext_fold_metrics[m] for m in metrics_order]

        # ----------------- 五折平均指标 -----------------
        all_int_probs_folds = np.stack(all_int_probs_folds, axis=0)
        all_ext_probs_folds = np.stack(all_ext_probs_folds, axis=0)

        int_final_probs = np.mean(all_int_probs_folds, axis=0)
        ext_final_probs = np.mean(all_ext_probs_folds, axis=0)

        int_final_preds = (int_final_probs >= DEFAULT_THRESHOLD).astype(int)
        ext_final_preds = (ext_final_probs >= DEFAULT_THRESHOLD).astype(int)

        int_metrics_mean = calculate_metrics(int_targets, int_final_preds, int_final_probs)
        ext_metrics_mean = calculate_metrics(ext_targets, ext_final_preds, ext_final_probs)

        print(f"\n=== INTERNAL mean metrics for {model_name} (5-fold ensemble) ===")
        for k, v in int_metrics_mean.items():
            if isinstance(v, float):
                print(f"{k:<20}: {v:.4f}")
            else:
                print(f"{k:<20}: {v}")

        print(f"\n=== EXTERNAL mean metrics for {model_name} (5-fold ensemble) ===")
        for k, v in ext_metrics_mean.items():
            if isinstance(v, float):
                print(f"{k:<20}: {v:.4f}")
            else:
                print(f"{k:<20}: {v}")

        # 写入平均指标
        int_test_table[f'{model_name}_mean'] = [int_metrics_mean[m] for m in metrics_order]
        ext_test_table[f'{model_name}_mean'] = [ext_metrics_mean[m] for m in metrics_order]

        # ==== NEW: 保存 ensemble 概率用于画 ROC ====
        roc_int_probs[model_name] = int_final_probs
        roc_ext_probs[model_name] = ext_final_probs

    # ==============================
    # 保存 CSV
    # ==============================
    metrics_dir = os.path.join(SAVE_DIR, 'metrics_tables')
    os.makedirs(metrics_dir, exist_ok=True)

    int_csv_path = os.path.join(metrics_dir, 'test_metrics_internal_4Models_bs4.csv')
    ext_csv_path = os.path.join(metrics_dir, 'test_metrics_external_4Models_bs4.csv')

    int_test_table.to_csv(int_csv_path)
    ext_test_table.to_csv(ext_csv_path)

    print(f"\nInternal test metrics table saved to: {int_csv_path}")
    print(f"External test metrics table saved to: {ext_csv_path}")

    # ==============================
    # 生成 ROC 曲线（统一格式，保证显示图例）
    # ==============================
    print("\nDrawing ROC curves...")

    # 一次性设置图像的字体大小（可按需要微调）
    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "legend.fontsize": 12
    })

    # ---------- Internal ROC ----------
    fig_int, ax_int = plt.subplots(figsize=(10, 8))
    for model_name in MODELS_TO_RUN.keys():
        probs = roc_int_probs[model_name]
        fpr, tpr, _ = roc_curve(int_targets, probs)
        auc_val = roc_auc_score(int_targets, probs)
        color = MODEL_COLORS.get(model_name, None)

        ax_int.plot(
            fpr,
            tpr,
            lw=2,
            label=f"{model_name} (AUC = {auc_val:.3f})",
            color=color,
        )

    # 对角线
    ax_int.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    ax_int.set_xlim([0.0, 1.0])
    ax_int.set_ylim([0.0, 1.05])
    ax_int.set_xlabel('False Positive Rate')
    ax_int.set_ylabel('True Positive Rate')
    ax_int.set_title('ROC Curve on Internal Test Set (DL models)')

    # 带白色背景的图例，放在右下角
    leg_int = ax_int.legend(loc="lower right", frameon=True)
    leg_int.get_frame().set_alpha(0.9)
    leg_int.get_frame().set_edgecolor("0.8")

    ax_int.grid(alpha=0.3)

    # rect 留一点底部空间防止 legend 被裁掉
    fig_int.tight_layout(rect=[0, 0.02, 1, 1])
    roc_int_path = os.path.join(SAVE_DIR, "ROC_internal_4Models.png")
    fig_int.savefig(roc_int_path, dpi=300)
    plt.close(fig_int)
    print(f"Internal ROC figure saved to: {roc_int_path}")

    # ---------- External ROC ----------
    fig_ext, ax_ext = plt.subplots(figsize=(10, 8))
    for model_name in MODELS_TO_RUN.keys():
        probs = roc_ext_probs[model_name]
        fpr, tpr, _ = roc_curve(ext_targets, probs)
        auc_val = roc_auc_score(ext_targets, probs)
        color = MODEL_COLORS.get(model_name, None)

        ax_ext.plot(
            fpr,
            tpr,
            lw=2,
            label=f"{model_name} (AUC = {auc_val:.3f})",
            color=color,
        )

    ax_ext.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax_ext.set_xlim([0.0, 1.0])
    ax_ext.set_ylim([0.0, 1.05])
    ax_ext.set_xlabel('False Positive Rate')
    ax_ext.set_ylabel('True Positive Rate')
    ax_ext.set_title('ROC Curve on External Test Set (DL models)')

    leg_ext = ax_ext.legend(loc="lower right", frameon=True)
    leg_ext.get_frame().set_alpha(0.9)
    leg_ext.get_frame().set_edgecolor("0.8")

    ax_ext.grid(alpha=0.3)

    fig_ext.tight_layout(rect=[0, 0.02, 1, 1])
    roc_ext_path = os.path.join(SAVE_DIR, "ROC_external_4Models.png")
    fig_ext.savefig(roc_ext_path, dpi=300)
    plt.close(fig_ext)
    print(f"External ROC figure saved to: {roc_ext_path}")

    print("\nTesting finished successfully.")
    log_file.close()

    
