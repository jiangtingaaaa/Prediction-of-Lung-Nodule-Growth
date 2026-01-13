

import os
import sys
import numpy as np
import pandas as pd
import SimpleITK as sitk

import matplotlib
matplotlib.use('Agg')  # 防止弹窗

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
    accuracy_score
)

# ===================================================================
# 1. IMPORT YOUR NETWORKS
# ===================================================================
from net_classify import ClassifyNet, ClassifyNet_O, ClassifyNet_M, ClassifyNet_R

# ===================================================================
# 2. CONFIGURATION
# ===================================================================
TRAIN_IMG_PATH = r'/media/data/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIs'
TRAIN_CSV_PATH = r'testing_Radiomics_Feature3.csv'
TEST_IMG_PATH = r'/media/data/wuyx/DL_Radiomics_Fusion-master/grow_data/ROIst'
TEST_CSV_PATH = r'testing_Radiomics_Feature4.csv'

SAVE_DIR = './DL_4Models_5fold_bestFoldPatients_bs4'
os.makedirs(SAVE_DIR, exist_ok=True)

# Training Hyperparameters
N_FOLDS = 5
EPOCHS = 40          # 最大 epoch（early stopping 会提前停）
PATIENCE = 8         # 验证 AUC 连续 PATIENCE 轮不提升就早停
BATCH_SIZE = 4
LEARNING_RATE = 0.001
XYZ_DOWN_SCALE = (64, 64, 64)

# 4 个模型
MODELS_TO_RUN = {
    "ClassifyNet_O": ClassifyNet_O,
    "ClassifyNet_M": ClassifyNet_M,
    "ClassifyNet_R": ClassifyNet_R,
    "ClassifyNet_All": ClassifyNet   # 融合网络
}

# ===================================================================
# 3. DATASET CLASS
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
    """
    计算 ACC、SEN、SPE、PPV、NPV、F1、MCC、OR、AUC
    """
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


def train_epoch(model, loader, optimizer, criterion, epoch_num, total_epochs):
    """
    单个 epoch 训练
    """
    model.train()
    total_len = len(loader)
    for i, (data, mask, radiomics, target) in enumerate(loader):
        print(f"\rEpoch {epoch_num}/{total_epochs} - Training Batch {i + 1}/{total_len}", end="")
        data, mask, radiomics, target = data.cuda(), mask.cuda(), radiomics.cuda(), target.cuda()
        optimizer.zero_grad()
        output = model(data, radiomics, mask)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    print()  # 换行


def evaluate_model(model, loader):
    """
    前向推理：返回标签、类别预测、正类概率
    """
    model.eval()
    all_targets, all_probs, all_preds = [], [], []
    with torch.no_grad():
        for data, mask, radiomics, target in loader:
            data, mask, radiomics, target = data.cuda(), mask.cuda(), radiomics.cuda(), target.cuda()
            output = model(data, radiomics, mask)
            probs = F.softmax(output, dim=1)[:, 1]
            _, predicted = torch.max(output.data, 1)
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
    return np.array(all_targets), np.array(all_preds), np.array(all_probs)


# ===================================================================
# 5. MAIN SCRIPT
# ===================================================================
if __name__ == '__main__':

    # --------- 日志：所有 print 同步写入 log 文件 ---------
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

    # --------- 数据加载 ---------
    train_full_dataset = GGODataGenerator(
        img_path=TRAIN_IMG_PATH, csv_path=TRAIN_CSV_PATH, target_size=XYZ_DOWN_SCALE
    )
    test_dataset = GGODataGenerator(
        img_path=TEST_IMG_PATH, csv_path=TEST_CSV_PATH, target_size=XYZ_DOWN_SCALE
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 完整训练 DataFrame，用于根据索引导出患者列表
    train_df_full = train_full_dataset.df.reset_index(drop=True)

    metrics_order = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision',
                     'NPV', 'F1 score', 'MCC', 'OR', 'AUC']

    # 保存 mean / std / test 指标
    train_mean_table = pd.DataFrame(index=metrics_order)
    train_std_table = pd.DataFrame(index=metrics_order)
    val_mean_table = pd.DataFrame(index=metrics_order)
    val_std_table = pd.DataFrame(index=metrics_order)
    test_table = pd.DataFrame(index=metrics_order)

    # 新增：每个模型在“验证 AUC 最佳折”上的 train / val 指标
    best_train_table = pd.DataFrame(index=metrics_order)
    best_val_table   = pd.DataFrame(index=metrics_order)

    # 为论文 summary 表准备（Train / Validate / Test 三行）
    summary_rows = []

    # 保存最佳折患者列表的目录
    best_split_dir = os.path.join(SAVE_DIR, 'best_fold_patients')
    os.makedirs(best_split_dir, exist_ok=True)

    for model_name, model_class in MODELS_TO_RUN.items():
        print(f"\n{'=' * 30}\nProcessing Model: {model_name}\n{'=' * 30}")

        print(f"\n--- Running {N_FOLDS}-Fold Cross-Validation on TRAINING data ---")
        kfold = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

        fold_train_metrics_list = []
        fold_val_metrics_list = []

        models_for_ensemble = []  # 存所有折模型
        oof_val_targets = []      # 全部折的 val 标签
        oof_val_probs = []        # 全部折的 val 概率

        # 记录每折的索引，用于导出最佳折患者列表
        fold_train_indices = []
        fold_val_indices   = []

        for fold, (train_ids, val_ids) in enumerate(
                kfold.split(np.zeros(len(train_full_dataset)), train_full_dataset.labels)):

            print(f"\n--- Fold {fold + 1}/{N_FOLDS} ---")

            # 记录索引
            fold_train_indices.append(train_ids)
            fold_val_indices.append(val_ids)

            train_subset = Subset(train_full_dataset, train_ids)
            val_subset = Subset(train_full_dataset, val_ids)

            train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE,
                                      shuffle=True, num_workers=0)
            val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE,
                                    shuffle=False, num_workers=0)

            # ========= 1) 类别权重 =========
            train_labels_fold = train_full_dataset.labels[train_ids]
            num_pos = np.sum(train_labels_fold == 1)
            num_neg = np.sum(train_labels_fold == 0)
            num_total = len(train_labels_fold)
            w_neg = num_total / (2.0 * max(num_neg, 1))
            w_pos = num_total / (2.0 * max(num_pos, 1))
            class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float32).cuda()
            print(f"Fold {fold+1} class weights: neg={w_neg:.3f}, pos={w_pos:.3f}")

            # ========= 2) 初始化模型 / 优化器 / 损失 =========
            model = model_class().cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            criterion = nn.CrossEntropyLoss(weight=class_weights).cuda()

            # ========= 3) 训练 + early stopping =========
            best_epoch_state = None
            best_epoch_val_auc = -1.0
            patience_counter = 0

            for epoch in range(1, EPOCHS + 1):
                train_epoch(model, train_loader, optimizer, criterion, epoch, EPOCHS)

                # 每个 epoch 后在验证集上评估一次
                val_targets_ep, val_preds_ep, val_probs_ep = evaluate_model(model, val_loader)
                val_metrics_ep = calculate_metrics(val_targets_ep, val_preds_ep, val_probs_ep)
                this_val_auc = val_metrics_ep['AUC']

                print(f"    Epoch {epoch} - VAL AUC: {this_val_auc:.4f}")

                if this_val_auc > best_epoch_val_auc + 1e-4:
                    best_epoch_val_auc = this_val_auc
                    best_epoch_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= PATIENCE:
                    print(f"    Early stopping at epoch {epoch}")
                    break

            # 加载该折最佳 epoch 权重
            if best_epoch_state is not None:
                model.load_state_dict({k: v.cuda() for k, v in best_epoch_state.items()})

            # ========= 4) 用最佳 epoch 模型算 train / val 指标 =========
            train_targets, train_preds, train_probs = evaluate_model(model, train_loader)
            val_targets, val_preds, val_probs = evaluate_model(model, val_loader)

            train_metrics = calculate_metrics(train_targets, train_preds, train_probs)
            val_metrics = calculate_metrics(val_targets, val_preds, val_probs)

            fold_train_metrics_list.append(train_metrics)
            fold_val_metrics_list.append(val_metrics)

            # 记录 OOF 验证预测
            oof_val_targets.extend(val_targets.tolist())
            oof_val_probs.extend(val_probs.tolist())

            print(
                f"Fold {fold + 1} TRAIN AUC: {train_metrics['AUC']:.4f}, "
                f"Accuracy: {train_metrics['Accuracy']:.4f}"
            )
            print(
                f"Fold {fold + 1} VAL   AUC: {val_metrics['AUC']:.4f}, "
                f"Accuracy: {val_metrics['Accuracy']:.4f}"
            )

            # 把模型加入集成列表
            models_for_ensemble.append(model)

        # ------------------ CV 统计：mean ± std ------------------
        print(f"\n--- Stability Results for {model_name} on TRAIN (across folds) ---")
        df_train_metrics = pd.DataFrame(fold_train_metrics_list)
        df_val_metrics = pd.DataFrame(fold_val_metrics_list)
        mean_train, std_train = df_train_metrics.mean(), df_train_metrics.std()
        mean_val, std_val = df_val_metrics.mean(), df_val_metrics.std()

        # 找到验证集 AUC 最好的那一折
        best_fold_idx      = int(df_val_metrics['AUC'].idxmax())
        best_train_metrics = df_train_metrics.iloc[best_fold_idx]
        best_val_metrics   = df_val_metrics.iloc[best_fold_idx]

        print(f"\nBest fold for {model_name}: Fold {best_fold_idx + 1} "
              f"(VAL AUC = {df_val_metrics['AUC'][best_fold_idx]:.4f})")

        print(">> TRAIN (K-fold)")
        print("Metric               | Mean      | Std Dev")
        print("---------------------|-----------|-----------")
        for metric in metrics_order:
            print(f"{metric:<20} | {mean_train[metric]:.4f}    | {std_train[metric]:.4f}")

        print("\n>> VAL (K-fold)")
        print("Metric               | Mean      | Std Dev")
        print("---------------------|-----------|-----------")
        for metric in metrics_order:
            print(f"{metric:<20} | {mean_val[metric]:.4f}    | {std_val[metric]:.4f}")


        best_train_idx = fold_train_indices[best_fold_idx]
        best_val_idx   = fold_val_indices[best_fold_idx]

        best_train_patients_df = train_df_full.iloc[best_train_idx].copy()
        best_val_patients_df   = train_df_full.iloc[best_val_idx].copy()


        best_train_csv = os.path.join(best_split_dir,
                                      f'{model_name}_bestFold_train_patients.csv')
        best_val_csv   = os.path.join(best_split_dir,
                                      f'{model_name}_bestFold_val_patients.csv')

        best_train_patients_df.to_csv(best_train_csv, index=False)
        best_val_patients_df.to_csv(best_val_csv, index=False)

        print(f"Best-fold TRAIN patients for {model_name} saved to: {best_train_csv}")
        print(f"Best-fold VAL   patients for {model_name} saved to: {best_val_csv}")


        oof_val_targets = np.array(oof_val_targets)
        oof_val_probs = np.array(oof_val_probs)
        fpr, tpr, thresholds = roc_curve(oof_val_targets, oof_val_probs)
        youden = tpr - fpr
        best_thr_idx = np.argmax(youden)
        best_threshold = thresholds[best_thr_idx]
        print(f"\nOptimal threshold (Youden index) for {model_name}: {best_threshold:.4f}")


        print(f"\n--- Evaluating ENSEMBLE of {N_FOLDS} {model_name} models on TEST ---")
        all_fold_probs_on_test = []
        for model in models_for_ensemble:
            test_targets_tmp, _, test_probs_tmp = evaluate_model(model, test_loader)
            all_fold_probs_on_test.append(test_probs_tmp)
        all_fold_probs_on_test = np.stack(all_fold_probs_on_test, axis=0)

        test_targets = test_targets_tmp.copy()
        final_test_probs = np.mean(all_fold_probs_on_test, axis=0)
        final_test_preds = (final_test_probs >= best_threshold).astype(int)

        final_test_metrics = calculate_metrics(test_targets, final_test_preds, final_test_probs)

        print(f"\n--- Final Performance on TEST set for {model_name} "
              f"(Ensemble + learned threshold) ---")
        for metric, value in final_test_metrics.items():
            print(f"{metric:<20}: {value:.4f}")


        train_mean_table[model_name] = [mean_train[m] for m in metrics_order]
        train_std_table[model_name]  = [std_train[m] for m in metrics_order]
        val_mean_table[model_name]   = [mean_val[m] for m in metrics_order]
        val_std_table[model_name]    = [std_val[m] for m in metrics_order]
        test_table[model_name]       = [final_test_metrics[m] for m in metrics_order]

        best_train_table[model_name] = [best_train_metrics[m] for m in metrics_order]
        best_val_table[model_name]   = [best_val_metrics[m] for m in metrics_order]


        def fmt_mean_std(m, s):
            return f"{m:.4f}±{s:.4f}"

        row_train = {'Model': model_name, 'Dataset': 'Train'}
        row_val = {'Model': model_name, 'Dataset': 'Validate'}
        row_test = {'Model': model_name, 'Dataset': 'Test'}

        for metric in metrics_order:
            # Train：用最佳折的 train 指标
            row_train[metric] = f"{best_train_metrics[metric]:.4f}"
            # Validate：5 折 mean ± std
            row_val[metric] = fmt_mean_std(mean_val[metric], std_val[metric])
            # Test：单一性能值
            row_test[metric] = f"{final_test_metrics[metric]:.4f}"

        summary_rows.extend([row_train, row_val, row_test])


    metrics_dir = os.path.join(SAVE_DIR, 'metrics_tables')
    os.makedirs(metrics_dir, exist_ok=True)

    train_mean_csv_path = os.path.join(metrics_dir, 'train_metrics_mean_4Models_bs4.csv')
    train_std_csv_path  = os.path.join(metrics_dir, 'train_metrics_std_4Models_bs4.csv')
    val_mean_csv_path   = os.path.join(metrics_dir, 'val_metrics_mean_4Models_bs4.csv')
    val_std_csv_path    = os.path.join(metrics_dir, 'val_metrics_std_4Models_bs4.csv')
    test_csv_path       = os.path.join(metrics_dir, 'test_metrics_ensemble_4Models_bs4.csv')

    best_train_csv_path = os.path.join(metrics_dir, 'train_metrics_bestFold_4Models_bs4.csv')
    best_val_csv_path   = os.path.join(metrics_dir, 'val_metrics_bestFold_4Models_bs4.csv')

    train_mean_table.to_csv(train_mean_csv_path)
    train_std_table.to_csv(train_std_csv_path)
    val_mean_table.to_csv(val_mean_csv_path)
    val_std_table.to_csv(val_std_csv_path)
    test_table.to_csv(test_csv_path)

    best_train_table.to_csv(best_train_csv_path)
    best_val_table.to_csv(best_val_csv_path)

    print(f"\nTrain mean metrics table saved to: {train_mean_csv_path}")
    print(f"Train std  metrics table saved to: {train_std_csv_path}")
    print(f"Val   mean metrics table saved to: {val_mean_csv_path}")
    print(f"Val   std  metrics table saved to: {val_std_csv_path}")
    print(f"Test  metrics table saved to: {test_csv_path}")
    print(f"Best-fold TRAIN metrics table saved to: {best_train_csv_path}")
    print(f"Best-fold VAL   metrics table saved to: {best_val_csv_path}")

    summary_table = pd.DataFrame(summary_rows)
    summary_cols = ['Model', 'Dataset'] + metrics_order
    summary_table = summary_table[summary_cols]
    summary_csv_path = os.path.join(
        metrics_dir, 'summary_table_train_val_test_4Models_for_paper.csv'
    )
    summary_table.to_csv(summary_csv_path, index=False)
    print(f"Summary table (for paper) saved to: {summary_csv_path}")

    print("\nAll experiments finished. Best-fold patient CSVs are in:")
    print(best_split_dir)

    log_file.close()
