import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from msgspec import yaml
from sklearn.model_selection import KFold
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, recall_score
import seaborn as sns
import time
from transformers import AdamW
from model.DITAFF import Model
from dataloader import load_data
from utils.augmentation import generate_cross_modal_pairs, generate_negatives
from utils.evaluation import evaluate_model
from utils.visualization import collect_features_and_visualize

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5, epsilon=1e-8, alpha=0.9):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
        self.epsilon = epsilon
        self.alpha = alpha  # 控制权重

    def forward(self, image_proj, tab_proj):
        # 归一化
        image_proj = F.normalize(image_proj, dim=1)
        tab_proj = F.normalize(tab_proj, dim=1)

        # 计算相似度
        similarity_matrix = torch.matmul(image_proj, tab_proj.T)

        # 计算双向对齐损失
        exp_sim = torch.exp(similarity_matrix / self.temperature)
        loss_i2t = -torch.log(torch.diagonal(exp_sim) / (exp_sim.sum(dim=1) + self.epsilon))
        loss_t2i = -torch.log(torch.diagonal(exp_sim.T) / (exp_sim.sum(dim=0) + self.epsilon))

        loss = self.alpha * loss_i2t.mean() + (1 - self.alpha) * loss_t2i.mean()
        return loss


def train_model_with_freezing_and_phases(model, train_loader, hard_contrastive_criterion, classification_criterion,
                                         optimizer_classification, optimizer_contrastive, scheduler, save_dir, fold,
                                         val_loader):
    model.train()

    best_train_accuracy = 0.0
    best_train_f1 = 0.0
    best_train_auc = 0.0
    best_train_recall = 0.0

    best_val_accuracy = 0.0
    best_val_f1 = 0.0
    best_val_auc = 0.0
    best_val_recall = 0.0


    total_loss_list = []
    classification_loss_list = []
    contrastive_loss_list = []

    phase_1_epochs = EPOCHS // 3
    phase_2_epochs = 2 * EPOCHS // 3

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()
        total_loss = 0
        total_classification_loss = 0
        total_contrastive_loss = 0
        correct_predictions, total_samples = 0, 0
        all_predictions = []
        all_labels = []

        if epoch < phase_1_epochs:
            for param in model.projection_head.parameters():
                param.requires_grad = False
        elif epoch < phase_2_epochs:
            for param in model.projection_head.parameters():
                param.requires_grad = True
            for param in model.classifier.parameters():
                param.requires_grad = True
        else:
            for param in model.parameters():
                param.requires_grad = True

        for images, tabular_data, labels in train_loader:
            optimizer_classification.zero_grad()
            optimizer_contrastive.zero_grad()

            images_aug, tabular_aug = generate_cross_modal_pairs(images, tabular_data)
            classification_output, image_proj, tab_proj = model(images_aug, tabular_aug)
            negative_keys = generate_negatives(image_proj, tab_proj)

            classification_loss = classification_criterion(classification_output, labels)
            contrastive_loss = hard_contrastive_criterion(image_proj, tab_proj)

            if epoch < phase_1_epochs:
                loss = classification_loss
            elif epoch < phase_2_epochs:
                loss = classification_loss + 0.001 * contrastive_loss
            else:
                loss = classification_loss + 0.005 * contrastive_loss

            loss.backward()
            optimizer_classification.step()
            if epoch >= phase_2_epochs:
                optimizer_contrastive.step()

            total_classification_loss += classification_loss.item()
            total_contrastive_loss += contrastive_loss.item()
            total_loss += loss.item()

            _, predicted = torch.max(classification_output, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())


        total_loss_list.append(total_loss)
        classification_loss_list.append(total_classification_loss)
        contrastive_loss_list.append(total_contrastive_loss)

        train_accuracy = 100 * correct_predictions / total_samples
        train_f1 = f1_score(all_labels, all_predictions, average='weighted')
        train_auc = roc_auc_score(all_labels, all_predictions, average='macro', multi_class='ovr')
        train_recall = recall_score(all_labels, all_predictions, average='weighted')

        if train_accuracy > best_train_accuracy:
            best_train_accuracy = train_accuracy
            best_train_f1 = train_f1
            best_train_auc = train_auc
            best_train_recall = train_recall

        scheduler.step()

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            collect_features_and_visualize(model, train_loader, epoch, save_dir, fold)

        # 原有训练打印
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        print(f"Fold {fold}, Epoch [{epoch + 1}/{EPOCHS}], Time: {epoch_time:.2f}")
        print(
            f"Fold {fold}, Epoch [{epoch + 1}/{EPOCHS}], Training: Loss: {total_loss:.4f}, Acc: {train_accuracy:.2f}%, "
            f"F1: {train_f1:.4f}, AUC: {train_auc:.4f}, Recall: {train_recall:.4f}")

        # 验证集评估
        # 先获取验证指标（不保存Grad-CAM）
        val_accuracy, val_f1, val_auc, val_recall, _, _ = evaluate_model(
            model, val_loader,
            save_gradcam=False,
            save_dir=None,
            max_samples=0
        )
        print(f"Fold {fold}, Epoch [{epoch + 1}/{EPOCHS}], Validation: Acc: {val_accuracy:.2f}%, "
              f"F1: {val_f1:.4f}, AUC: {val_auc:.4f}, Recall: {val_recall:.4f}")

        # 更新折内最佳验证指标
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_f1 = val_f1
            best_val_auc = val_auc
            best_val_recall = val_recall
            torch.save(model, os.path.join(save_dir, f'Best_Model_classDropout03_Fold{fold}.pth'))
            print(f"Saved best model at Epoch {epoch + 1} with Validation Acc: {val_accuracy:.2f}%")
            
            # 如果是最佳模型且满足条件，生成Grad-CAM
            if epoch % 10 == 0 or epoch == EPOCHS - 1:
                print(f"Generating Grad-CAM for best model at Epoch {epoch + 1}...")
                _, _, _, _, _, _ = evaluate_model(
                    model, val_loader,
                    save_gradcam=True,
                    save_dir=os.path.join(save_dir, 'gradcam'),
                    max_samples=20
                )

    # 每一折结束时打印该折最佳训练和验证指标
    print(f"Fold {fold} Best Training: Acc: {best_train_accuracy:.2f}%, F1: {best_train_f1:.4f}, "
          f"AUC: {best_train_auc:.4f}, Recall: {best_train_recall:.4f}")
    print(f"Fold {fold} Best Validation: Acc: {best_val_accuracy:.2f}%, F1: {best_val_f1:.4f}, "
          f"AUC: {best_val_auc:.4f}, Recall: {best_val_recall:.4f}")

    return best_train_accuracy, best_val_accuracy, best_train_f1, best_train_auc, best_train_recall, best_val_f1, best_val_auc, best_val_recall


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--image_dir', type=str, default=None)   # 可覆盖
    parser.add_argument('--tabular_path', type=str, default=None)
    args = parser.parse_args()

    # 加载配置文件
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 命令行参数优先覆盖配置文件
    image_dir = args.image_dir if args.image_dir else cfg['data']['image_dir']
    tabular_path = args.tabular_path if args.tabular_path else cfg['data']['tabular_path']
    mapping_path = args.mapping_path if args.mapping_path else cfg['data']['mapping_path']
    save_root = args.save_root if args.save_root else cfg['output']['save_root']

    BATCH_SIZE = cfg['training']['batch_size']
    EPOCHS = cfg['training']['epochs']
    K_FOLDS = cfg['training']['k_folds']
    LEARNING_RATE_CLASSIFIER = cfg['training']['lr_classifier']
    LEARNING_RATE_CONTRASTIVE = cfg['training']['lr_contrastive']
    L2_WEIGHT_DECAY_CLASSIFIER = cfg['training']['weight_decay_classifier']
    L2_WEIGHT_DECAY_CONTRASTIVE = cfg['training']['weight_decay_contrastive']

    os.makedirs(args.save_root, exist_ok=True)
    print(f"All outputs will be saved to: {args.save_root}")

    # 数据加载
    images, tabular_features, labels = load_data(
        args.image_dir, args.tabular_path, args.mapping_path
    )
    dataset = TensorDataset(images, tabular_features, labels)

    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_best_train_acc = []
    fold_best_val_acc = []
    fold_best_train_f1 = []
    fold_best_train_auc = []
    fold_best_train_recall = []
    fold_best_val_f1 = []
    fold_best_val_auc = []
    fold_best_val_recall = []

    best_fold_accuracy_overall = -1
    best_fold = None
    best_fold_val_preds = None
    best_fold_val_true = None

    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        print(f"\nStarting Fold {fold + 1}/{K_FOLDS}")
        # 每折独立输出目录
        fold_dir = os.path.join(args.save_root, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        model = Model(tab_dim=1, hw_size=(128, 128), channel_dim=3)
        hard_contrastive_criterion = NTXentLoss()
        classification_criterion = nn.CrossEntropyLoss()

        optimizer_classification = AdamW(
            model.classifier.parameters(),
            lr=LEARNING_RATE_CLASSIFIER,
            weight_decay=L2_WEIGHT_DECAY_CLASSIFIER
        )
        optimizer_contrastive = AdamW(
            model.projection_head.parameters(),
            lr=LEARNING_RATE_CONTRASTIVE,
            weight_decay=L2_WEIGHT_DECAY_CONTRASTIVE
        )
        scheduler = CosineAnnealingWarmRestarts(
            optimizer_classification, T_0=10, T_mult=2, eta_min=1e-6
        )

        train_subsampler = torch.utils.data.Subset(dataset, train_idx)
        val_subsampler = torch.utils.data.Subset(dataset, val_idx)
        train_loader = DataLoader(train_subsampler, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subsampler, batch_size=BATCH_SIZE, shuffle=False)

        best_train_acc, best_val_acc, best_train_f1, best_train_auc, best_train_recall, \
        best_val_f1, best_val_auc, best_val_recall = train_model_with_freezing_and_phases(
            model, train_loader, hard_contrastive_criterion,
            classification_criterion,
            optimizer_classification, optimizer_contrastive, scheduler,
            save_dir=fold_dir,
            fold=fold,
            val_loader=val_loader
        )

        fold_best_train_acc.append(best_train_acc)
        fold_best_val_acc.append(best_val_acc)
        fold_best_train_f1.append(best_train_f1)
        fold_best_train_auc.append(best_train_auc)
        fold_best_train_recall.append(best_train_recall)
        fold_best_val_f1.append(best_val_f1)
        fold_best_val_auc.append(best_val_auc)
        fold_best_val_recall.append(best_val_recall)

        if best_val_acc > best_fold_accuracy_overall:
            best_fold_accuracy_overall = best_val_acc
            best_fold = fold
            gradcam_dir = os.path.join(fold_dir, "gradcam_best")
            _, _, _, _, best_fold_val_preds, best_fold_val_true = evaluate_model(
                model, val_loader,
                save_gradcam=True,
                save_dir=gradcam_dir,
                max_samples=10
            )

    cm = confusion_matrix(best_fold_val_true, best_fold_val_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix for Best Model (Fold {best_fold})")
    cm_path = os.path.join(args.save_root, f"confusion_matrix_best_fold_{best_fold}.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")