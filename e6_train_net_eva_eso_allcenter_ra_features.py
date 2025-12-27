
from __future__ import print_function
import argparse
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.backends.cudnn as cudnn
from matplotlib import pyplot as plt
from torch.autograd import Variable
import os
import numpy as np

from lib.metric.classification_metric import label_one_hot, cal_roc_and_auc, cal_cnf_matrix
from lib.utils.simple_parser import Parser

parser = argparse.ArgumentParser()
parser.add_argument('--fold', type=int, default='0', help='Fold number (0-4)')
parser.add_argument('--gpu', type=str, default='1', help='GPU id(s), e.g., "0" or "0,1"')
args = parser.parse_args()

yaml_config = Parser('./config/Esophgus_tongji_250930_eva_ra_features/e6_train_convnext.yaml')
fold_num = args.fold

train_data_csv_path = f'/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/allcenter/spilts/train_fold_{fold_num}_allcenter.xlsx'
val_data_csv_path = f'/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/allcenter/spilts/val_fold_{fold_num}_allcenter.xlsx'
dataset_root_dir = f'/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/allcenter/'

# 动态生成工作目录
workdir = f'./workdir/Esophgus_allcenter_1128_eva_ra_features/e6/fold_{fold_num}/'
os.makedirs(workdir, exist_ok=True)


# reproducibility
seed = yaml_config.seed
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
cudnn.deterministic = True
cudnn.benchmark = True

# define global value

device_ids = [int(x) for x in args.gpu.split(',')]
use_cuda = torch.cuda.is_available()
best_acc = 0  # best test accuracy
best_acc_loss = sys.float_info.max
start_epoch = yaml_config.start_epochs # start from epoch 0 or last checkpoint epoch
early_stop = yaml_config['early_stop']
not_improved_count = 0
train_loss_np = []

import time
current_time = str(time.strftime('%Y-%m-%d-%H-%M', time.localtime(time.time())))
training_log_path = os.path.join(workdir, '%s_training.log' % (current_time))

from lib.utils.logging import get_logger
logger = get_logger(training_log_path)
logger.info('==> Building model..')


# Model
from lib.model.mednextroi.MedNextV1_eva_features import NPSNeXt
net = NPSNeXt(
        in_channels=1,
        n_channels=64,
        n_classes=2,
        exp_r=4,
        kernel_size=3,  # Can test kernel_size
        deep_supervision=False,  # Can be used to test deep supervision
        do_res=True,  # Can be used to individually test residual connection
        do_res_up_down=False,
        block_counts=[3, 3, 3, 3],
        norm_type='group',
        checkpoint_style=None,
        dim='3d',
        grn=True,
        drop_path=0
    )

if use_cuda:
    net.cuda()
    print('gpu use' + str(device_ids))
    net = torch.nn.DataParallel(net, device_ids=device_ids)
    cudnn.benchmark = False  # True

# # CrossEntropyLoss
# criterion = nn.CrossEntropyLoss()

# FocalLoss
from lib.loss.FocalLoss import FocalLoss
criterion = FocalLoss(
        alpha=torch.tensor([0.25, 0.75]),  # 类别平衡权重
        gamma=2.0,                         # 聚焦参数，默认2.0
        reduction='mean'
    )
optimizer = optim.AdamW(net.parameters(), lr=yaml_config.lr, betas=(yaml_config.beta1, yaml_config.beta2))
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=yaml_config.T_0, T_mult=yaml_config.T_mult, eta_min=yaml_config.eta_min)

# dataset
from torch.utils.data import DataLoader
from lib.dataset.ESOTwoClass_eva import ESODatasetTwoClass
from lib.dataset.eso_dataloader import create_dataloader_with_balance

# --- 创建 Dataset ---
train_dataset = ESODatasetTwoClass(train_data_csv_path, root_dir = dataset_root_dir,mode='train', use_aug=True)
val_dataset   = ESODatasetTwoClass(val_data_csv_path, root_dir = dataset_root_dir,mode='val', use_aug=False)
# test_dataset  = ESODatasetTwoClass(test_csv, mode='test', use_aug=False)

# --- 创建 DataLoader ---
trainloader = create_dataloader_with_balance(train_dataset, batch_size=yaml_config.train_batch_size, num_workers=2, mode='train')
valloader = create_dataloader_with_balance(val_dataset, batch_size=yaml_config.val_batch_size, num_workers=2, mode='val')
trainloader_no_balance = create_dataloader_with_balance(train_dataset, batch_size=yaml_config.val_batch_size, num_workers=2, mode='val')

best_metric = 0.0  # 保存最佳综合指标（F1 + AUC）
best_metric_loss = float('inf')  # 对应最优指标的最小验证损失
not_improved_count = 0  # 早停计数器

def draw_tran_loss():
    length = len(train_loss_np)
    itrs = range(length)
    import matplotlib.pyplot as plt
    plt.plot(itrs, train_loss_np, 'k-', label='Loss')
    plt.xlabel('itrs')
    plt.ylabel('loss')
    plt.title('Training Losses')
    save_img = os.path.join(workdir, 'loss_%s.png' % length)
    plt.savefig(save_img)


def plot_training_curves(metrics_dict, prefix='metrics', epoch=None):
    os.makedirs(workdir, exist_ok=True)
    suffix = f"_epoch{epoch}" if epoch is not None else ""

    # 绘制训练 Loss + 学习率
    if "train_loss" in metrics_dict or "lr" in metrics_dict:
        fig, ax1 = plt.subplots()
        itrs = range(len(metrics_dict.get("train_loss", [])))

        if "train_loss" in metrics_dict:
            ax1.plot(itrs, metrics_dict["train_loss"], 'b-', label='Train Loss')
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Train Loss", color='b')
            ax1.tick_params(axis='y', labelcolor='b')

        if "lr" in metrics_dict:
            ax2 = ax1.twinx()
            ax2.plot(itrs, metrics_dict["lr"], 'r--', label='Learning Rate')
            ax2.set_ylabel("Learning Rate", color='r')
            ax2.tick_params(axis='y', labelcolor='r')

        plt.title(f"Training Loss and Learning Rate (up to epoch {epoch})")
        plt.grid(True)
        plt.tight_layout()
        save_path = os.path.join(workdir, f"{prefix}_train_loss_lr{suffix}.png")
        plt.savefig(save_path)
        plt.close()

    # 绘制验证指标
    val_metrics = {k: v for k, v in metrics_dict.items() if k.startswith("val_")}
    if val_metrics:
        plt.figure()
        for key, values in val_metrics.items():
            plt.plot(range(len(values)), values, label=key.replace("val_", "").upper())
        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title(f"Validation Metrics (up to epoch {epoch})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        save_path = os.path.join(workdir, f"{prefix}_val_metrics{suffix}.png")
        plt.savefig(save_path)
        plt.close()

metrics = {
    "train_loss": [],
    "lr": [],
    "val_loss": [],
    "val_acc": [],
    "val_auc": [],
    "val_f1": []
}


# Training
def train(epoch):
    logger.info('\nEpoch: ' + str(epoch))
    net.train()
    train_loss = []
    correct = 0
    total = 0

    for batch_idx, (inputs, features_selected, targets) in enumerate(trainloader):
        if use_cuda:
            inputs, features_selected, targets = inputs.cuda(device_ids[0]), features_selected.cuda(device_ids[0]), targets.cuda(device_ids[0])
        # print(f"inputs所在的CUDA设备: {inputs.device}")
        optimizer.zero_grad()
        inputs, features_selected, targets = Variable(inputs).float(), Variable(features_selected).float(), Variable(targets)
        outputs = net(inputs, features_selected)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()
        train_loss.append(loss.data.item())

        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()
        logger.info('[epoch %d ], [iter %d / %d], [mean loss %.4f]' %
                    (epoch, batch_idx + 1, len(trainloader), loss.data.item()))

    mean_loss = np.mean(train_loss)
    train_loss_np.append(mean_loss)
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    metrics["train_loss"].append(mean_loss)
    metrics["lr"].append(current_lr)
    logger.info('>>'*20)
    logger.info(
        'ep ' + str(epoch) + ' tracc ' + str(correct.data.item() / float(total)) + ' lr ' + str(current_lr) + ' mean loss ' +str(mean_loss))
    logger.info('>>'*20)

def estimate(dataloader):
    estimate_loss = []
    correct = 0
    total = 0
    TP = FP = FN = TN = 0
    origin_label_number_list = []
    predict_label_prob_list = []
    for batch_idx, (inputs, features_selected, targets) in enumerate(dataloader):
        if use_cuda:
            inputs, features_selected, targets = inputs.cuda(device_ids[0]), features_selected.cuda(device_ids[0]), targets.cuda(device_ids[0])
        inputs, features_selected, targets = Variable(inputs, requires_grad=False).float(), Variable(features_selected, requires_grad=False).float(), Variable(targets)
        outputs = net(inputs, features_selected)
        loss = criterion(outputs, targets)
        outputs = F.softmax(outputs, dim=1)

        origin_label_array = targets.cpu().numpy()
        predict_label_array = outputs.cpu().numpy()
        origin_label_number_list.extend(origin_label_array.tolist())
        predict_label_prob_list.append(predict_label_array)

        estimate_loss.append(loss.data.item())

        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()
        # 计算 TP, TN, FP, FN 使用 logical_and
        TP += torch.logical_and(predicted == 1, targets == 1).sum().item()
        TN += torch.logical_and(predicted == 0, targets == 0).sum().item()
        FN += torch.logical_and(predicted == 0, targets == 1).sum().item()
        FP += torch.logical_and(predicted == 1, targets == 0).sum().item()

    origin_label_all_number_array = np.array(origin_label_number_list)
    origin_label_all_one_hot_array = label_one_hot(origin_label_all_number_array, classes=yaml_config.num_classes)

    predict_label_all_prob_array = np.concatenate(predict_label_prob_list, axis=0)
    predict_label_all_number_array = np.argmax(predict_label_all_prob_array, axis=1)

    acc, f1 = cal_cnf_matrix(origin_label_all_number_array, predict_label_all_number_array, epoch=epoch,
                                     n_classes=yaml_config.num_classes)

    roc_auc_micro, roc_auc_macro = cal_roc_and_auc(y_label_one_hot=origin_label_all_one_hot_array,
                                                           y_score=predict_label_all_prob_array,
                                                           n_classes=yaml_config.num_classes, epoch=epoch,
                                                           threshod=0.5)

    tpr = 100. * TP / (TP + FN) if (TP + FN) > 0 else 0
    fpr = 100. * FP / (FP + TN) if (FP + TN) > 0 else 0

    # Save checkpoint with lowest loss
    mean_test_loss = np.mean(estimate_loss)
    return acc, tpr, fpr, f1, roc_auc_micro, roc_auc_macro, mean_test_loss


def val(epoch):
    epoch_start_time = time.time()
    global best_metric
    global best_metric_loss
    global not_improved_count
    net.eval()
    with torch.no_grad():

        val_acc, val_tpr, val_fpr, val_f1, val_roc_auc_micro, val_roc_auc_macro, val_mean_test_loss = estimate(valloader)
        metrics["val_loss"].append(val_mean_test_loss)
        metrics["val_acc"].append(val_acc)
        metrics["val_auc"].append(val_roc_auc_macro)
        metrics["val_f1"].append(val_f1)

        # 定义综合指标：权重可以调整，F1 更重要可权重大一些
        alpha_acc = 0.4  # F1 权重
        alpha_f1 = 0.3  # F1 权重
        alpha_auc = 0.7  # ROC AUC 权重
        save_metric = alpha_f1 * val_f1 + alpha_auc * val_roc_auc_macro
        # save_metric = val_f1

        if best_metric <= save_metric:
            # 更优或相同指标但 loss 更小
            if best_metric < save_metric or (best_metric == save_metric and val_mean_test_loss < best_metric_loss):
                logger.info(
                    f'Saving best model at epoch {epoch}, val_f1={val_f1:.4f}, val_auc={val_roc_auc_macro:.4f}, val_loss={val_mean_test_loss:.4f}')
                train_acc, train_tpr, train_fpr, train_f1, train_roc_auc_micro, train_roc_auc_macro, train_loss = estimate(
                    trainloader_no_balance)
                state = {
                    'epoch': epoch,
                    'state_dict': net.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_metric': best_metric,
                    'best_metric_loss': best_metric_loss,
                    'train_acc': train_acc,
                    'train_tpr': train_tpr,
                    'train_fpr': train_fpr,
                    'train_f1': train_f1,
                    'train_roc_auc_micro': train_roc_auc_micro,
                    'train_roc_auc_macro': train_roc_auc_macro,
                    'train_loss': train_loss,
                    'val_acc': val_acc,
                    'val_tpr': val_tpr,
                    'val_fpr': val_fpr,
                    'val_f1': val_f1,
                    'val_roc_auc_micro': val_roc_auc_micro,
                    'val_roc_auc_macro': val_roc_auc_macro,
                    'val_loss': val_mean_test_loss,
                }
                if not os.path.isdir(workdir):
                    os.mkdir(workdir)
                torch.save(state, os.path.join(workdir, 'ckpt.t7'))
                best_metric_loss = val_mean_test_loss
                best_metric = save_metric
                not_improved_count = 0
            else:
                not_improved_count += 1
        else:
            not_improved_count += 1

        if epoch % 20 == 0:
            logger.info('Saving..')
            state = {
                'state_dict': net.module.state_dict(),
                'opt_dict': optimizer.state_dict(),
                'sch_dict': scheduler.state_dict(),
                'acc': val_acc,
                'epoch': epoch,
            }
            if not os.path.isdir(workdir):
                os.mkdir(workdir)
            torch.save(state, workdir + 'ckpt' + str(epoch) + '.t7')
            draw_tran_loss()
            plot_training_curves(metrics, prefix="eso_train", epoch=epoch)

        logger.info(
            "Valacc: %s, Tpr: %.4s, Fpr %.4s, BestF1_auc: %s, F1 Score: %s, ROC AUC Micro: %s, ROC AUC Macro: %s, Meanloss: %s" % (
                val_acc, val_tpr, val_fpr, best_metric, val_f1, val_roc_auc_micro, val_roc_auc_macro,
                val_mean_test_loss))
        if not_improved_count > early_stop and val_acc > 0.75:
            logger.info('early stop!')
            sys.exit()


if __name__ == '__main__':
    for epoch in range(start_epoch + 1, start_epoch + yaml_config.num_epochs + 1):  # 200):
        train(epoch)
        val(epoch)

