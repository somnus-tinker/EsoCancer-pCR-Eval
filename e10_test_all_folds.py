import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from torchvision.models.video import r3d_18

from lib.dataset.ESOTwoClass_eva import ESODatasetTwoClass
from lib.dataset.eso_dataloader import create_dataloader_with_balance
from lib.loss.FocalLoss import FocalLoss
from lib.model.mednextroi.MedNextV1_eva_features import NPSNeXt
from lib.model.swintransformer.swinT import SwinTransformer3DFPN
from lib.model.vit3d.simplevit import SimpleViT


class ResNet3DModel(nn.Module):
    def __init__(self, num_classes=2, in_channels=4):
        super().__init__()
        # 加载3D ResNet18
        self.model = r3d_18(pretrained=False)
        # 修改输入通道
        self.model.stem[0] = nn.Conv3d(in_channels, 64, kernel_size=(3, 7, 7),
                                       stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        # 修改输出层
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def get_model(name):
    if name == "e6":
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
        return net
    elif name == "e7":
        net = SwinTransformer3DFPN(
            pretrained=None,
            pretrained2d=False,
            patch_size=(4, 4, 4),
            in_chans=4,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=(7, 7, 7),
            mlp_ratio=4.,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.2,
            norm_layer=nn.LayerNorm,
            patch_norm=False,
            frozen_stages=-1,
            use_checkpoint=False,
            num_classes=2)
        return net
    elif name == "e8":
        net = SimpleViT(
            image_size=128,  # image size
            frames=128,  # number of frames
            image_patch_size=16,  # image patch size
            frame_patch_size=16,  # frame patch size
            num_classes=2,
            dim=512,
            depth=6,
            heads=8,
            mlp_dim=1024,
            channels=4
        )
        return net
    elif name == "e9":
        net = ResNet3DModel(num_classes=2, in_channels=4)
        return net
    else:
        raise ValueError("Unknown model name")


def evaluate(y_true, y_pred_prob, thresh=0.5):
    y_pred = (y_pred_prob >= thresh).astype(int)

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_prob)
    f1 = f1_score(y_true, y_pred)

    # confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # compute TPR and FPR
    tpr_value = tp / (tp + fn) if (tp + fn) > 0 else 0  # sensitivity/recall
    fpr_value = fp / (fp + tn) if (fp + tn) > 0 else 0  # 1 - specificity

    return acc, auc, tpr_value, fpr_value, f1


def cal_metrics(y_true, y_pred, y_prob=None, n_classes=2, epoch=None):
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # ----- Base -----
    acc = accuracy_score(y_true, y_pred)
    average_mode = "binary" if n_classes == 2 else "macro"
    precision = precision_score(y_true, y_pred, average=average_mode, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average_mode, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average_mode, zero_division=0)

    # ----- Specificity & Sensitivity -----
    TN, FP, FN, TP = cm.ravel()
    specificity = TN / (TN + FP + 1e-6)
    sensitivity = TP / (TP + FN + 1e-6)
    auc = roc_auc_score(y_true, y_prob)

    # compute TPR and FPR
    tpr_value = TP / (TP + FN) if (TP + FN) > 0 else 0  # sensitivity/recall
    fpr_value = FP / (TN + FP) if (TN + FP) > 0 else 0  # 1 - specificity

    return {
        "ACC": acc,
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "Sensitivity": sensitivity,
        "AUC": auc,
        "TPR": tpr_value,
        "FPR": fpr_value,
        "CM": cm.tolist()
    }


# ------------------------------
# 统一模型测试函数
# ------------------------------
def run_test(algo, model, csv_path, dataset_root_dir, batch_size=1, device="cuda:0"):
    dataset = ESODatasetTwoClass(csv_path, root_dir=dataset_root_dir, use_aug=False)
    loader = create_dataloader_with_balance(dataset, batch_size=batch_size, num_workers=2, mode='val')
    model.eval()
    num_classes = 2
    all_labels = []
    all_probs = []
    losses = []

    criterion = FocalLoss(
        alpha=torch.tensor([0.25, 0.75]),  # 类别平衡权重
        gamma=2.0,  # 聚焦参数，默认2.0
        reduction='mean'
    )

    with torch.no_grad():
        for batch_idx, (inputs, features_selected, targets) in enumerate(loader):
            inputs = inputs.float().to(device)
            features_selected = features_selected.float().to(device)
            targets = targets.to(device)
            if algo == 'e6':
                outputs = model(inputs, features_selected)
            else:
                outputs = model(inputs)

            loss = criterion(outputs, targets)
            losses.append(loss.item())

            probs = F.softmax(outputs, dim=1)

            # 保存结果
            all_labels.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        # 拼接所有 batch
        y_true = np.concatenate(all_labels, axis=0)
        y_prob = np.concatenate(all_probs, axis=0)
        y_pred = np.argmax(y_prob, axis=1)

        # ---- 调用统一指标函数 ----
        metrics = cal_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob[:, 1] if num_classes == 2 else y_prob,
            n_classes=num_classes
        )
        # 添加 loss
        metrics["loss"] = float(np.mean(losses))
        metrics["y_true"] = y_true.tolist()
        metrics["y_pred"] = y_pred.tolist()
        prob_to_save = y_prob[:, 1] if num_classes == 2 else y_prob

        metrics["y_prob"] = prob_to_save.tolist()

        return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='4', help='使用GPU ID, 例如 "0,1"')
    args = parser.parse_args()
    device_ids = [int(x) for x in args.gpu.split(',')]
    use_cuda = torch.cuda.is_available()
    print(f"Using GPUs: {device_ids}")
    device = torch.device(f"cuda:{device_ids[0]}" if use_cuda else "cpu")
    cudnn.benchmark = False

    algorithms = ["e6", "e7", "e8", "e9"]
    folds = [0]
    test_csvs = {
        "test_shiyan": "/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/shiyan/grouped/splits/test_shiyan.xlsx",
        "test_xiangyang": "/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/xiangyang/grouped/splits/test_xiangyang.xlsx",
        "test_tongji": "/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/tongji/grouped/splits/test_tongji.xlsx",
    }
    dataset_root_dir = f'/mnt/data3/zl/code_NPX_Next/ESO-2025.11.22/allcenter/'

    results = []

    for algo in algorithms:
        print(f"\n===== Running Algorithm: {algo} =====")

        for fold in folds:
            ckpt_path = f"./workdir/Esophgus_allcenter_1128_eva_ra_features/{algo}/test46/ckpt.t7"
            if not os.path.exists(ckpt_path):
                print(f"❌ Model not found: {ckpt_path}")
                continue

            def remove_module_prefix(state_dict):
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("module."):
                        new_state_dict[k[7:]] = v  # 去掉 module.
                    else:
                        new_state_dict[k] = v
                return new_state_dict

            checkpoint = torch.load(ckpt_path, map_location='cuda' if use_cuda else 'cpu', weights_only=False)
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            state_dict = remove_module_prefix(state_dict)
            model = get_model(algo)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            if len(missing_keys) > 0 or len(unexpected_keys) > 0:
                print("⚠️ 注意: 模型加载不完全！")
                print("Missing keys:", missing_keys)
                print("Unexpected keys:", unexpected_keys)
            else:
                print("✅ 模型参数完全匹配加载成功。")

            model.to(device)
            model.eval()

            print(f"Loaded model: {algo} fold {fold}")
            for test_name, csv_path in test_csvs.items():
                m = run_test(algo, model, csv_path, dataset_root_dir, device=device)
                res = {
                    "algorithm": algo,
                    "fold": fold,
                    "testset": test_name
                }
                res.update(m)
                results.append(res)
                print(f"  ✔ Tested on {test_name}")

    df = pd.DataFrame(results)
    df.to_csv("./workdir/Esophgus_allcenter_1128_eva_ra_features/all_results.csv", index=False)
    print("\n🔥 所有结果已保存到 all_results.csv")


if __name__ == "__main__":
    main()
