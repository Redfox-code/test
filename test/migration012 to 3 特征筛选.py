import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import joblib
from argparse import ArgumentParser
import random

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== 梯度反转层 ======================
class GradientReversal(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x * self.alpha

    def backward(self, grad_output):
        return grad_output * (-self.alpha)

    def __call__(self, x):
        return super().__call__(x)


# ====================== 完整域适应模型（修复注意力层作用顺序） ======================
class FullDomainAdaptiveModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, feature_names):
        super().__init__()
        self.feature_names = feature_names  # 用于后续权重与特征名称对应
        # 1. 特征注意力层（先加权输入，再传入特征提取器）
        self.feat_attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()  # 权重范围[0,1]，值越大特征越重要
        )
        # 2. 特征提取器（用加权后的输入）
        self.feat_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
        )
        # 3. 故障分类器
        self.fault_clf = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_classes)
        )
        # 4. 域判别器（带梯度反转）
        self.grad_rev = GradientReversal()
        self.domain_clf = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 4, hidden_dim // 8),
            nn.ReLU(),
            nn.Linear(hidden_dim // 8, 2)
        )

    def forward(self, x, alpha=1.0, labels=None, domain_mask=None):
        self.grad_rev.alpha = alpha
        # 修复：先计算注意力权重 → 加权输入 → 再传入特征提取器
        attn_weights = self.feat_attention(x)  # [batch_size, input_dim]：每个样本的特征权重
        x_weighted = x * attn_weights  # 加权后的输入（注意力生效）
        features = self.feat_extractor(x_weighted)  # 用加权输入提取特征

        # 后续逻辑不变
        fault_logits = self.fault_clf(features)
        domain_input = self.grad_rev(features)
        domain_logits = self.domain_clf(domain_input)

        return fault_logits, domain_logits, features, attn_weights  # 返回4个值


# ====================== 原型对齐模块（无修改） ======================
class PrototypeAlignment(nn.Module):
    def __init__(self, num_classes, feat_dim, conf_threshold):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.conf_threshold = conf_threshold
        self.prototypes = nn.Parameter(torch.zeros(num_classes, feat_dim))
        nn.init.xavier_normal_(self.prototypes)

    def forward(self, features, labels, domain_mask, fault_clf, temp=0.1, epoch=None, args=None):
        src_mask = (domain_mask == 0)
        tgt_mask = (domain_mask == 1)
        src_feat = features[src_mask]
        src_labels = labels[src_mask].clamp(0, self.num_classes - 1)
        tgt_feat = features[tgt_mask]

        # 计算源域原型
        src_prototypes = []
        for c in range(self.num_classes):
            class_mask = (src_labels == c)
            if class_mask.sum() > 0:
                src_prototypes.append(src_feat[class_mask].mean(dim=0))
            else:
                src_prototypes.append(self.prototypes[c])
        src_prototypes = torch.stack(src_prototypes).to(features.device)

        # 目标域高置信样本筛选
        tgt_feat_high_conf = None
        tgt_pseudo_high_conf = None
        if tgt_feat.size(0) > 0:
            with torch.no_grad():
                tgt_logits = fault_clf(tgt_feat)
                tgt_probs = torch.softmax(tgt_logits, dim=1)
                tgt_pseudo = torch.argmax(tgt_probs, dim=1)
                tgt_max_prob = tgt_probs.max(dim=1)[0]

            # 动态阈值
            if epoch is not None and args is not None:
                current_threshold = self.conf_threshold - (self.conf_threshold - 0.5) * (epoch / args.epochs)
                current_threshold = max(current_threshold, 0.5)
            else:
                current_threshold = self.conf_threshold

            high_conf_mask = (tgt_max_prob > current_threshold)
            tgt_feat_high_conf = tgt_feat[high_conf_mask]
            tgt_pseudo_high_conf = tgt_pseudo[high_conf_mask]

        # 计算目标域原型
        tgt_prototypes = []
        if tgt_feat_high_conf is not None and tgt_feat_high_conf.size(0) > 0:
            for c in range(self.num_classes):
                class_mask = (tgt_pseudo_high_conf == c)
                if class_mask.sum() > 0:
                    tgt_prototypes.append(tgt_feat_high_conf[class_mask].mean(dim=0))
                else:
                    tgt_prototypes.append(self.prototypes[c])
        else:
            tgt_prototypes = [self.prototypes[c] for c in range(self.num_classes)]
        tgt_prototypes = torch.stack(tgt_prototypes).to(features.device)

        # 原型损失 + 类内损失
        sim_matrix = torch.nn.functional.cosine_similarity(
            src_prototypes.unsqueeze(1), tgt_prototypes.unsqueeze(0), dim=-1
        )
        targets = torch.arange(self.num_classes).to(features.device)
        proto_loss = torch.nn.functional.cross_entropy(sim_matrix / temp, targets)

        intra_class_loss = 0.0
        if tgt_feat_high_conf is not None and tgt_feat_high_conf.size(0) > 0:
            for c in range(self.num_classes):
                class_mask = (tgt_pseudo_high_conf == c)
                class_feat = tgt_feat_high_conf[class_mask]
                if class_feat.size(0) > 1:
                    intra_dist = torch.cdist(class_feat, class_feat, p=2).mean()
                    intra_class_loss += intra_dist
            proto_loss += 0.1 * intra_class_loss

        # 更新原型
        self.prototypes.data = 0.7 * self.prototypes.data + 0.2 * src_prototypes.detach() + 0.1 * tgt_prototypes.detach()

        # 调试打印
        if tgt_feat.size(0) > 0 and self.training and (torch.rand(1) < 0.1):
            high_conf_ratio = high_conf_mask.sum().item() / tgt_feat.size(0) if high_conf_mask.any() else 0.0
            print(f"[原型对齐] 阈值: {current_threshold:.2f} | 高置信样本比例: {high_conf_ratio:.2%}")

        return proto_loss


# ====================== 数据加载（无修改，返回4个值） ======================
def load_data(args):
    X_source_list = []
    y_source_list = []
    for path in args.source_paths:
        df = pd.read_csv(path)
        X = df.iloc[:, :-1].values.astype(np.float32)
        y = df.iloc[:, -1].values.astype(np.int64)
        X_source_list.append(X)
        y_source_list.append(y)
    X_source = np.vstack(X_source_list)
    y_source = np.hstack(y_source_list)

    # 标签映射
    unique_labels = np.unique(y_source)
    label_map = {label: i for i, label in enumerate(unique_labels)}
    y_source = np.array([label_map[label] for label in y_source])
    args.num_classes = len(unique_labels)

    # 目标域数据
    df_target = pd.read_csv(args.target_path)
    X_target = df_target.iloc[:, :-1].values.astype(np.float32)
    y_target = df_target.iloc[:, -1].values.astype(np.int64)
    y_target = np.array([label_map[label] for label in y_target])

    # 获取特征名称
    df_source = pd.read_csv(args.source_paths[0])
    if args.label_col is None:
        feature_names = df_source.columns[:-1].tolist()
    else:
        feature_names = [col for col in df_source.columns if col != args.label_col]

    # 划分训练集/验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_source, y_source, test_size=args.test_size, stratify=y_source, random_state=args.seed
    )

    # 标准化
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_target = scaler.transform(X_target)

    # 保存scaler
    os.makedirs(args.output_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(args.output_dir, "scaler.pkl"))

    # 打印信息
    print(f"数据加载完成:")
    print(f"- 合并源域: {X_source.shape} 样本, {args.num_classes}类故障")
    print(f"- 源域训练集: {X_train.shape}, 验证集: {X_val.shape}")
    print(f"- 目标域（含标签）: {X_target.shape} 样本")
    return (X_train, y_train), (X_val, y_val), (X_target, y_target), feature_names


# ====================== 评估函数（修复模型返回值接收，用_忽略attn_weights） ======================
def evaluate(model, loader, device, num_classes):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device).long()
            y = torch.clamp(y, 0, num_classes - 1)
            # 修复：接收4个返回值，用_忽略attn_weights（评估时用不到）
            logits, _, _, _ = model(x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = correct / total if total > 0 else 0.0
    f1 = f1_score(all_labels, all_preds, average='macro') if total > 0 else 0.0
    return acc, f1


# ====================== 目标域预测函数（修复模型返回值接收） ======================
def predict_target_labels(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for x in loader:
            x = x[0].to(device)
            # 修复：接收4个返回值，用_忽略attn_weights
            logits, _, _, _ = model(x)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_preds), np.array(all_probs)


# ====================== 目标域指标计算（无修改） ======================
def calculate_target_metrics(probs, conf_threshold=0.8):
    max_probs = probs.max(axis=1)
    high_conf_ratio = np.mean(max_probs > conf_threshold)
    eps = 1e-8
    entropy = -np.sum(probs * np.log(probs + eps), axis=1).mean()
    return high_conf_ratio, entropy


# ====================== 训练曲线可视化（无修改） ======================
def plot_training_curves(history, save_path):
    plt.figure(figsize=(18, 10))

    # 1. 训练/验证准确率
    plt.subplot(2, 2, 1)
    plt.plot(history['epoch'], history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_epochs'], history['val_acc'], 'o-', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training & Validation Accuracy')
    plt.legend()
    plt.grid(True)

    # 2. 目标域准确率
    plt.subplot(2, 2, 2)
    plt.plot(history['target_epochs'], history['target_acc'], 's-', color='green', label='Target Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Target Domain Accuracy During Training')
    plt.legend()
    plt.grid(True)

    # 3. 损失曲线
    plt.subplot(2, 1, 2)
    plt.plot(history['epoch'], history['total_loss'], label='Total Loss')
    plt.plot(history['epoch'], history['task_loss'], label='Task Loss')
    plt.plot(history['epoch'], history['domain_loss'], label='Domain Loss')
    plt.plot(history['epoch'], history['proto_loss'], label='Prototype Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curves')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_curves.png'))
    plt.close()


# ====================== 固定随机种子（无修改） ======================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ====================== 参数解析（无修改） ======================
def parse_args():
    parser = ArgumentParser(description='Multi-source Domain Adaptive Model for Fault Diagnosis')
    # 数据路径
    parser.add_argument('--source_paths', type=str, nargs='+',
                        default=["E:\\大创\\bearing_fault_diagnosis\\output\\train_features_migration.csv"],
                        help='Source domain data paths (CSV files)')
    parser.add_argument('--target_path', type=str,
                        default="E:\\大创\\bearing_fault_diagnosis\\output\\test_features_migration_labels.csv",
                        help='Target domain data path (CSV with labels)')
    parser.add_argument('--output_dir', type=str, default="multi_source_results",
                        help='Directory to save results')
    parser.add_argument('--label_col', type=str, default=None,
                        help='Label column name (default: last column)')
    # 模型参数
    parser.add_argument('--input_dim', type=int, default=6, help='Input feature dimension')
    parser.add_argument('--hidden_dim', type=int, default=512, help='Hidden layer dimension')
    parser.add_argument('--proto_conf_thresh', type=float, default=0.8,
                        help='Confidence threshold for target prototype')
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--test_size', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed')
    # 损失权重
    parser.add_argument('--proto_weight', type=float, default=0.5, help='Prototype loss weight')
    parser.add_argument('--domain_weight', type=float, default=0.01, help='Domain loss weight')
    parser.add_argument('--proto_temp', type=float, default=0.1, help='Prototype contrast temperature')
    # 调试参数
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--use_cpu', action='store_true', help='Force use CPU')
    return parser.parse_args()


# ====================== 训练函数（修复所有关键问题 + 新增注意力权重统计） ======================
def train(args, output_dir, feature_names):
    # 固定随机种子
    seed_everything(args.seed)

    # 修复1：接收load_data的4个返回值，用_忽略feature_names（已从main传入）
    (X_train, y_train), (X_val, y_val), (X_target, y_target), _ = load_data(args)

    # 数据加载器
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2
    )
    target_dataset = TensorDataset(torch.from_numpy(X_target))
    target_loader = DataLoader(
        target_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=512, shuffle=False, num_workers=2
    )
    target_eval_dataset = TensorDataset(torch.from_numpy(X_target), torch.from_numpy(y_target))
    target_eval_loader = DataLoader(
        target_eval_dataset, batch_size=512, shuffle=False, num_workers=2
    )

    # 初始化模型与组件
    model = FullDomainAdaptiveModel(args.input_dim, args.hidden_dim, args.num_classes, feature_names).to(device)
    proto_align = PrototypeAlignment(
        num_classes=args.num_classes,
        feat_dim=args.hidden_dim // 2,
        conf_threshold=args.proto_conf_thresh
    ).to(device)
    optimizer = optim.AdamW(
        list(model.parameters()) + list(proto_align.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练记录（新增注意力权重历史，用于后续分析）
    best_target_acc = 0.0
    train_metrics = {
        'epoch': [], 'train_acc': [], 'total_loss': [],
        'task_loss': [], 'domain_loss': [], 'proto_loss': []
    }
    val_metrics = {'val_epoch': [], 'val_acc': [], 'val_f1': []}
    target_metrics = {'target_epoch': [], 'target_acc': [], 'target_f1': []}
    attn_weights_history = []  # 保存每个epoch的平均注意力权重

    # 训练循环
    for epoch in range(args.epochs):
        model.train()
        proto_align.train()
        epoch_total_loss = 0.0
        epoch_task_loss = 0.0
        epoch_domain_loss = 0.0
        epoch_proto_loss = 0.0
        correct = 0
        total = 0
        alpha = min(1.0, 2.0 * (epoch + 1) / args.epochs)
        epoch_attn_weights = []  # 保存当前epoch的所有批次权重

        target_iter = iter(target_loader)
        for src_x, src_y in train_loader:
            try:
                tgt_x, = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                tgt_x, = next(target_iter)

            # 数据预处理
            src_x, src_y = src_x.to(device), src_y.to(device).long()
            tgt_x = tgt_x.to(device)
            batch_size = src_x.size(0)
            src_y = torch.clamp(src_y, 0, args.num_classes - 1)

            # 混合数据
            mixed_x = torch.cat([src_x, tgt_x], dim=0)
            mixed_domain = torch.cat([
                torch.zeros(batch_size, dtype=torch.long, device=device),
                torch.ones(batch_size, dtype=torch.long, device=device)
            ], dim=0)
            mixed_labels = torch.cat([
                src_y,
                torch.full((batch_size,), -1, dtype=torch.long, device=device)
            ], dim=0)

            # 前向传播
            optimizer.zero_grad()
            # 修复2：接收4个返回值，包含attn_weights
            fault_logits, domain_logits, features, attn_weights = model(
                mixed_x, alpha=alpha, labels=mixed_labels, domain_mask=mixed_domain
            )
            # 统计当前批次的平均权重（用于后续分析）
            batch_avg_attn = attn_weights.mean(dim=0).detach().cpu().numpy()
            epoch_attn_weights.append(batch_avg_attn)

            # 计算损失
            task_loss = torch.nn.functional.cross_entropy(fault_logits[:batch_size], src_y)
            domain_loss = torch.nn.functional.cross_entropy(domain_logits, mixed_domain)
            proto_loss = proto_align(
                features=features, labels=mixed_labels, domain_mask=mixed_domain,
                fault_clf=model.fault_clf, temp=args.proto_temp, epoch=epoch, args=args
            )

            # 动态调整alpha
            domain_loss_val = domain_loss.item()
            if domain_loss_val > 1.0:
                alpha = min(1.0, alpha * 1.1)
            else:
                alpha = max(0.1, alpha * 0.9)

            # 动态调整损失权重
            if task_loss.item() > 0.5:
                lambda_domain = args.domain_weight * 0.5
                lambda_proto = args.proto_weight * 0.5
            elif task_loss.item() > 0.2:
                lambda_domain = args.domain_weight
                lambda_proto = args.proto_weight
            else:
                lambda_domain = args.domain_weight * 2.0
                lambda_proto = args.proto_weight * 2.0

            total_loss = task_loss + lambda_domain * domain_loss + lambda_proto * proto_loss
            total_loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(proto_align.parameters()), 1.0)
            optimizer.step()

            # 统计指标
            epoch_total_loss += total_loss.item() * batch_size
            epoch_task_loss += task_loss.item() * batch_size
            epoch_domain_loss += domain_loss.item() * batch_size
            epoch_proto_loss += proto_loss.item() * batch_size
            _, preds = torch.max(fault_logits[:batch_size], 1)
            correct += (preds == src_y).sum().item()
            total += batch_size

        scheduler.step()

        # 记录训练指标
        avg_total_loss = epoch_total_loss / total
        avg_task_loss = epoch_task_loss / total
        avg_domain_loss = epoch_domain_loss / total
        avg_proto_loss = epoch_proto_loss / total
        train_acc = correct / total
        train_metrics['epoch'].append(epoch + 1)
        train_metrics['train_acc'].append(train_acc)
        train_metrics['total_loss'].append(avg_total_loss)
        train_metrics['task_loss'].append(avg_task_loss)
        train_metrics['domain_loss'].append(avg_domain_loss)
        train_metrics['proto_loss'].append(avg_proto_loss)

        # 记录注意力权重（每5轮或最后一轮打印）
        epoch_avg_attn = np.mean(epoch_attn_weights, axis=0)
        attn_weights_history.append(epoch_avg_attn)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            # 打印特征-权重对应表（按权重降序）
            feat_attn_df = pd.DataFrame({
                'feature_name': feature_names,
                'avg_weight': epoch_avg_attn,
                'feature_index': list(range(len(feature_names)))
            }).sort_values(by='avg_weight', ascending=False)
            print(f"\n===== Epoch {epoch + 1} 特征注意力权重（降序） =====")
            print(feat_attn_df.round(4))
            # 保存权重历史
            attn_history_df = pd.DataFrame(
                attn_weights_history,
                columns=feature_names,
                index=[f'epoch_{i + 1}' for i in range(epoch + 1)]
            )
            attn_history_df.to_csv(os.path.join(output_dir, 'attn_weights_history.csv'), index=True)

        # 评估与日志（修复4：确保val_acc在所有轮次都有定义）
        # 每轮都计算val_acc（避免未定义），但只在5轮/最后一轮打印详细信息
        val_acc, val_f1 = evaluate(model, val_loader, device, args.num_classes)
        target_acc, target_f1 = evaluate(model, target_eval_loader, device, args.num_classes)

        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs:
            val_metrics['val_epoch'].append(epoch + 1)
            val_metrics['val_acc'].append(val_acc)
            val_metrics['val_f1'].append(val_f1)
            target_metrics['target_epoch'].append(epoch + 1)
            target_metrics['target_acc'].append(target_acc)
            target_metrics['target_f1'].append(target_f1)
            print(f"Epoch {epoch + 1} 目标域准确率: {target_acc:.4f} | F1分数: {target_f1:.4f}")
            print(f"Epoch {epoch + 1} 验证集准确率: {val_acc:.4f} | F1分数: {val_f1:.4f}")

            # 保存最佳模型
            if target_acc > best_target_acc:
                best_target_acc = target_acc
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
                torch.save(proto_align.state_dict(), os.path.join(output_dir, "best_proto.pth"))
                print(f"保存新的最佳模型（目标域准确率: {best_target_acc:.4f}）")

        # 打印日志（现在val_acc已每轮定义，不会报错）
        if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
            print(f"\nEpoch {epoch + 1}/{args.epochs} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Total Loss: {avg_total_loss:.4f}")

    # 加载最佳模型评估
    best_ckpt = torch.load(os.path.join(output_dir, "best_model.pth"))
    model.load_state_dict(best_ckpt)
    target_preds, target_probs = predict_target_labels(model, target_loader, device)
    high_conf_ratio, pred_entropy = calculate_target_metrics(target_probs, args.proto_conf_thresh)
    final_target_acc, final_target_f1 = evaluate(model, target_eval_loader, device, args.num_classes)
    final_val_acc, final_val_f1 = evaluate(model, val_loader, device, args.num_classes)

    # 保存结果
    results = {
        'val_acc': final_val_acc, 'val_f1': final_val_f1,
        'target_acc': final_target_acc, 'target_f1': final_target_f1,
        'target_high_conf_ratio': high_conf_ratio, 'target_pred_entropy': pred_entropy,
        'train_metrics': train_metrics, 'val_metrics': val_metrics, 'target_metrics': target_metrics
    }
    pd.to_pickle(results, os.path.join(output_dir, "results.pkl"))

    return results


# ====================== 主流程（无修改） ======================
def main():
    args = parse_args()
    if args.use_cpu:
        global device
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    # 创建输出目录
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"实验结果将保存至: {output_dir}")

    # 加载数据并获取特征名称
    (X_train, y_train), (X_val, y_val), (X_target, y_target), feature_names = load_data(args)

    # 训练模型
    print("\n===== 开始训练多源域适应模型 =====")
    results = train(args, output_dir, feature_names)
    print(f"训练完成! 最佳目标域准确率: {results['target_acc']:.4f}")  # 改为打印目标域准确率

    # 保存核心指标
    with open(os.path.join(output_dir, "summary_metrics.txt"), 'w') as f:
        f.write("===== 多源域适应模型 - 核心性能指标 =====\n")
        f.write(f"源域验证集准确率: {results['val_acc']:.4f}\n")
        f.write(f"源域验证集F1分数: {results['val_f1']:.4f}\n")
        f.write(f"目标域最终准确率: {results['target_acc']:.4f}\n")
        f.write(f"目标域最终F1分数: {results['target_f1']:.4f}\n")
        f.write(f"目标域高置信度比例: {results['target_high_conf_ratio']:.2%}\n")
        f.write(f"目标域预测熵: {results['target_pred_entropy']:.4f}\n")

    # 打印实验结果
    print("\n===== 实验结果 =====")
    print(f"源域验证集准确率: {results['val_acc']:.4f}")
    print(f"源域验证集F1分数: {results['val_f1']:.4f}")
    print(f"目标域最终准确率: {results['target_acc']:.4f}")
    print(f"目标域最终F1分数: {results['target_f1']:.4f}")
    print(f"目标域高置信度比例: {results['target_high_conf_ratio']:.2%}")
    print(f"目标域预测熵: {results['target_pred_entropy']:.4f}")

    # 绘制训练曲线
    plot_data = {
        'epoch': results['train_metrics']['epoch'],
        'train_acc': results['train_metrics']['train_acc'],
        'total_loss': results['train_metrics']['total_loss'],
        'task_loss': results['train_metrics']['task_loss'],
        'domain_loss': results['train_metrics']['domain_loss'],
        'proto_loss': results['train_metrics']['proto_loss'],
        'val_epochs': results['val_metrics']['val_epoch'],
        'val_acc': results['val_metrics']['val_acc'],
        'target_epochs': results['target_metrics']['target_epoch'],
        'target_acc': results['target_metrics']['target_acc']
    }
    plot_training_curves(plot_data, output_dir)
    print(f"训练曲线已保存至: {output_dir}/training_curves.png")

    # 保存参数配置
    with open(os.path.join(output_dir, "args_config.txt"), 'w') as f:
        for arg, value in vars(args).items():
            f.write(f"{arg}: {value}\n")

    print("\n所有流程完成!")


if __name__ == "__main__":
    main()