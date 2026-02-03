"""
工具函数文件
包含CTC解码器、评估指标、可视化等工具函数
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import editdistance


class CTCDecoder:
    """CTC解码器"""
    def __init__(self, charset):
        self.charset = charset
        self.blank_index = len(charset)
    
    def decode(self, outputs):
        """
        解码CTC输出
        
        Args:
            outputs: (seq_len, batch, num_classes)
        Returns:
            decoded_texts: list of str
        """
        # Greedy解码
        _, max_indices = torch.max(outputs, dim=2)  # (seq_len, batch)
        max_indices = max_indices.transpose(0, 1).cpu().numpy()  # (batch, seq_len)
        
        decoded_texts = []
        for indices in max_indices:
            # 移除连续重复和blank
            chars = []
            prev_idx = -1
            for idx in indices:
                if idx != self.blank_index and idx != prev_idx:
                    if idx < len(self.charset):
                        chars.append(self.charset[idx])
                prev_idx = idx
            decoded_texts.append(''.join(chars))
        
        return decoded_texts
    
    def indices_to_text(self, indices):
        """将索引序列转换为文本"""
        # return ''.join([self.charset[idx] for idx in indices if idx < len(self.charset)])
        """将索引序列转换为文本"""
        if isinstance(indices, torch.Tensor):
            if indices.dim() == 0:  # 处理0维标量张量
                idx = indices.item()
                return self.charset[idx] if idx < len(self.charset) else ''
            indices = indices.tolist()
        return ''.join([self.charset[idx] for idx in indices if idx < len(self.charset)])


def calculate_accuracy(predictions, targets):
    """
    计算准确率（完全匹配）
    
    Args:
        predictions: list of str
        targets: list of str
    Returns:
        accuracy: float
    """
    correct = sum(1 for pred, target in zip(predictions, targets) if pred == target)
    total = len(predictions)
    return correct / total if total > 0 else 0.0


def calculate_edit_distance(predictions, targets):
    """
    计算编辑距离（Levenshtein距离）
    
    Args:
        predictions: list of str
        targets: list of str
    Returns:
        avg_distance: float
        normalized_distance: float (0-1之间)
    """
    distances = [editdistance.eval(pred, target) for pred, target in zip(predictions, targets)]
    avg_distance = np.mean(distances)
    
    # 归一化编辑距离
    max_lengths = [max(len(pred), len(target)) for pred, target in zip(predictions, targets)]
    normalized_distances = [d / max_len if max_len > 0 else 0 
                           for d, max_len in zip(distances, max_lengths)]
    normalized_distance = np.mean(normalized_distances)
    
    return avg_distance, normalized_distance


def calculate_precision_recall_f1(predictions, targets):
    """
    计算字符级的精确率、召回率和F1分数
    
    Args:
        predictions: list of str
        targets: list of str
    Returns:
        precision, recall, f1: float
    """
    total_tp = 0  # True Positives
    total_fp = 0  # False Positives
    total_fn = 0  # False Negatives
    
    for pred, target in zip(predictions, targets):
        pred_chars = set(enumerate(pred))
        target_chars = set(enumerate(target))
        
        tp = len(pred_chars & target_chars)
        fp = len(pred_chars - target_chars)
        fn = len(target_chars - pred_chars)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, delta=0, mode='max'):
        """
        Args:
            patience: 容忍的epoch数
            delta: 最小改进量
            mode: 'max' 或 'min'
        """
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model = None
    
    def __call__(self, score, model):
        if self.mode == 'max':
            score = score
        else:
            score = -score
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
    
    def save_checkpoint(self, model):
        """保存最佳模型"""
        self.best_model = model.state_dict()


class AverageMeter:
    """平均值计算器"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def visualize_predictions(images, predictions, targets, save_path=None, num_samples=10):
    """
    可视化预测结果
    
    Args:
        images: (batch, 3, H, W) tensor
        predictions: list of str
        targets: list of str
        save_path: 保存路径
        num_samples: 可视化样本数量
    """
    # 反归一化
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images = images.cpu() * std + mean
    images = torch.clamp(images, 0, 1)
    
    # 转换为numpy
    images = images.numpy()
    
    num_samples = min(num_samples, len(images))
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 2*num_samples))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        image = images[i].transpose(1, 2, 0)  # (H, W, 3)
        
        # 显示图像
        axes[i].imshow(image)
        
        # 添加标题
        pred = predictions[i]
        target = targets[i]
        color = 'green' if pred == target else 'red'
        axes[i].set_title(f"Pred: {pred} | Target: {target}", color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化结果已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(log_file, save_dir=None):
    """
    绘制训练曲线
    
    Args:
        log_file: 日志文件路径
        save_dir: 保存目录
    """
    import pandas as pd
    
    # 读取日志
    df = pd.read_csv(log_file)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 训练损失
    axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 验证损失
    axes[0, 1].plot(df['epoch'], df['val_loss'], label='Val Loss', color='orange')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Validation Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 验证准确率
    axes[1, 0].plot(df['epoch'], df['val_accuracy'], label='Val Accuracy', color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Validation Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 学习率
    if 'learning_rate' in df.columns:
        axes[1, 1].plot(df['epoch'], df['learning_rate'], label='Learning Rate', color='red')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / 'training_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compute_model_complexity(model):
    """
    计算模型复杂度
    
    Args:
        model: PyTorch模型
    Returns:
        dict: 包含参数量、FLOPs等信息
    """
    from thop import profile, clever_format
    
    # 创建示例输入
    dummy_input = torch.randn(1, 3, 32, 128)
    
    # 计算FLOPs和参数量
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")
    
    # 计算模型大小
    param_size = sum(p.numel() for p in model.parameters()) * 4 / (1024 ** 2)  # MB
    
    return {
        'params': params,
        'flops': flops,
        'size_mb': f"{param_size:.2f} MB"
    }


def save_results_to_csv(results, save_path):
    """
    保存结果到CSV文件
    
    Args:
        results: dict，包含各种指标
        save_path: 保存路径
    """
    import pandas as pd
    
    df = pd.DataFrame([results])
    df.to_csv(save_path, index=False)
    print(f"结果已保存到: {save_path}")


def load_model_for_inference(model, checkpoint_path, device='cuda'):
    """
    加载模型用于推理
    
    Args:
        model: 模型实例
        checkpoint_path: 检查点路径
        device: 设备
    Returns:
        model: 加载权重后的模型
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"模型已加载: {checkpoint_path}")
    if 'best_accuracy' in checkpoint:
        print(f"模型准确率: {checkpoint['best_accuracy']:.4f}")
    
    return model


def export_to_onnx(model, onnx_path, input_shape=(1, 3, 32, 128)):
    """
    导出模型为ONNX格式
    
    Args:
        model: PyTorch模型
        onnx_path: ONNX文件保存路径
        input_shape: 输入形状
    """
    dummy_input = torch.randn(*input_shape)
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 3: 'width'},
            'output': {0: 'sequence_length', 1: 'batch_size'}
        }
    )
    
    print(f"ONNX模型已导出: {onnx_path}")


def quantize_model(model, calibration_loader=None):
    """
    量化模型
    
    Args:
        model: PyTorch模型
        calibration_loader: 校准数据加载器（用于静态量化）
    Returns:
        quantized_model: 量化后的模型
    """
    # 动态量化
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear, torch.nn.GRU},
        dtype=torch.qint8
    )
    
    print("模型已量化")
    
    return quantized_model

#专项指标统计
from collections import Counter
GAP = '\0'  # internal gap symbol, not in your charset

def _levenshtein_alignment(gt: str, pred: str):
    """
    Return aligned_gt, aligned_pred using DP shortest-edit alignment.
    GAP is used for insert/delete. Counts substitutions only when both != GAP.
    """
    n, m = len(gt), len(pred)
    dp = [[0]*(m+1) for _ in range(n+1)]
    op = [[None]*(m+1) for _ in range(n+1)]

    for i in range(1, n+1):
        dp[i][0] = i
        op[i][0] = "del"
    for j in range(1, m+1):
        dp[0][j] = j
        op[0][j] = "ins"

    for i in range(1, n+1):
        gi = gt[i-1]
        for j in range(1, m+1):
            pj = pred[j-1]
            cost = 0 if gi == pj else 1
            cand = [
                (dp[i-1][j] + 1, "del"),
                (dp[i][j-1] + 1, "ins"),
                (dp[i-1][j-1] + cost, "match" if cost == 0 else "sub"),
            ]
            dp[i][j], op[i][j] = min(cand, key=lambda x: x[0])

    ag, ap = [], []
    i, j = n, m
    while i > 0 or j > 0:
        action = op[i][j]
        if action in ("match", "sub"):
            ag.append(gt[i-1]); ap.append(pred[j-1])
            i -= 1; j -= 1
        elif action == "del":
            ag.append(gt[i-1]); ap.append(GAP)
            i -= 1
        else:  # ins
            ag.append(GAP); ap.append(pred[j-1])
            j -= 1

    ag.reverse(); ap.reverse()
    return ag, ap  # list of chars

def occurrence_metrics(pred_texts, gt_texts, chars=('.', '-')):
    """
    Occurrence-level precision/recall/F1 for key chars.
    TP = sum_i min(count_gt, count_pred), FP/FN by count difference.
    """
    out = {}
    for ch in chars:
        tp = fp = fn = 0
        for p, g in zip(pred_texts, gt_texts):
            cp = p.count(ch)
            cg = g.count(ch)
            tp += min(cp, cg)
            fp += max(0, cp - cg)
            fn += max(0, cg - cp)
        prec = tp / (tp + fp + 1e-12)
        rec  = tp / (tp + fn + 1e-12)
        f1   = 2 * prec * rec / (prec + rec + 1e-12)
        out[ch] = {"tp": tp, "fp": fp, "fn": fn, "p": prec, "r": rec, "f1": f1}
    return out

def confusion_metrics(pred_texts, gt_texts,
                      confusion_pairs=(('8','0'), ('5','6'), ('9','0'), ('7','1')),
                      ignore_chars=(' ',)):
    """
    Alignment-level directional substitution rates for confusion pairs.
    - align with shortest-edit path
    - count substitutions only when both aligned chars are not GAP and not equal
    - ignore certain gt chars (e.g., space) from denominators to reduce noise
    """
    sub = Counter()       # (gt_char, pred_char) -> count
    gt_cnt = Counter()    # gt_char -> count (on aligned gt, excluding GAP)

    for p, g in zip(pred_texts, gt_texts):
        ag, ap = _levenshtein_alignment(g, p)
        for gch, pch in zip(ag, ap):
            if gch != GAP:
                if gch not in ignore_chars:
                    gt_cnt[gch] += 1
            if gch != GAP and pch != GAP and gch != pch:
                sub[(gch, pch)] += 1

    out = {}
    # directional rates
    for a, b in confusion_pairs:
        out[f"{a}->{b}"] = sub[(a, b)] / (gt_cnt[a] + 1e-12)
        out[f"{b}->{a}"] = sub[(b, a)] / (gt_cnt[b] + 1e-12)

    # aggregate confusion error across pairs
    num = 0
    den = 0
    for a, b in confusion_pairs:
        num += sub[(a, b)] + sub[(b, a)]
        den += gt_cnt[a] + gt_cnt[b]
    out["conf_err"] = num / (den + 1e-12)

    # optionally return raw counts for making tables/figures
    out["_sub_counts"] = sub
    out["_gt_counts"] = gt_cnt
    return out

def compute_special_metrics(pred_texts, gt_texts):
    """
    Convenience wrapper: returns dict with dot/neg occurrence + confusion rates.
    """
    occ = occurrence_metrics(pred_texts, gt_texts, chars=('.', '-'))
    conf = confusion_metrics(pred_texts, gt_texts)

    # flatten output for logging
    res = {
        "dot_p_occ": occ['.']["p"], "dot_r_occ": occ['.']["r"], "dot_f1_occ": occ['.']["f1"],
        "neg_p_occ": occ['-']["p"], "neg_r_occ": occ['-']["r"], "neg_f1_occ": occ['-']["f1"],
        "conf_err": conf["conf_err"],
    }
    # add directional confusion rates
    for k, v in conf.items():
        if "->" in k:
            res[f"conf_{k}"] = v
    return res, occ, conf


# if __name__ == '__main__':
#     # 测试工具函数
#     print("测试CTC解码器...")
#
#     charset = '0123456789.-E '
#     decoder = CTCDecoder(charset)
#
#     # 创建示例输出
#     seq_len, batch, num_classes = 10, 2, len(charset) + 1
#     outputs = torch.randn(seq_len, batch, num_classes)
#
#     decoded = decoder.decode(outputs)
#     print(f"解码结果: {decoded}")
#
#     # 测试评估指标
#     predictions = ['12.34', '56.78', '90.12']
#     targets = ['12.34', '56.79', '90.12']
#
#     accuracy = calculate_accuracy(predictions, targets)
#     print(f"\n准确率: {accuracy:.4f}")
#
#     avg_dist, norm_dist = calculate_edit_distance(predictions, targets)
#     print(f"平均编辑距离: {avg_dist:.2f}")
#     print(f"归一化编辑距离: {norm_dist:.4f}")
#
#     precision, recall, f1 = calculate_precision_recall_f1(predictions, targets)
#     print(f"精确率: {precision:.4f}")
#     print(f"召回率: {recall:.4f}")
#     print(f"F1分数: {f1:.4f}")
