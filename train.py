"""
改进的训练策略 V3
基于错误分析的深度优化版本

主要改进：
1. 类别加权CTC损失 - 对低准确率字符加权（-、7、9、5、.）
2. Focal CTC损失 - 关注难例
3. 改进的混合训练策略
4. 更好的学习率调度
5. 移动平均早停（解决验证集小导致的波动问题）

使用方法：
python improved_training_v3.py --strategy [simple|mixed|focal]
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from pathlib import Path
from collections import deque
import json

from config import Config
from model import create_model
from dataset import (
    create_dataloader, create_mixed_dataloader,
    MeterDataset, collate_fn, create_train_transform, create_val_transform
)
# from model_v2 import create_enhanced_model
from utils import CTCDecoder, calculate_accuracy, AverageMeter, compute_special_metrics


class WeightedCTCLoss(nn.Module):
    """
    加权CTC损失
    对低准确率字符进行加权，提高其在训练中的重要性

    基于错误分析：
    - `-` : 84.2% 准确率 → 权重 2.0
    - `7` : 87.1% 准确率 → 权重 1.5
    - `9` : 88.8% 准确率 → 权重 1.5
    - `5` : 89.2% 准确率 → 权重 1.3
    - `.` : 91.9% 准确率 → 权重 1.3
    """

    def __init__(self, blank_index, charset, char_weights=None):
        super().__init__()
        self.blank_index = blank_index
        self.charset = charset

        # 默认字符权重（基于错误分析）
        if char_weights is None:
            # self.char_weights = {
            #     '-': 2.0,  # 84.2% 准确率
            #     '7': 1.5,  # 87.1% 准确率
            #     '9': 1.5,  # 88.8% 准确率
            #     '5': 1.3,  # 89.2% 准确率
            #     '.': 1.3,  # 91.9% 准确率
            #     '8': 1.2,  # 易混淆
            #     '0': 1.2,  # 易混淆
            #     '4': 1.2,  # 易混淆
            #     '1': 1.2,  # 易混淆
            # }
            self.char_weights = {
                '-': 1.3,  # 降低权重（样本少）
                '.': 1.5,  # 提高权重（样本多但准确率低）
                '7': 1.7,  # 降低权重
                '9': 1.5,
                '5': 1.9,
                '8': 1.2,
                '0': 1.2,
            }
        else:
            self.char_weights = char_weights

        self.ctc_loss = nn.CTCLoss(blank=blank_index, zero_infinity=True, reduction='none')

    def forward(self, outputs, targets, input_lengths, target_lengths):
        """
        计算加权CTC损失
        """
        # Log softmax
        # print("计算加权CTC损失")
        log_probs = F.log_softmax(outputs, dim=2)

        # 确保在正确设备和类型
        targets = targets.cpu().long()
        input_lengths = input_lengths.cpu().long()
        target_lengths = target_lengths.cpu().long()

        # 确保 input_length >= target_length
        batch_size = input_lengths.size(0)
        for i in range(batch_size):
            if input_lengths[i] < target_lengths[i]:
                input_lengths[i] = target_lengths[i]

        # 计算每个样本的CTC损失（不聚合）
        losses = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # 计算每个样本的权重（基于包含的字符）
        sample_weights = self._compute_sample_weights(targets, target_lengths)
        sample_weights = sample_weights.to(losses.device)

        # 加权平均
        weighted_loss = (losses * sample_weights).sum() / sample_weights.sum()

        # 安全检查
        if torch.isnan(weighted_loss) or torch.isinf(weighted_loss):
            return torch.tensor(0.0, device=outputs.device, requires_grad=True)

        return weighted_loss

    def _compute_sample_weights(self, targets, target_lengths):
        """
        计算每个样本的权重
        包含更多低准确率字符的样本获得更高权重
        """
        batch_size = target_lengths.size(0)
        weights = torch.ones(batch_size)

        start = 0
        for i, length in enumerate(target_lengths):
            end = start + length.item()
            sample_targets = targets[start:end]

            # 计算该样本的权重（所有字符权重的平均）
            sample_weight = 1.0
            for idx in sample_targets:
                idx = idx.item()
                if idx < len(self.charset):
                    char = self.charset[idx]
                    if char in self.char_weights:
                        sample_weight = max(sample_weight, self.char_weights[char])

            weights[i] = sample_weight
            start = end

        return weights


class FocalCTCLoss(nn.Module):
    """
    Focal CTC损失
    关注难例，降低简单样本的权重

    L_focal = (1 - p_t)^gamma * L_ctc
    """

    def __init__(self, blank_index, gamma=2.0, alpha=0.25):
        super().__init__()
        self.blank_index = blank_index
        self.gamma = gamma
        self.alpha = alpha
        self.ctc_loss = nn.CTCLoss(blank=blank_index, zero_infinity=True, reduction='none')

    def forward(self, outputs, targets, input_lengths, target_lengths):
        """
        计算Focal CTC损失
        """
        # Log softmax
        # print("计算Focal CTC损失")
        log_probs = F.log_softmax(outputs, dim=2)
        probs = F.softmax(outputs, dim=2)

        # 确保在正确设备和类型
        targets = targets.cpu().long()
        input_lengths = input_lengths.cpu().long()
        target_lengths = target_lengths.cpu().long()

        # 确保 input_length >= target_length
        batch_size = input_lengths.size(0)
        for i in range(batch_size):
            if input_lengths[i] < target_lengths[i]:
                input_lengths[i] = target_lengths[i]

        # 计算每个样本的CTC损失
        losses = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # 计算调制因子（使用损失作为难度指标）
        # 损失越大，样本越难，权重越高
        with torch.no_grad():
            # 归一化损失到 [0, 1]
            max_loss = losses.max()
            min_loss = losses.min()
            if max_loss > min_loss:
                normalized_losses = (losses - min_loss) / (max_loss - min_loss)
            else:
                normalized_losses = torch.zeros_like(losses)

            # Focal权重
            focal_weights = (normalized_losses) ** self.gamma
            focal_weights = focal_weights + 0.1  # 避免权重过小

        # 应用Focal权重
        focal_loss = (self.alpha * focal_weights * losses).mean()

        # 安全检查
        if torch.isnan(focal_loss) or torch.isinf(focal_loss):
            return torch.tensor(0.0, device=outputs.device, requires_grad=True)

        return focal_loss


class MovingAverageEarlyStopping:
    """
    移动平均早停机制
    解决验证集小导致的准确率波动问题

    使用最近N个epoch的移动平均来判断是否改进
    """

    def __init__(self, patience=10, min_delta=0.001, mode='max', window_size=5):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.window_size = window_size

        self.counter = 0
        self.best_score = None
        self.best_avg_score = None
        self.early_stop = False
        self.best_model_state = None

        # 移动平均窗口
        self.score_history = deque(maxlen=window_size)

    def __call__(self, score, model):
        # 添加到历史
        self.score_history.append(score)

        # 计算移动平均
        avg_score = sum(self.score_history) / len(self.score_history)

        if self.mode == 'max':
            improved = self.best_avg_score is None or avg_score > self.best_avg_score + self.min_delta
        else:
            improved = self.best_avg_score is None or avg_score < self.best_avg_score - self.min_delta

        # 同时检查当前分数是否是历史最佳
        is_best_single = self.best_score is None or (
                (self.mode == 'max' and score > self.best_score) or
                (self.mode == 'min' and score < self.best_score)
        )

        if is_best_single:
            self.best_score = score
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if improved:
            self.best_avg_score = avg_score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def restore_best_model(self, model):
        """恢复最佳模型"""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)


# 1. 自适应字符加权CTC损失（最重要！）
# ============================================================================

class AdaptiveWeightedCTCLoss(nn.Module):
    """
    自适应加权CTC损失

    根据字符历史准确率动态调整权重，重点优化低准确率字符

    使用方法：
        criterion = AdaptiveWeightedCTCLoss(config.BLANK_INDEX, config.CHARSET)
        loss = criterion(outputs, targets, input_lengths, target_lengths)
    """

    def __init__(self, blank_index, charset):
        super().__init__()
        self.blank_index = blank_index
        self.charset = charset
        self.ctc_loss = nn.CTCLoss(blank=blank_index, zero_infinity=True, reduction='none')

        # 字符权重（基于你的训练日志）
        # 准确率越低，权重越高
        self.char_weights = {
            '4': 3.5,  # 78-81% → 最高权重
            '6': 3.2,  # 73-76% → 次高权重
            '9': 1.8,  # 87-89%
            '.': 1.5,  # 小数点
            '0': 1.3,
            '3': 1.3,
            '8': 1.3,
        }

        self.default_weight = 1.0

        print("\n" + "=" * 80)
        print("使用自适应字符加权CTC损失")
        print("字符权重:")
        for char, weight in sorted(self.char_weights.items(),
                                   key=lambda x: x[1], reverse=True):
            print(f"  '{char}': {weight:.1f}x")
        print("=" * 80 + "\n")

    def forward(self, outputs, targets, input_lengths, target_lengths):
        """
        前向传播

        Args:
            outputs: (T, N, C) - 模型输出
            targets: (sum(target_lengths),) - 目标序列（拼接）
            input_lengths: (N,) - 每个样本的输入长度
            target_lengths: (N,) - 每个样本的目标长度

        Returns:
            loss: 标量损失
        """
        # Log softmax
        log_probs = F.log_softmax(outputs, dim=2)

        # 确保在CPU上并且是long类型
        targets = targets.cpu().long()
        input_lengths = input_lengths.cpu().long()
        target_lengths = target_lengths.cpu().long()

        # 确保 input_length >= target_length
        batch_size = input_lengths.size(0)
        for i in range(batch_size):
            if input_lengths[i] < target_lengths[i]:
                input_lengths[i] = target_lengths[i]

        # 计算每个样本的CTC损失
        losses = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

        # 计算每个样本的权重
        weights = []
        target_start = 0

        for i, length in enumerate(target_lengths):
            # 获取该样本的目标序列
            target_seq = targets[target_start:target_start + length]
            target_start += length

            # 计算该样本的权重（取所有字符权重的最大值）
            sample_weight = self.default_weight

            for idx in target_seq:
                if idx < len(self.charset):  # 确保索引有效
                    char = self.charset[idx.item()]
                    if char in self.char_weights:
                        # 取最大权重（有一个低准确率字符就重点关注）
                        sample_weight = max(sample_weight, self.char_weights[char])

            weights.append(sample_weight)

        # 转为tensor
        weights = torch.tensor(weights, device=losses.device, dtype=losses.dtype)

        # 加权平均
        weighted_loss = (losses * weights).sum() / weights.sum()

        return weighted_loss

class ImprovedTrainerV3:
    """改进的训练器 V3"""

    def __init__(self, model, config, loss_type='weighted'):
        self.model = model
        self.config = config
        self.device = config.DEVICE

        # 选择损失函数
        if loss_type == 'weighted':
            self.criterion = WeightedCTCLoss(config.BLANK_INDEX, config.CHARSET)
            print("使用加权CTC损失")
        elif loss_type == 'focal':
            self.criterion = FocalCTCLoss(config.BLANK_INDEX, gamma=2.0, alpha=0.25)
            print("使用Focal CTC损失")
        else:
            self.criterion = nn.CTCLoss(blank=config.BLANK_INDEX, zero_infinity=True)
            print("使用标准CTC损失")

        self.decoder = CTCDecoder(config.CHARSET)

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }

    def train_epoch(self, loader, optimizer, scheduler=None):
        """训练一个epoch"""
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for batch in loader:
            if len(batch) == 4:
                images, targets, lengths, _ = batch
            else:
                images, targets, lengths = batch

            images = images.to(self.device)
            outputs = self.model(images)

            seq_len = outputs.size(0)
            batch_size = outputs.size(1)
            input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long)

            loss = self.criterion(outputs, targets, input_lengths, lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRAD_CLIP)
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            # 计算准确率
            with torch.no_grad():
                predictions = self.decoder.decode(outputs)
                target_texts = self._decode_targets(targets, lengths)
                acc = calculate_accuracy(predictions, target_texts)

            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(acc, batch_size)

        return loss_meter.avg, acc_meter.avg

    def validate(self, loader):
        """验证"""
        self.model.eval()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in loader:
                if len(batch) == 4:
                    images, targets, lengths, _ = batch
                else:
                    images, targets, lengths = batch

                images = images.to(self.device)
                outputs = self.model(images)

                seq_len = outputs.size(0)
                batch_size = outputs.size(1)
                input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long)

                # 使用简单CTC损失计算验证损失
                ctc_loss = nn.CTCLoss(blank=self.config.BLANK_INDEX, zero_infinity=True)
                log_probs = F.log_softmax(outputs, dim=2)
                loss = ctc_loss(log_probs, targets.cpu().long(),
                                input_lengths.cpu().long(), lengths.cpu().long())

                predictions = self.decoder.decode(outputs)
                target_texts = self._decode_targets(targets, lengths)
                acc = calculate_accuracy(predictions, target_texts)
                # special, occ, conf = compute_special_metrics(predictions, target_texts)
                # print(special)

                all_predictions.extend(predictions)
                all_targets.extend(target_texts)

                loss_meter.update(loss.item(), batch_size)
                acc_meter.update(acc, batch_size)

        return loss_meter.avg, acc_meter.avg, all_predictions, all_targets

    def _decode_targets(self, targets, lengths):
        """解码目标文本"""
        target_texts = []
        start = 0
        for length in lengths:
            end = start + length.item()
            target_texts.append(self.decoder.indices_to_text(targets[start:end]))
            start = end
        return target_texts

    def analyze_errors(self, predictions, targets):
        """
        分析错误类型
        返回字符级别的准确率统计
        """
        char_stats = {}

        for pred, target in zip(predictions, targets):
            for i, t_char in enumerate(target):
                if t_char not in char_stats:
                    char_stats[t_char] = {'correct': 0, 'total': 0}

                char_stats[t_char]['total'] += 1

                if i < len(pred) and pred[i] == t_char:
                    char_stats[t_char]['correct'] += 1

        # 计算准确率
        for char in char_stats:
            total = char_stats[char]['total']
            correct = char_stats[char]['correct']
            char_stats[char]['accuracy'] = correct / total if total > 0 else 0

        return char_stats

    def save_checkpoint(self, filename, epoch, optimizer, accuracy, extra_info=None):
        """保存检查点"""
        checkpoint_path = Path(self.config.CHECKPOINT_DIR) / filename
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'accuracy': accuracy,
            'history': self.history
        }
        if extra_info:
            checkpoint.update(extra_info)
        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, filename):
        """加载检查点"""
        checkpoint_path = Path(self.config.CHECKPOINT_DIR) / filename
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ 已加载模型: {filename} (Acc: {checkpoint['accuracy']:.4f})")
            return checkpoint['accuracy']
        else:
            print(f"⚠️ 检查点不存在: {filename}")
            return 0.0

    # =====================================================
    # 策略1: 简单两阶段训练（使用加权损失）
    # =====================================================
    def train_simple_two_stage(self, syn_train_loader, syn_val_loader,
                               real_train_loader, real_val_loader):
        """
        简单两阶段训练（使用加权CTC损失）
        """
        print("\n" + "=" * 80)
        print("策略: 合成预训练（标准 CTC）→ 真实微调（标准 CTC）")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        print("\n" + "-" * 60)
        print("Stage 1: 合成数据预训练")
        print("-" * 60)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-3, epochs=80, steps_per_epoch=len(syn_train_loader)
        )
        early_stopping = MovingAverageEarlyStopping(patience=10, mode='max', window_size=3)

        for epoch in range(80):
            train_loss, train_acc = self.train_epoch(syn_train_loader, optimizer, scheduler)
            val_loss, val_acc, _, _ = self.validate(syn_val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/80 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage1_E3.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage1_acc = early_stopping.best_score
        print(f"\n✅ Stage 1 完成，最佳准确率: {stage1_acc:.4f}")

        # ===== Stage 2: 真实数据微调 =====
        print("\n" + "-" * 60)
        print("Stage 2: 真实数据微调")
        print("-" * 60)

        # 冻结部分层
        for param in self.model.stage1.parameters():
            param.requires_grad = False
        # for param in self.model.stage2.parameters():
        #     param.requires_grad = False

        # 使用更小的学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=5e-5, weight_decay=1e-4  # 降低学习率
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        early_stopping = MovingAverageEarlyStopping(patience=15, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage2_E3.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 字符准确率:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5:  # 只显示样本数>=5的字符
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score

        return stage1_acc, stage2_acc

    def train_E2_two_stage(self, syn_train_loader, syn_val_loader,
                               real_train_loader, real_val_loader):
        """
        简单两阶段训练（使用加权CTC损失）
        """
        print("\n" + "=" * 80)
        print("策略: 合成预训练（标准 CTC）→ 真实微调（标准 CTC）")
        print("策略: 小数点多样式渲染 + 小数点专项退化增强”）")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        print("\n" + "-" * 60)
        print("Stage 1: 合成数据预训练")
        print("-" * 60)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-3, epochs=80, steps_per_epoch=len(syn_train_loader)
        )
        early_stopping = MovingAverageEarlyStopping(patience=10, mode='max', window_size=3)

        for epoch in range(80):
            train_loss, train_acc = self.train_epoch(syn_train_loader, optimizer, scheduler)
            val_loss, val_acc, _, _ = self.validate(syn_val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/80 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage1_E1.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage1_acc = early_stopping.best_score
        print(f"\n✅ Stage 1 完成，最佳准确率: {stage1_acc:.4f}")

        # ===== Stage 2: 真实数据微调 =====
        print("\n" + "-" * 60)
        print("Stage 2: 真实数据微调")
        print("-" * 60)

        # 冻结部分层
        for param in self.model.stage1.parameters():
            param.requires_grad = False
        # for param in self.model.stage2.parameters():
        #     param.requires_grad = False

        # 使用更小的学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-4, weight_decay=1e-4  # 降低学习率
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        early_stopping = MovingAverageEarlyStopping(patience=15, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage2_E1.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 字符准确率:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5:  # 只显示样本数>=5的字符
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score

        return stage1_acc, stage2_acc

    def train_E3_two_stage(self, syn_train_loader, syn_val_loader,
                               real_train_loader, real_val_loader):
        """
        简单两阶段训练（使用加权CTC损失）
        """
        print("\n" + "=" * 80)
        print("策略: 启用 WeightedCTCLoss，对 .、-、易错数字加权")
        print("策略: 证明“错误分析→损失重加权”有效")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        print("\n" + "-" * 60)
        print("Stage 1: 合成数据预训练")
        print("-" * 60)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-3, epochs=80, steps_per_epoch=len(syn_train_loader)
        )
        early_stopping = MovingAverageEarlyStopping(patience=10, mode='max', window_size=3)

        for epoch in range(80):
            train_loss, train_acc = self.train_epoch(syn_train_loader, optimizer, scheduler)
            val_loss, val_acc, _, _ = self.validate(syn_val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/80 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage1_E3.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage1_acc = early_stopping.best_score
        print(f"\n✅ Stage 1 完成，最佳准确率: {stage1_acc:.4f}")

        # ===== Stage 2: 真实数据微调 =====
        print("\n" + "-" * 60)
        print("Stage 2: 真实数据微调")
        print("-" * 60)

        # 冻结部分层
        for param in self.model.stage1.parameters():
            param.requires_grad = False
        # for param in self.model.stage2.parameters():
        #     param.requires_grad = False
        self.criterion = WeightedCTCLoss(self.config.BLANK_INDEX, self.config.CHARSET)
        # 使用更小的学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-4, weight_decay=1e-4  # 降低学习率
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        early_stopping = MovingAverageEarlyStopping(patience=15, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage2_E3.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 字符准确率:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5:  # 只显示样本数>=5的字符
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score

        return stage1_acc, stage2_acc
    def train_E4_two_stage(self, syn_train_loader, syn_val_loader,
                               real_train_loader, real_val_loader):
        """
        简单两阶段训练（使用加权CTC损失）
        """
        print("\n" + "=" * 80)
        print("策略: 启用 FocalCTC（或混合阶段使用）")
        print("策略: 进一步减少混淆对误识别，提高 NED 与混淆对错误率")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        print("\n" + "-" * 60)
        print("Stage 1: 合成数据预训练")
        print("-" * 60)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-3, epochs=80, steps_per_epoch=len(syn_train_loader)
        )
        early_stopping = MovingAverageEarlyStopping(patience=10, mode='max', window_size=3)

        for epoch in range(80):
            train_loss, train_acc = self.train_epoch(syn_train_loader, optimizer, scheduler)
            val_loss, val_acc, _, _ = self.validate(syn_val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/80 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage1_E4.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage1_acc = early_stopping.best_score
        print(f"\n✅ Stage 1 完成，最佳准确率: {stage1_acc:.4f}")

        # ===== Stage 2: 真实数据微调 =====
        print("\n" + "-" * 60)
        print("Stage 2: 真实数据微调")
        print("-" * 60)

        # 冻结部分层
        for param in self.model.stage1.parameters():
            param.requires_grad = False
        # for param in self.model.stage2.parameters():
        #     param.requires_grad = False
        self.criterion = FocalCTCLoss(self.config.BLANK_INDEX, gamma=2.0, alpha=0.25)
        # 使用更小的学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-4, weight_decay=1e-4  # 降低学习率
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        early_stopping = MovingAverageEarlyStopping(patience=15, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('stage2_E4.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 字符准确率:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5:  # 只显示样本数>=5的字符
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score

        return stage1_acc, stage2_acc

    # =====================================================
    # 策略2: 混合数据训练 + Focal损失
    # =====================================================
    def train_mixed_focal(self, mixed_loader, real_val_loader, real_train_loader=None):
        """
        混合数据训练 + Focal损失
        """
        print("\n" + "=" * 80)
        print("策略: 混合数据训练（Focal CTC损失）")
        print("=" * 80)

        # 切换到Focal损失
        self.criterion = FocalCTCLoss(self.config.BLANK_INDEX, gamma=2.0, alpha=0.25)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=5e-4, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )
        early_stopping = MovingAverageEarlyStopping(patience=15, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(mixed_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('mixed_focal_best.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        mixed_acc = early_stopping.best_score

        # 可选：真实数据微调
        if real_train_loader is not None:
            print("\n" + "-" * 60)
            print("额外微调: 真实数据（CTC损失）")
            print("-" * 60)

            # # 切换回加权损失
            # self.criterion = WeightedCTCLoss(self.config.BLANK_INDEX, self.config.CHARSET)
            self.criterion = nn.CTCLoss(blank=self.config.BLANK_INDEX, zero_infinity=True)

            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=1e-5, weight_decay=1e-4
            )
            early_stopping = MovingAverageEarlyStopping(patience=12, mode='max', window_size=5)

            for epoch in range(60):
                train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
                val_loss, val_acc, predictions, targets = self.validate(real_val_loader)

                print(f"Finetune {epoch + 1}/60 | "
                      f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                      f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

                if early_stopping(val_acc, self.model):
                    self.save_checkpoint('mixed_focal_finetuned_best.pth', epoch, optimizer, val_acc)
                    print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                if early_stopping.early_stop:
                    break

            early_stopping.restore_best_model(self.model)
            final_acc = early_stopping.best_score
        else:
            final_acc = mixed_acc

        return mixed_acc, final_acc

    # =====================================================
    # 策略3: 三阶段训练（推荐）
    # =====================================================
    def train_three_stage(self, syn_train_loader, syn_val_loader,
                          mixed_loader, real_train_loader, real_val_loader):
        """
        三阶段训练（推荐）
        Stage 1: 合成数据预训练（标准CTC）
        Stage 2: 混合数据训练（Focal CTC）
        Stage 3: 真实数据微调（加权CTC）
        """
        print("\n" + "=" * 80)
        print("策略: 三阶段训练（推荐）")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        print("\n" + "-" * 60)
        print("Stage 1: 合成数据预训练（标准CTC损失）")
        print("-" * 60)

        self.criterion = nn.CTCLoss(blank=self.config.BLANK_INDEX, zero_infinity=True)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-3, epochs=80, steps_per_epoch=len(syn_train_loader)
        )

        early_stopping = MovingAverageEarlyStopping(patience=10, mode='max', window_size=3)

        for epoch in range(80):
            train_loss, train_acc = self.train_epoch(syn_train_loader, optimizer, scheduler)
            val_loss, val_acc, _, _ = self.validate(syn_val_loader)

            print(f"Epoch {epoch + 1}/80 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('three_stage1_best.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage1_acc = early_stopping.best_score
        print(f"\n✅ Stage 1 完成，最佳准确率: {stage1_acc:.4f}")

        # ===== Stage 2: 混合数据训练 =====
        print("\n" + "-" * 60)
        print("Stage 2: 混合数据训练（Focal CTC损失）")
        print("-" * 60)

        self.criterion = FocalCTCLoss(self.config.BLANK_INDEX, gamma=2.0, alpha=0.25)
        # self.criterion = nn.CTCLoss(blank=self.config.BLANK_INDEX, zero_infinity=True)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=2e-4, weight_decay=1e-4
        )
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
        early_stopping = MovingAverageEarlyStopping(patience=12, mode='max', window_size=5)

        for epoch in range(70):
            train_loss, train_acc = self.train_epoch(mixed_loader, optimizer)
            val_loss, val_acc, _, _ = self.validate(real_val_loader)
            scheduler2.step()

            print(f"Epoch {epoch + 1}/70 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('three_stage2_best.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score
        print(f"\n✅ Stage 2 完成，最佳准确率: {stage2_acc:.4f}")

        # ===== Stage 3: 真实数据微调 =====
        print("\n" + "-" * 60)
        print("Stage 3: 真实数据微调（加权CTC损失）")
        print("-" * 60)

        self.criterion = WeightedCTCLoss(self.config.BLANK_INDEX, self.config.CHARSET)
        # self.criterion = nn.CTCLoss(blank=self.config.BLANK_INDEX, zero_infinity=True)
        # # 1. 损失函数（字符加权）
        # self.criterion = AdaptiveWeightedCTCLoss(
        #     blank_index=Config.BLANK_INDEX,
        #     charset=Config.CHARSET
        # )

        # for param in self.model.parameters():
        #     param.requires_grad = True

        # 冻结backbone前两层


        for param in self.model.stage1.parameters():
            param.requires_grad = False
        # for param in self.model.stage2.parameters():
        #     param.requires_grad = False


        # 🔧 改进2：提高学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-5,  # 从2e-5提高到1e-4
            weight_decay=5e-4
        )

        # 🔧 改进3：使用更激进的学习率调度
        scheduler3 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=5e-5,  # 峰值学习率
            epochs=150,
            steps_per_epoch=len(real_train_loader),
            pct_start=0.3,  # 30% epoch用于warm-up
            anneal_strategy='cos'
        )

        # 🔧 改进4：减小移动平均窗口，增加早停耐心
        early_stopping = MovingAverageEarlyStopping(
            patience=25,  # 从15增加到20
            mode='max',
            window_size=3  # 从5减小到3，减少平滑效果
        )

        for epoch in range(150):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer,scheduler3)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)

            print(f"Epoch {epoch + 1}/150 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint('three_stage3_best.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误（仅保留总样本数>=5的字符）
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 低准确率字符:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5 and stats['accuracy'] < 0.90:  # 降低阈值到90%
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage3_acc = early_stopping.best_score

        return stage1_acc, stage2_acc, stage3_acc

    def train_only_true_stage(self, real_train_loader, real_val_loader):
        """
        仅真实数据集训练（使用标准CTC损失）
        """
        print("\n" + "=" * 80)
        print("策略: 真实数据集训练（标准CTC损失）")
        print("=" * 80)

        # ===== Stage 1: 合成数据预训练 =====
        # print("\n" + "-" * 60)
        # print("Stage 1: 合成数据预训练")
        # print("-" * 60)

        # 使用更小的学习率
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-4, weight_decay=1e-4  # 降低学习率
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        early_stopping = MovingAverageEarlyStopping(patience=30, mode='max', window_size=5)

        for epoch in range(100):
            train_loss, train_acc = self.train_epoch(real_train_loader, optimizer)
            val_loss, val_acc, predictions, targets = self.validate(real_val_loader)
            scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch + 1}/100 | "
                  f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                  f"Val: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

            if early_stopping(val_acc, self.model):
                self.save_checkpoint(f'real+ctc{val_acc:.4f}.pth', epoch, optimizer, val_acc)
                print(f"  ✅ 新最佳模型 (Acc: {val_acc:.4f})")

                # 分析错误
                char_stats = self.analyze_errors(predictions, targets)
                print(f"  📊 字符准确率:")
                for char, stats in sorted(char_stats.items(), key=lambda x: x[1]['accuracy']):
                    if stats['total'] >= 5:  # 只显示样本数>=5的字符
                        print(f"      '{char}': {stats['accuracy'] * 100:.1f}% ({stats['correct']}/{stats['total']})")

            if early_stopping.early_stop:
                print(f"  ⏹️ 早停 at epoch {epoch + 1}")
                break

        early_stopping.restore_best_model(self.model)
        stage2_acc = early_stopping.best_score

        return stage2_acc

    def save_history(self, filename='training_history.json'):
        """保存训练历史"""
        history_path = Path(self.config.LOG_DIR) / filename
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"✅ 训练历史已保存: {history_path}")


def main():
    parser = argparse.ArgumentParser(description='改进的OCR训练 V3')
    parser.add_argument('--strategy', type=str, default='three_stage',
                        choices=['E2','E1', 'mixed_focal', 'three_stage','real_ctc'],
                        help='训练策略')
    parser.add_argument('--loss', type=str, default='standard',
                        choices=['standard', 'weighted', 'focal'],
                        help='损失函数类型')
    args = parser.parse_args()

    print("=" * 80)
    print(f"改进的OCR训练 V3 - 策略: {args.strategy}")
    print("=" * 80)

    config = Config()

    # 创建模型
    model = create_model(config)
    # model = create_enhanced_model(config)
    model = model.to(config.DEVICE)
    print(f"模型参数量: {model.count_parameters():,}")
    print("[Trainer] Model size: {:.2f} MB".format(model.estimate_size_mb()))

    # 创建训练器
    trainer = ImprovedTrainerV3(model, config, loss_type=args.loss)

    # 准备数据加载器
    print("\n准备数据加载器...")

    # 合成数据
    syn_train_dataset = MeterDataset(
        image_dir=config.SYNTHETIC_DIR,
        annotation_file=config.SYNTHETIC_ANNOTATION,
        charset=config.CHARSET,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=create_train_transform(config),
        is_training=True
    )
    syn_train_loader = DataLoader(
        syn_train_dataset, batch_size=config.STAGE1_BATCH_SIZE,
        shuffle=True, num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY, collate_fn=collate_fn, drop_last=True
    )

    syn_val_loader = create_dataloader(config, split='val', stage='stage1')

    # 真实数据
    real_train_loader = create_dataloader(config, split='train', stage='stage3')
    real_val_loader = create_dataloader(config, split='val', stage='stage3')

    # 混合数据
    mixed_loader = create_mixed_dataloader(config)

    # 根据策略训练
    if args.strategy == 'E1':
        stage1_acc, stage2_acc = trainer.train_simple_two_stage(
            syn_train_loader, syn_val_loader,
            real_train_loader, real_val_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"Stage 1 (合成): {stage1_acc:.4f}")
        print(f"Stage 2 (真实): {stage2_acc:.4f}")
    elif args.strategy == 'E2':
        stage1_acc, stage2_acc = trainer.train_E2_two_stage(
            syn_train_loader, syn_val_loader,
            real_train_loader, real_val_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"Stage 1 (合成): {stage1_acc:.4f}")
        print(f"Stage 2 (真实): {stage2_acc:.4f}")
    elif args.strategy == 'E3':
        stage1_acc, stage2_acc = trainer.train_E3_two_stage(
            syn_train_loader, syn_val_loader,
            real_train_loader, real_val_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"Stage 1 (合成): {stage1_acc:.4f}")
        print(f"Stage 2 (真实): {stage2_acc:.4f}")
    elif args.strategy == 'E4':
        stage1_acc, stage2_acc = trainer.train_E4_two_stage(
            syn_train_loader, syn_val_loader,
            real_train_loader, real_val_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"Stage 1 (合成): {stage1_acc:.4f}")
        print(f"Stage 2 (真实): {stage2_acc:.4f}")
    elif args.strategy == 'real_ctc':
        acc = trainer.train_only_true_stage(real_train_loader, real_val_loader)
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"真实数据集+标准CTC: {acc:.4f}")

    elif args.strategy == 'mixed_focal':
        mixed_acc, final_acc = trainer.train_mixed_focal(
            mixed_loader, real_val_loader, real_train_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"混合训练: {mixed_acc:.4f}")
        print(f"微调后: {final_acc:.4f}")

    elif args.strategy == 'three_stage':
        stage1_acc, stage2_acc, stage3_acc = trainer.train_three_stage(
            syn_train_loader, syn_val_loader,
            mixed_loader, real_train_loader, real_val_loader
        )
        print("\n" + "=" * 80)
        print("训练完成！")
        print(f"Stage 1 (合成预训练): {stage1_acc:.4f}")
        print(f"Stage 2 (混合训练): {stage2_acc:.4f}")
        print(f"Stage 3 (真实微调): {stage3_acc:.4f}")

    # 保存训练历史
    trainer.save_history()


if __name__ == '__main__':
    main()