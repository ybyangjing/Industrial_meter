

import argparse
import torch
import time
from pathlib import Path
import re

from config import Config
from model import create_model
from dataset import create_dataloader
from utils import (
    CTCDecoder,
    calculate_accuracy,
    calculate_edit_distance,
    calculate_precision_recall_f1,
    compute_special_metrics,
    save_results_to_csv,
    load_model_for_inference,
)


def count_parameters(model):
    """
    计算模型的总参数量（百万为单位）
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6, trainable_params / 1e6


def decode_targets(decoder: CTCDecoder, targets: torch.Tensor, target_lengths: torch.Tensor):
    """
    将 CTC target (拼接后的 indices + lengths) 解码成字符串列表
    targets: (sum_len,)
    target_lengths: (batch,)
    """
    texts = []
    start = 0
    for length in target_lengths:
        length = int(length.item()) if isinstance(length, torch.Tensor) else int(length)
        seq = targets[start:start + length]
        text = decoder.indices_to_text(seq)
        texts.append(text)
        start += length
    return texts


def calculate_digit_sequence_accuracy(preds, gts):
    """
    计算数字序列准确度：只比较0-9数字字符，忽略小数点、单位E-等错误
    只要整串数字字符完全一致，就认为是正确的

    Args:
        preds: 预测字符串列表
        gts: 真实字符串列表

    Returns:
        digit_seq_acc: 数字序列准确度
    """
    if len(preds) != len(gts):
        raise ValueError(f"预测和真实标签数量不一致: {len(preds)} vs {len(gts)}")

    correct_count = 0
    total_count = len(preds)

    for pred, gt in zip(preds, gts):
        # 提取纯数字序列（0-9）
        pred_digits = re.sub(r'[^0-9]', '', pred)
        gt_digits = re.sub(r'[^0-9]', '', gt)

        # 比较数字序列是否完全一致
        if pred_digits == gt_digits:
            correct_count += 1

    digit_seq_acc = correct_count / total_count if total_count > 0 else 0.0
    return digit_seq_acc


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path: str,
                        method_name: str = "E0",
                        device: str = None):
    """
    在真实 test 集上评估一个模型，输出表1所需指标。
    """
    # ---- 设备 ----
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Eval] device = {device}")

    # ---- 配置 & 数据 ----
    config = Config()
    # 确保使用真实 test 集
    test_loader = create_dataloader(config, split="test", stage="")

    # ---- 模型 & 解码器 ----
    model = create_model(config)
    model = load_model_for_inference(model, checkpoint_path, device=device)

    # 计算模型参数量
    total_params, trainable_params = count_parameters(model)
    print(f"[Eval] Total params: {total_params:.2f}M, Trainable: {trainable_params:.2f}M")

    decoder = CTCDecoder(config.CHARSET)

    all_preds = []
    all_gts = []

    # 用于计算FPS
    total_images = 0
    total_time = 0.0

    print("[Eval] running inference on test set ...")
    model.eval()
    for batch_idx, (images, targets, target_lengths) in enumerate(test_loader):
        images = images.to(device)
        batch_size = images.size(0)

        # 记录推理时间
        torch.cuda.synchronize() if device == "cuda" else None
        start_time = time.time()

        outputs = model(images)  # 期望形状: (T, B, C)

        torch.cuda.synchronize() if device == "cuda" else None
        end_time = time.time()

        # 累计时间和图像数量
        total_time += (end_time - start_time)
        total_images += batch_size
        # 如果你的 model 返回 (logits, 其它) 之类的元组，这里取第一个
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        # CTC greedy 解码
        pred_texts = decoder.decode(outputs)

        # 解码 GT
        gt_texts = decode_targets(decoder, targets, target_lengths)

        all_preds.extend(pred_texts)
        all_gts.extend(gt_texts)

        if (batch_idx + 1) % 10 == 0:
            print(f"  processed {batch_idx + 1}/{len(test_loader)} batches")

    assert len(all_preds) == len(all_gts), "pred / gt 数量不一致，请检查 dataloader / 解码逻辑"

    # ---- 计算总体指标 ----
    print("[Eval] computing metrics ...")

    # 计算FPS
    fps = total_images / total_time if total_time > 0 else 0.0
    print(f"[Eval] FPS: {fps:.2f} (Total: {total_images} images in {total_time:.2f}s)")

    # 1) 整串准确率（原始指标）
    seq_acc = calculate_accuracy(all_preds, all_gts)

    # 2) 数字序列准确率（新增指标）
    digit_seq_acc = calculate_digit_sequence_accuracy(all_preds, all_gts)

    # 3) 归一化编辑距离（取 normalized_distance）
    _, ned = calculate_edit_distance(all_preds, all_gts)

    # 4) 字符级 F1
    _, _, char_f1 = calculate_precision_recall_f1(all_preds, all_gts)

    # 5) 小数点专项指标 + 混淆对错误率
    special_flat, occ, conf = compute_special_metrics(all_preds, all_gts)
    dot_f1 = special_flat["dot_f1_occ"]
    conf_err = special_flat["conf_err"]

    results = {
        "method": method_name,
        "params_M": total_params,  # 模型参数量（百万）
        "fps": fps,  # 推理速度
        "seq_acc": seq_acc,  # 原始整串准确率
        "digit_seq_acc": digit_seq_acc,  # 新增：数字序列准确率
        "ned": ned,
        "char_f1": char_f1,
        "dot_f1": dot_f1,
        "confusion_err": conf_err,
    }

    print("\n================ EVAL RESULT ================")
    print(f"Method          : {method_name}")
    print(f"Checkpoint      : {checkpoint_path}")
    print(f"Params (M)      : {total_params:.2f}")
    print(f"FPS             : {fps:.2f}")
    print(f"Seq Acc         : {seq_acc:.4f}")
    print(f"Digit Seq Acc   : {digit_seq_acc:.4f}")  # 新增输出
    print(f"NED             : {ned:.4f}")
    print(f"Char F1         : {char_f1:.4f}")
    print(f"Dot F1 (occ)    : {dot_f1:.4f}")
    print(f"Confusion Err   : {conf_err:.4f}")
    print("=============================================\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on real test set for Table 1 metrics")
    parser.add_argument("--checkpoint", type=str, default='outputs/checkpoints/E0/E0.pth',
                        help="path to .pth checkpoint (must contain 'model_state_dict')")
    parser.add_argument("--method_name", type=str, default="E5",
                        help="name to show in Table 1 (e.g., 'E0', 'E1')")
    parser.add_argument("--device", type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help="cuda / cpu (default: auto)")
    parser.add_argument("--save_csv", type=str, default='./outputs/results.csv',
                        help="optional: path to save a one-row CSV result")
    args = parser.parse_args()

    results = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        method_name=args.method_name,
        device=args.device,
    )

    if args.save_csv is not None:
        save_path = Path(args.save_csv)
        save_results_to_csv(results, save_path)


if __name__ == "__main__":
    main()
