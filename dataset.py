"""
数据集处理文件
包含数据集加载、预处理和增强
"""
import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2


class MeterDataset(Dataset):
    """
    工业仪表数据集
    支持COCO格式的标注文件
    """

    def __init__(self,
                 image_dir,
                 annotation_file,
                 charset,
                 image_height=64,
                 image_width=256,
                 transform=None,
                 is_training=True
                 ):
        """
        Args:
            image_dir: 图片目录
            annotation_file: COCO格式的标注文件
            charset: 字符集
            image_height: 图像高度
            image_width: 图像最大宽度
            transform: 数据增强
            is_training: 是否为训练模式
        """
        self.image_dir = image_dir
        self.charset = charset
        self.char_to_idx = {char: idx for idx, char in enumerate(charset)}
        self.image_height = image_height
        self.image_width = image_width
        self.transform = transform
        self.is_training = is_training

        # 加载标注 - 添加编码指定
        try:
            with open(annotation_file, 'r', encoding='utf-8') as f:
                coco_data = json.load(f)
        except UnicodeDecodeError:
            # 如果UTF-8失败，尝试其他编码
            with open(annotation_file, 'r', encoding='gbk') as f:
                coco_data = json.load(f)

        # 解析COCO格式
        self.images = {img['id']: img for img in coco_data['images']}
        self.annotations = coco_data['annotations']

        # 过滤有效样本 (有文本标注的)
        self.samples = []
        for ann in self.annotations:
            if 'attributes' in ann and 'text' in ann['attributes']:
                text = ann['attributes']['text']
                # 验证文本中的字符都在字符集中
                if all(c in charset for c in text):
                    image_info = self.images[ann['image_id']]
                    # self.samples.append({
                    #     'image_path': os.path.join(image_dir, image_info['file_name']),
                    #     'bbox': ann['hw_bbox'] if 'hw_bbox' in ann and ann['hw_bbox'] else ann['bbox'],  # [x, y, width, height]
                    #     'text': text,
                    #     'image_width': image_info['width'],
                    #     'image_height': image_info['height']
                    # })
                    self.samples.append({
                        'ann_id': ann['id'],
                        'image_id': ann['image_id'],
                        'image_path': os.path.join(image_dir, image_info['file_name']),
                        'bbox': ann['hw_bbox'] if 'hw_bbox' in ann and ann['hw_bbox'] else ann['bbox'],
                        'text': text,
                        'image_width': image_info['width'],
                        'image_height': image_info['height']
                    })

        valid_count = len(self.samples)
        print(f"[Dataset] Loaded {valid_count} valid samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 读取图像
        image = cv2.imread(sample['image_path'])
        if image is None:
            raise ValueError(f"Cannot read image: {sample['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 裁剪文本区域
        x, y, w, h = sample['bbox']
        x, y, w, h = int(x), int(y), int(w), int(h)

        # 确保bbox在图像范围内
        x = max(0, min(x, sample['image_width'] - 1))
        y = max(0, min(y, sample['image_height'] - 1))
        w = min(w, sample['image_width'] - x)
        h = min(h, sample['image_height'] - y)

        # 裁剪
        image_crop = image[y:y + h, x:x + w]

        # 如果裁剪后的图像为空，使用整张图像
        if image_crop.size == 0:
            image_crop = image

        # 调整到固定尺寸，保持宽高比并进行padding
        image_resized = self.resize_image(image_crop,self.image_width, self.image_height)

        # 数据增强
        if self.transform is not None:
            augmented = self.transform(image=image_resized)
            image_resized = augmented['image']
        else:
            # 默认转换
            image_resized = image_resized.astype(np.float32) / 255.0
            # 归一化
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image_resized = (image_resized - mean) / std
            # 转换为tensor
            image_resized = torch.from_numpy(image_resized).permute(2, 0, 1).float()

        # 编码文本
        text = sample['text']
        target = self.encode_text(text)
        target_length = len(target)

        # return image_resized, target, target_length
        # 推理/可视化用（不会触发变长 target 的 collate 问题）
        # return image_resized, sample['ann_id'], sample['text'], sample['bbox'], sample['image_path']
        return  image_resized, target, target_length

    def resize_image(self, image, target_width, target_height):
        """
        调整图像大小，保持宽高比并进行padding
        """
        h, w = image.shape[:2]

        # 计算缩放比例，保持宽高比
        scale_w = target_width / w
        scale_h = target_height / h
        scale = min(scale_w, scale_h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        # 调整大小
        if new_w > 0 and new_h > 0:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            # 如果尺寸过小，直接调整到目标尺寸
            resized = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
            return resized

        # 创建目标图像并填充
        result = np.zeros((target_height, target_width, 3), dtype=np.uint8)

        # 计算放置位置（居中）
        y_offset = (target_height - new_h) // 2
        x_offset = (target_width - new_w) // 2

        # 确保不会越界
        y_offset = max(0, min(y_offset, target_height - new_h))
        x_offset = max(0, min(x_offset, target_width - new_w))

        # 将调整大小后的图像放入目标图像中
        result[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return result

    def encode_text(self, text):
        """将文本编码为索引序列"""
        return [self.char_to_idx[c] for c in text]

    def decode_text(self, indices):
        """将索引序列解码为文本"""
        return ''.join([self.charset[idx] for idx in indices if idx < len(self.charset)])

def collate_fn(batch):
    """
    自定义collate函数
    由于在数据预处理阶段已经统一了图像尺寸，这里只需要简单stack
    """
    images, targets, target_lengths = zip(*batch)

    # 直接stack图像，因为它们已经是相同尺寸
    images = torch.stack(images, dim=0)

    # 目标拼接
    targets_list = []
    for t in targets:
        if isinstance(t, list):
            targets_list.append(torch.tensor(t, dtype=torch.long))
        elif isinstance(t, torch.Tensor):
            targets_list.append(t.long())
        else:
            targets_list.append(torch.tensor(t, dtype=torch.long))

    targets = torch.cat(targets_list, dim=0)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)

    return images, targets, target_lengths
# def collate_fn(batch):
#     """
#     自定义collate函数，处理不定长序列和不同大小的图片
#
#     Args:
#         batch: list of (image, target, target_length)
#     Returns:
#         images: (batch, 3, H_max, W_max)  padding后的图像
#         targets: (total_target_length,)  拼接后的目标序列
#         target_lengths: (batch,)  每个样本的目标长度
#     """
#     images, targets, target_lengths = zip(*batch)
#
#     # 获取批次中的最大高度和宽度
#     batch_size = len(images)
#
#     # 确保所有图像都是torch.Tensor
#     images = [img if isinstance(img, torch.Tensor) else torch.from_numpy(img) for img in images]
#
#     max_h = max(img.shape[1] for img in images)
#     max_w = max(img.shape[2] for img in images)
#     channels = images[0].shape[0]  # 假设所有图片通道数相同
#
#     # 创建padding后的tensor (用0填充)
#     padded_images = torch.zeros(batch_size, channels, max_h, max_w, dtype=images[0].dtype)
#
#     # 将每个图片复制到对应位置
#     for i, img in enumerate(images):
#         h, w = img.shape[1], img.shape[2]
#         padded_images[i, :, :h, :w] = img
#
#     # 目标拼接 - 确保targets是正确的格式
#     targets_list = []
#     for t in targets:
#         if isinstance(t, list):
#             targets_list.append(torch.tensor(t, dtype=torch.long))
#         elif isinstance(t, torch.Tensor):
#             targets_list.append(t.long())
#         else:
#             targets_list.append(torch.tensor(t, dtype=torch.long))
#
#     targets = torch.cat(targets_list, dim=0)
#     target_lengths = torch.tensor(target_lengths, dtype=torch.long)
#
#     return padded_images, targets, target_lengths


def create_train_transform(config):
    """创建训练数据增强"""
    if not config.TRAIN_AUGMENTATION:
        return A.Compose([
            A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
            ToTensorV2()
        ])

    return A.Compose([
        A.Rotate(
            limit=config.AUG_ROTATION_RANGE,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5
        ),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=(config.AUG_SCALE_RANGE[0] - 1, config.AUG_SCALE_RANGE[1] - 1),
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.8
        ),
        A.Perspective(
            scale=(0.05, 0.15),
            p=0.5 if config.AUG_PERSPECTIVE else 0
        ),

        # 弹性形变 - 模拟镜头畸变
        A.ElasticTransform(
            alpha=10,
            sigma=3,
            p=0.3
        ),

        # 颜色变换
        A.ColorJitter(
            brightness=config.AUG_BRIGHTNESS_RANGE,
            contrast=config.AUG_CONTRAST_RANGE,
            saturation=config.AUG_SATURATION_RANGE,
            hue=config.AUG_HUE_RANGE,
            p=0.5
        ),

        # 光照变换
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=1.0
            ),
            A.RandomGamma(gamma_limit=(70, 130), p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], p=0.8),

        # 噪声和模糊
        A.OneOf([
            A.GaussNoise(p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=config.AUG_NOISE_PROB),

        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=7, p=1.0),
        ], p=config.AUG_BLUR_PROB),

        # 归一化
        A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
        ToTensorV2()
    ])


def create_val_transform(config):
    """创建验证数据变换"""
    return A.Compose([
        A.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
        ToTensorV2()
    ])


def create_dataloader(config, split='train', shuffle=None, stage=''):
    """
    创建数据加载器

    Args:
        config: 配置对象
        split: 'train', 'val', 或 'test'
        shuffle: 是否打乱，None表示根据split自动决定
        stage: 训练阶段标记
    Returns:
        dataloader: PyTorch DataLoader
    """
    # if split == 'train':
    #     if stage == 'stage2':
    #         image_dir = config.SYNTHETIC_DIR
    #         annotation_file = config.SYNTHETIC_VAL_ANNOTATION
    #     else:
    #         image_dir = config.TRAIN_DIR
    #         annotation_file = config.TRAIN_ANNOTATION
    if split == 'train':
        image_dir = config.TRAIN_DIR
        annotation_file = config.TRAIN_ANNOTATION
        transform = create_train_transform(config)
        is_training = True
        if shuffle is None:
            shuffle = True
        batch_size = config.BATCH_SIZE
    elif split == 'val':
        if stage == 'stage1':
            image_dir = config.SYNTHETIC_DIR_VAL
            annotation_file = config.SYNTHETIC_VAL_ANNOTATION
        # elif stage == 'stage2':
        #     image_dir = config.TRAIN_DIR
        #     annotation_file = config.TRAIN_ANNOTATION
        else:
            image_dir = config.VAL_DIR
            annotation_file = config.VAL_ANNOTATION
            print(f"[DataLoader] Stage{stage} validation: Using REAL validation set")

        transform = create_val_transform(config)
        is_training = False
        if shuffle is None:
            shuffle = False
        batch_size = config.BATCH_SIZE
    elif split == 'test':
        if stage == 'stage1':
            image_dir = config.SYNTHETIC_DIR_TEST
            annotation_file = config.SYNTHETIC_TEST_ANNOTATION
        else:
            image_dir = config.TEST_DIR
            annotation_file = config.TEST_ANNOTATION
        transform = create_val_transform(config)
        is_training = False
        if shuffle is None:
            shuffle = False
        batch_size = config.BATCH_SIZE
    else:
        raise ValueError(f"Unknown split: {split}")

    # 检查文件是否存在
    if not os.path.exists(annotation_file):
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    # 创建数据集
    dataset = MeterDataset(
        image_dir=image_dir,
        annotation_file=annotation_file,
        charset=config.CHARSET,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=transform,
        is_training=is_training
    )

    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn,
        drop_last=is_training  # 训练时丢弃最后不完整的batch
    )

    return dataloader


class MixedDataLoader:
    """
    混合数据加载器
    用于Stage 2训练，同时加载合成数据和真实数据
    """

    def __init__(self, synthetic_loader, real_loader, synthetic_ratio=0.7):
        """
        Args:
            synthetic_loader: 合成数据加载器
            real_loader: 真实数据加载器
            synthetic_ratio: 合成数据的比例
        """
        self.synthetic_loader = synthetic_loader
        self.real_loader = real_loader
        self.synthetic_ratio = synthetic_ratio

        # 计算每个batch中合成数据和真实数据的数量
        batch_size = synthetic_loader.batch_size
        self.num_synthetic = int(batch_size * synthetic_ratio)
        self.num_real = batch_size - self.num_synthetic

    def __iter__(self):
        synthetic_iter = iter(self.synthetic_loader)
        real_iter = iter(self.real_loader)

        while True:
            try:
                # 获取合成数据batch
                synthetic_batch = next(synthetic_iter)
                synthetic_images, synthetic_targets, synthetic_lengths = synthetic_batch

                # 获取真实数据batch
                real_batch = next(real_iter)
                real_images, real_targets, real_lengths = real_batch

                # 随机选择样本
                synthetic_indices = torch.randperm(len(synthetic_images))[:self.num_synthetic]
                real_indices = torch.randperm(len(real_images))[:self.num_real]

                # 关键：排序索引，保证 image / target / length 用同一顺序
                synthetic_indices, _ = torch.sort(synthetic_indices)
                real_indices, _ = torch.sort(real_indices)

                # 合并
                images = torch.cat([
                    synthetic_images[synthetic_indices],
                    real_images[real_indices]
                ], dim=0)

                # 处理targets (需要重新拼接)
                selected_synthetic_targets = []
                start = 0
                for i, length in enumerate(synthetic_lengths):
                    if i in synthetic_indices:
                        selected_synthetic_targets.append(
                            synthetic_targets[start:start + length]
                        )
                    start += length

                selected_real_targets = []
                start = 0
                for i, length in enumerate(real_lengths):
                    if i in real_indices:
                        selected_real_targets.append(
                            real_targets[start:start + length]
                        )
                    start += length

                targets = torch.cat(selected_synthetic_targets + selected_real_targets)
                target_lengths = torch.cat([
                    synthetic_lengths[synthetic_indices],
                    real_lengths[real_indices]
                ])

                # 域标签: 0=合成, 1=真实
                domain_labels = torch.cat([
                    torch.zeros(self.num_synthetic, dtype=torch.long),
                    torch.ones(self.num_real, dtype=torch.long)
                ])

                yield images, targets, target_lengths, domain_labels

            except StopIteration:
                break

    def __len__(self):
        return min(len(self.synthetic_loader), len(self.real_loader))


def create_mixed_dataloader(config):
    """
    创建混合数据加载器（用于Stage 2）
    """
    # 合成数据加载器
    synthetic_dataset = MeterDataset(
        image_dir=config.SYNTHETIC_DIR,
        annotation_file=config.SYNTHETIC_ANNOTATION,
        charset=config.CHARSET,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        transform=create_train_transform(config),
        is_training=True
    )
    synthetic_loader = DataLoader(
        synthetic_dataset,
        batch_size=config.STAGE2_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=collate_fn,
        drop_last=True
    )

    # 真实数据加载器
    real_loader = create_dataloader(config, split='train', shuffle=True, stage='stage2')

    # 创建混合加载器
    mixed_loader = MixedDataLoader(
        synthetic_loader,
        real_loader,
        synthetic_ratio=config.STAGE2_SYNTHETIC_RATIO
    )

    return mixed_loader