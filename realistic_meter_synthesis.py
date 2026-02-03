"""
真实电表/水表数据生成器
完全模拟真实照片的特征

特征：
1. 机械滚轮式 - 独立框格、立体边框、金属质感
2. 七段数码管 - 标准LCD七段显示
3. 真实磨损 - 划痕、锈迹、污渍
4. 真实光照 - 反光、阴影
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
from pathlib import Path
from typing import Tuple, List
import json

# 七段数码管映射
SEVEN_SEGMENT_MAP = {
    '0': [1, 1, 1, 1, 1, 1, 0],  # 上、右上、右下、下、左下、左上、中
    '1': [0, 1, 1, 0, 0, 0, 0],
    '2': [1, 1, 0, 1, 1, 0, 1],
    '3': [1, 1, 1, 1, 0, 0, 1],
    '4': [0, 1, 1, 0, 0, 1, 1],
    '5': [1, 0, 1, 1, 0, 1, 1],
    '6': [1, 0, 1, 1, 1, 1, 1],
    '7': [1, 1, 1, 0, 0, 0, 0],
    '8': [1, 1, 1, 1, 1, 1, 1],
    '9': [1, 1, 1, 1, 0, 1, 1],
}


class RealisticMeterGenerator:
    """真实电表生成器"""

    def __init__(self, digit_width=60, digit_height=80):
        self.digit_width = digit_width
        self.digit_height = digit_height

    def generate_mechanical_roller(self, text: str, difficulty: str = 'medium') -> np.ndarray:
        """
        生成机械滚轮式样本（模拟图1-3）

        特征：
        - 独立框格
        - 立体边框
        - 白色数字+黑色背景
        - 金属质感
        - 反光和磨损
        """
        num_digits = len(text.replace('.', ''))

        # 计算总宽度
        cell_width = self.digit_width
        cell_height = self.digit_height
        padding = 5
        total_width = num_digits * (cell_width + padding) + padding
        total_height = cell_height + 2 * padding

        # 创建基础图像（深灰色金属背景）
        img = np.full((total_height, total_width, 3), (40, 45, 50), dtype=np.uint8)

        # 添加金属纹理
        img = self._add_metal_texture(img)

        # 为每个数字创建框格
        x_offset = padding
        for i, char in enumerate(text):
            if char == '.':
                # 小数点
                self._draw_decimal_point(img, x_offset - padding // 2, cell_height // 2 + padding)
                continue

            # 绘制单个数字框格
            cell_img = self._create_digit_cell(char, cell_width, cell_height)

            # 粘贴到主图像
            img[padding:padding + cell_height,
            x_offset:x_offset + cell_width] = cell_img

            x_offset += cell_width + padding

        # 添加真实效果
        img = self._add_realistic_effects(img, difficulty)

        return img

    def _create_digit_cell(self, digit: str, width: int, height: int) -> np.ndarray:
        """创建单个数字框格"""
        # 黑色背景
        cell = np.full((height, width, 3), (20, 22, 25), dtype=np.uint8)

        # 添加立体边框效果
        cell = self._add_3d_border(cell)

        # 绘制白色数字
        cell_pil = Image.fromarray(cell)
        draw = ImageDraw.Draw(cell_pil)

        # 使用粗体字体
        try:
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                                      int(height * 0.7))
        except:
            font = ImageFont.load_default()

        # 获取文本尺寸
        bbox = draw.textbbox((0, 0), digit, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # 居中绘制
        x = (width - text_width) // 2
        y = (height - text_height) // 2 - bbox[1]

        # 白色数字
        draw.text((x, y), digit, font=font, fill=(240, 245, 250))

        cell = np.array(cell_pil)

        # 添加数字阴影（立体感）
        cell = self._add_digit_shadow(cell, x, y, text_width, text_height)

        return cell

    def _add_3d_border(self, img: np.ndarray) -> np.ndarray:
        """添加立体边框"""
        h, w = img.shape[:2]

        # 亮边（左上）
        cv2.line(img, (0, 0), (w, 0), (80, 85, 90), 2)  # 上
        cv2.line(img, (0, 0), (0, h), (80, 85, 90), 2)  # 左

        # 暗边（右下）
        cv2.line(img, (w - 1, 0), (w - 1, h), (10, 12, 15), 2)  # 右
        cv2.line(img, (0, h - 1), (w, h - 1), (10, 12, 15), 2)  # 下

        return img

    def _add_digit_shadow(self, img: np.ndarray, x: int, y: int,
                          tw: int, th: int) -> np.ndarray:
        """添加数字阴影（立体感）"""
        # 在数字右下方添加轻微阴影
        shadow_offset = 2
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask,
                      (x + shadow_offset, y + shadow_offset),
                      (x + tw + shadow_offset, y + th + shadow_offset),
                      255, -1)

        # 模糊阴影
        mask = cv2.GaussianBlur(mask, (5, 5), 2)

        # 应用阴影
        for c in range(3):
            img[:, :, c] = np.clip(img[:, :, c] - mask * 0.3, 0, 255)

        return img

    def generate_lcd_seven_segment(self, text: str, difficulty: str = 'medium') -> np.ndarray:
        """
        生成七段数码管样本（完全模拟真实LCD）

        关键特征:
        - 粗壮的段（厚度约15-18%高度）
        - 数字占满空间
        - 深灰色段+浅灰绿背景
        """
        num_digits = len(text.replace('.', ''))

        # LCD尺寸 - 更大更宽松
        seg_width = 70
        seg_height = 100
        padding = 15

        total_width = num_digits * (seg_width + padding) + padding
        total_height = seg_height + 2 * padding

        # 浅灰绿色背景（真实LCD）
        img = np.full((total_height, total_width, 3), (195, 200, 195), dtype=np.uint8)

        # 绘制每个数字
        x_offset = padding
        for char in text:
            if char == '.':
                self._draw_lcd_decimal_point(img, x_offset - padding // 2,
                                             seg_height + padding)
                continue

            # 绘制七段数字
            self._draw_seven_segment_digit(img, char, x_offset, padding,
                                           seg_width, seg_height)

            x_offset += seg_width + padding

        # 添加真实效果
        img = self._add_realistic_effects(img, difficulty)

        return img

    def _draw_seven_segment_digit(self, img: np.ndarray, digit: str,
                                  x: int, y: int, width: int, height: int):
        """绘制七段数码管数字（更长的垂直段版本）"""
        if digit not in SEVEN_SEGMENT_MAP:
            return

        segments = SEVEN_SEGMENT_MAP[digit]
        seg_color = (70, 75, 70)  # 深灰绿色

        # 段厚度
        thickness = int(height * 0.14)

        # 非常小的间隙
        gap = 1

        # 关键位置
        x_left = x
        x_right = x + width

        y_top = y
        y_mid = y + height // 2
        y_bottom = y + height

        # 垂直段应该几乎填满整个半高，只留极小间隙
        # 上半部分：从顶部水平段下方几乎延伸到中段
        v_seg_height = (height // 2) - thickness // 2 - gap * 2

        # 上段（水平）
        if segments[0]:
            self._draw_tight_horizontal_segment(img, x_left + gap, y_top,
                                                width - 2 * gap, thickness, seg_color)

        # 右上段（垂直）- 几乎填满上半部分
        if segments[1]:
            self._draw_tight_vertical_segment(img, x_right - thickness,
                                              y_top + thickness,
                                              v_seg_height,
                                              thickness, seg_color)

        # 右下段（垂直）- 几乎填满下半部分
        if segments[2]:
            self._draw_tight_vertical_segment(img, x_right - thickness,
                                              y_mid + (thickness // 2) + gap,
                                              v_seg_height,
                                              thickness, seg_color)

        # 下段（水平）
        if segments[3]:
            self._draw_tight_horizontal_segment(img, x_left + gap,
                                                y_bottom - thickness,
                                                width - 2 * gap, thickness, seg_color)

        # 左下段（垂直）- 几乎填满下半部分
        if segments[4]:
            self._draw_tight_vertical_segment(img, x_left,
                                              y_mid + (thickness // 2) + gap,
                                              v_seg_height,
                                              thickness, seg_color)

        # 左上段（垂直）- 几乎填满上半部分
        if segments[5]:
            self._draw_tight_vertical_segment(img, x_left,
                                              y_top + thickness,
                                              v_seg_height,
                                              thickness, seg_color)

        # 中段（水平）
        if segments[6]:
            self._draw_tight_horizontal_segment(img, x_left + gap,
                                                y_mid - thickness // 2,
                                                width - 2 * gap, thickness, seg_color)

    def _draw_tight_horizontal_segment(self, img: np.ndarray, x: int, y: int,
                                       seg_width: int, thickness: int,
                                       color: Tuple[int, int, int]):
        """绘制紧密水平段（梯形，小斜角）"""
        h, w = img.shape[:2]

        # 小斜角（更小的bevel，使段更紧密）
        bevel = max(1, thickness // 6)  # 从thickness//4减小到thickness//6
        pts = np.array([
            [x + bevel, y],
            [x + seg_width - bevel, y],
            [x + seg_width - bevel, y + thickness],
            [x + bevel, y + thickness]
        ], dtype=np.int32)

        # 确保在边界内
        pts = np.clip(pts, 0, [w - 1, h - 1])

        cv2.fillPoly(img, [pts], color)

    def _draw_tight_vertical_segment(self, img: np.ndarray, x: int, y: int,
                                     seg_height: int, thickness: int,
                                     color: Tuple[int, int, int]):
        """绘制紧密垂直段（梯形，小斜角）"""
        h, w = img.shape[:2]

        # 小斜角
        bevel = max(1, thickness // 6)  # 从thickness//4减小到thickness//6
        pts = np.array([
            [x, y + bevel],
            [x + thickness, y + bevel],
            [x + thickness, y + seg_height - bevel],
            [x, y + seg_height - bevel]
        ], dtype=np.int32)

        # 确保在边界内
        pts = np.clip(pts, 0, [w - 1, h - 1])

        cv2.fillPoly(img, [pts], color)

    def _add_metal_texture(self, img: np.ndarray) -> np.ndarray:
        """添加金属纹理"""
        h, w = img.shape[:2]

        # 细微的随机纹理
        noise = np.random.normal(0, 5, (h, w, 3))
        img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)

        # 添加水平线条（模拟拉丝金属）
        for y in range(0, h, 3):
            brightness = random.randint(-10, 10)
            img[y:y + 1, :] = np.clip(img[y:y + 1, :].astype(float) + brightness, 0, 255).astype(np.uint8)

        return img

    def _add_realistic_effects(self, img: np.ndarray, difficulty: str) -> np.ndarray:
        """添加真实效果"""

        # 1. 划痕
        if random.random() < 0.6:
            img = self._add_scratches(img, num_scratches=random.randint(2, 8))

        # 2. 污渍
        if random.random() < 0.5:
            img = self._add_stains(img, num_stains=random.randint(3, 10))

        # 3. 强烈反光
        if random.random() < 0.7:
            img = self._add_strong_reflection(img)

        # 4. 锈迹/磨损
        if random.random() < 0.4:
            img = self._add_rust_spots(img)

        # 5. 运动模糊（轻微）
        if difficulty in ['medium', 'hard'] and random.random() < 0.3:
            kernel_size = 5 if difficulty == 'medium' else 7
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[kernel_size // 2, :] = 1.0 / kernel_size
            img = cv2.filter2D(img, -1, kernel)

        # 6. 不均匀光照
        if random.random() < 0.6:
            img = self._add_vignette(img)

        return img

    def _add_scratches(self, img: np.ndarray, num_scratches: int = 5) -> np.ndarray:
        """添加划痕"""
        h, w = img.shape[:2]

        for _ in range(num_scratches):
            # 随机起点和终点
            x1 = random.randint(0, w)
            y1 = random.randint(0, h)

            # 随机方向
            angle = random.uniform(0, 2 * np.pi)
            length = random.randint(20, min(w, h) // 2)

            x2 = int(x1 + length * np.cos(angle))
            y2 = int(y1 + length * np.sin(angle))

            # 划痕颜色（较亮或较暗）
            if random.random() < 0.5:
                color = tuple([min(255, c + random.randint(20, 40)) for c in [100, 100, 100]])
            else:
                color = tuple([max(0, c - random.randint(20, 40)) for c in [80, 70, 60]])

            # 绘制划痕
            cv2.line(img, (x1, y1), (x2, y2), color, random.randint(1, 2))

        return img

    def _add_stains(self, img: np.ndarray, num_stains: int = 5) -> np.ndarray:
        """添加污渍"""
        h, w = img.shape[:2]

        for _ in range(num_stains):
            cx = random.randint(0, w)
            cy = random.randint(0, h)
            radius = random.randint(5, 20)

            # 创建污渍蒙版
            y, x = np.ogrid[:h, :w]
            mask = ((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2).astype(float)
            mask = cv2.GaussianBlur(mask, (21, 21), 5)

            # 暗化
            darkening = random.uniform(0.7, 0.9)
            for c in range(3):
                img[:, :, c] = np.clip(img[:, :, c] * (1 - mask * (1 - darkening)),
                                       0, 255)

        return img.astype(np.uint8)

    def _add_strong_reflection(self, img: np.ndarray) -> np.ndarray:
        """添加强烈反光（模拟玻璃罩）"""
        h, w = img.shape[:2]

        # 1-2个强反光区域
        num_reflections = random.randint(1, 2)

        for _ in range(num_reflections):
            cx = random.randint(int(w * 0.2), int(w * 0.8))
            cy = random.randint(int(h * 0.2), int(h * 0.8))

            radius_x = random.randint(int(w * 0.1), int(w * 0.25))
            radius_y = random.randint(int(h * 0.2), int(h * 0.4))

            # 椭圆反光
            y_coords, x_coords = np.ogrid[:h, :w]
            ellipse = ((x_coords - cx) / radius_x) ** 2 + \
                      ((y_coords - cy) / radius_y) ** 2

            mask = (ellipse <= 1).astype(float)
            mask = cv2.GaussianBlur(mask, (41, 41), 10)

            # 强烈增亮
            for c in range(3):
                img[:, :, c] = np.clip(img[:, :, c] + mask * random.randint(60, 100),
                                       0, 255)

        return img.astype(np.uint8)

    def _add_rust_spots(self, img: np.ndarray) -> np.ndarray:
        """添加锈迹/磨损"""
        h, w = img.shape[:2]

        num_spots = random.randint(2, 6)

        for _ in range(num_spots):
            cx = random.randint(0, w)
            cy = random.randint(0, h)
            radius = random.randint(3, 12)

            # 锈色（棕色/橙色）
            rust_color = (
                random.randint(100, 140),  # B
                random.randint(80, 120),  # G
                random.randint(40, 80)  # R
            )

            cv2.circle(img, (cx, cy), radius, rust_color, -1)

            # 模糊边缘
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.circle(mask, (cx, cy), radius, 255, -1)
            mask = cv2.GaussianBlur(mask, (11, 11), 3) / 255.0

            for c in range(3):
                img[:, :, c] = img[:, :, c] * (1 - mask * 0.5) + \
                               rust_color[c] * mask * 0.5

        return img.astype(np.uint8)

    def _add_vignette(self, img: np.ndarray) -> np.ndarray:
        """添加暗角/不均匀光照"""
        h, w = img.shape[:2]

        # 创建渐变
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        X, Y = np.meshgrid(x, y)

        # 光源位置
        light_x = random.uniform(-0.5, 0.5)
        light_y = random.uniform(-0.5, 0.5)

        distance = np.sqrt((X - light_x) ** 2 + (Y - light_y) ** 2)
        vignette = 1.0 - distance / distance.max() * random.uniform(0.3, 0.5)
        vignette = np.clip(vignette, 0.6, 1.1)

        # 应用
        for c in range(3):
            img[:, :, c] = np.clip(img[:, :, c] * vignette, 0, 255)

        return img.astype(np.uint8)

    def _draw_decimal_point(self, img: np.ndarray, x: int, y: int):
        """绘制小数点"""
        cv2.circle(img, (x, y), 3, (240, 245, 250), -1)

    def _draw_lcd_decimal_point(self, img: np.ndarray, x: int, y: int):
        """绘制LCD小数点"""
        cv2.circle(img, (x, y), 4, (60, 65, 70), -1)


class RealisticDatasetGenerator:
    """真实数据集生成器"""

    def __init__(self):
        self.generator = RealisticMeterGenerator()

    def generate_dataset(self, output_dir: str, num_samples: int = 10000,
                         style_ratio: float = 0.5):  # 50%机械，50% LCD
        """生成数据集"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print("真实电表/水表数据集生成器")
        print(f"样式: {int(style_ratio * 100)}% 机械滚轮 + {int((1 - style_ratio) * 100)}% 七段LCD")
        print(f"总样本数: {num_samples}")
        print("=" * 80)

        splits = {
            'train': int(num_samples * 0.7),
            'val': int(num_samples * 0.15),
            'test': int(num_samples * 0.15)
        }

        for split_name, split_size in splits.items():
            print(f"\n生成 {split_name} 集 ({split_size} 个样本)...")

            split_dir = output_dir / split_name
            image_dir = split_dir / 'images'
            image_dir.mkdir(parents=True, exist_ok=True)

            # COCO格式标注
            coco_data = {
                "info": {
                    "description": "OCR Crop Dataset",
                    "version": "1.0"
                },
                "licenses": [],
                "categories": [
                    {
                        "id": 1,
                        "name": "text"
                    }
                ],
                "images": [],
                "annotations": []
            }

            for i in range(split_size):
                # 生成文本
                if random.random() < 0.15:
                    # 长串
                    num_digits = random.randint(8, 12)
                    text = ''.join(str(random.randint(0, 9)) for _ in range(num_digits))
                elif random.random() < 0.4:
                    # 小数
                    text = f"{random.randint(0, 9999)}.{random.randint(0, 99):02d}"
                else:
                    # 整数
                    text = str(random.randint(0, 99999))

                # 选择样式
                if random.random() < style_ratio:
                    style = 'mechanical_roller'
                    difficulty = random.choice(['easy', 'medium', 'hard'])
                    img = self.generator.generate_mechanical_roller(text, difficulty)
                else:
                    style = 'lcd_seven_segment'
                    difficulty = random.choice(['easy', 'medium', 'hard'])
                    img = self.generator.generate_lcd_seven_segment(text, difficulty)

                # 获取图像尺寸
                h, w = img.shape[:2]

                # 保存图像
                filename = f"{i:06d}.jpg"
                filepath = image_dir / filename
                cv2.imwrite(str(filepath), img)

                # 添加到COCO格式
                coco_data["images"].append({
                    "id": i + 1,  # ID从1开始
                    "file_name": filename,
                    "width": w,
                    "height": h
                })

                # bbox: [x, y, width, height] - 整个图像
                bbox = [0, 0, w, h]
                area = w * h

                coco_data["annotations"].append({
                    "id": i + 1,  # ID从1开始
                    "image_id": i + 1,
                    "category_id": 1,
                    "area": area,
                    "bbox": bbox,
                    "attributes": {
                        "text": text
                    }
                })

                if (i + 1) % max(1, split_size // 20) == 0:
                    print(f"  {i + 1}/{split_size} ({(i + 1) / split_size * 100:.0f}%)")

            # 保存标注（COCO格式）
            with open(split_dir / 'annotations.json', 'w', encoding='utf-8') as f:
                json.dump(coco_data, f, indent=2, ensure_ascii=False)

            print(f"  ✅ {split_name} 完成")

        print("\n" + "=" * 80)
        print("✅ 数据集生成完成！")
        print("=" * 80)


# 测试
if __name__ == '__main__':
    gen = RealisticDatasetGenerator()

    # 生成2万样本
    gen.generate_dataset(
        output_dir='./dataset-20k',
        num_samples=20000,
        style_ratio=0.4  # 50% 机械 + 50% LCD
    )
