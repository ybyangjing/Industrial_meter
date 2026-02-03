"""
配置文件
包含所有训练、数据和模型相关的配置参数
"""
import os
from pathlib import Path

class Config:
    """全局配置类"""
    
    # ========== 路径配置 ==========
    #ADI 数据集根目录
    TRAIN_DIR = ''"
    VAL_DIR = ''
    TEST_DIR = ''

    #ADI 标注文件路径
    TRAIN_ANNOTATION = ''
    VAL_ANNOTATION = ''
    TEST_ANNOTATION = ''

    # 合成数据路径
    SYNTHETIC_DIR = ''
    SYNTHETIC_ANNOTATION = ''

    SYNTHETIC_DIR_VAL = ''
    SYNTHETIC_VAL_ANNOTATION = ''

     SYNTHETIC_DIR_TEST = ''
     SYNTHETIC_TEST_ANNOTATION = ''
    #
    # 输出路径
    OUTPUT_DIR = './outputs'
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    RESULT_DIR = os.path.join(OUTPUT_DIR, 'results')
    
    # 创建必要的目录
    for dir_path in [OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR, RESULT_DIR, SYNTHETIC_DIR]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    # ========== 字符集配置 ==========
    CHARSET = '0123456789.-E+: '  # 数字、小数点、负号、科学计数法E、空格
    NUM_CLASSES = len(CHARSET) + 1  # +1 for CTC blank
    BLANK_INDEX = len(CHARSET)
    
    # ========== 模型配置 ==========
    # 模型类型
    MODEL_TYPE = 'LAENet'  # LAENet, MobileNetV3-CRNN
    
    # LAENet参数
    NUM_HIDDEN = 128  # BiGRU隐藏层维度
    
    # 输入图像尺寸
    IMAGE_HEIGHT = 64
    IMAGE_WIDTH = 256  # 可变宽度，这是最大宽度
    
    # MobileNetV3配置
    MOBILENET_VERSION = 'small'  # 'small' or 'large'
    PRETRAINED = True  # 是否使用预训练权重
    
    # 注意力模块
    USE_ATTENTION = True
    ATTENTION_TYPE = 'coordinate'  # 'coordinate', 'cbam', 'se','en_coordinate'
    ATTENTION_REDUCTION = 8
    
    # 特征融合
    USE_MULTI_SCALE = True  # 是否使用多尺度特征融合
    
    # ========== 训练配置 ==========
    # 基础训练参数
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # 设备
    DEVICE = 'cuda'  # 'cuda' or 'cpu'
    
    # ========== 多阶段训练配置 ==========
    # Stage 1: 预训练 (合成数据)
    STAGE1_EPOCHS = 5
    STAGE1_LR = 5e-4
    STAGE1_BATCH_SIZE = 32
    
    # Stage 2: 混合数据集
    STAGE2_EPOCHS = 40
    STAGE2_LR = 5e-6
    STAGE2_BATCH_SIZE = 16
    STAGE2_SYNTHETIC_RATIO = 0.6  # 合成数据比例

    
    # Stage 3: 精调 (真实数据)
    STAGE3_EPOCHS = 50
    STAGE3_LR = 2e-5
    STAGE3_BATCH_SIZE = 16
    STAGE3_FREEZE_BACKBONE = True  # 是否冻结backbone前几层
    
    # 优化器配置
    OPTIMIZER = 'AdamW'  # 'Adam', 'SGD', 'AdamW'
    WEIGHT_DECAY = 5e-4
    MOMENTUM = 0.5  # for SGD
    
    # 学习率调度
    LR_SCHEDULER = 'CosineAnnealingLR'  # 'StepLR', 'CosineAnnealingLR', 'ReduceLROnPlateau'，‘OneCycleLR’
    LR_STEP_SIZE = 10  # for StepLR
    LR_GAMMA = 0.1  # for StepLR
    LR_T_MAX = 50  # for CosineAnnealingLR
    
    # 梯度裁剪
    GRAD_CLIP = 1.0
    
    # 早停
    EARLY_STOPPING = True
    PATIENCE = 10
    
    # 检查点保存
    SAVE_INTERVAL = 1  # 每N个epoch保存一次
    SAVE_BEST_ONLY = True  # 只保存最佳模型
    
    # ========== 数据增强配置 ==========
    # 训练时增强
    TRAIN_AUGMENTATION = True
    AUG_PERSPECTIVE_SCALE = 0.2  # 透视变换强度
    AUG_ROTATION_RANGE = (-10, 10)  # 旋转角度范围
    AUG_SCALE_RANGE = (0.85, 1.15)  # 缩放范围
    AUG_SHEAR_RANGE = (-5, 5)  # 错切角度
    AUG_PERSPECTIVE = True  # 透视变换
    AUG_BRIGHTNESS_RANGE = (0.6, 1.3)  # 亮度
    AUG_CONTRAST_RANGE = (0.6, 1.3)  # 对比度
    AUG_SATURATION_RANGE = (0.8, 1.2)  # 饱和度
    AUG_HUE_RANGE = (-0.1, 0.1)  # 色调
    AUG_NOISE_PROB = 0.15  # 添加噪声概率
    AUG_BLUR_PROB = 0.15  # 模糊概率
    # 添加弹性形变
    AUG_ELASTIC = True
    AUG_ELASTIC_ALPHA = 10
    AUG_ELASTIC_SIGMA = 3

    
    # 归一化参数 (ImageNet)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    # ========== 合成数据配置 ==========
    GENERATE_SYNTHETIC = True
    NUM_SYNTHETIC_SAMPLES = 2000  # 生成的合成样本数量

    
    # 数字分布 (基于真实数据统计)
    NUMBER_MIN = 0.0
    NUMBER_MAX = 999.99
    NUMBER_DECIMAL_PROB = 0.7  # 包含小数点的概率
    NUMBER_NEGATIVE_PROB = 0.2  # 负数概率
    NUMBER_SCIENTIFIC_PROB = 0.35  # 科学计数法概率
    
    # 显示类型
    # DISPLAY_TYPES = ['LED', 'LCD', '7-segment']
    # DISPLAY_TYPE_WEIGHTS = [0.4, 0.4, 0.2]  # 各类型的权重
    
    # 字体配置
    FONT_SIZES = list(range(40, 80, 10))
    FONT_COLORS = [
        (255, 0, 0),      # 红色 (LED)
        (0, 255, 0),      # 绿色 (LED)
        (0, 0, 0),        # 黑色 (LCD)
        (255, 255, 255),  # 白色
    ]
    
    # 背景配置
    BACKGROUND_COLORS = [
        (0, 0, 0),        # 黑色
        (255, 255, 255),  # 白色
        (50, 50, 50),     # 深灰
        (200, 200, 200),  # 浅灰
    ]
    
    # 光照配置
    LIGHTING_INTENSITY_RANGE = (0.6, 1.4)
    SHADOW_PROB = 0.2
    REFLECTION_PROB = 0.3
    
    # 噪声配置
    GAUSSIAN_NOISE_STD_RANGE = (0, 10)
    SALT_PEPPER_NOISE_PROB = 0.01
    
    # 几何变换
    SYNTHETIC_ROTATION_RANGE = (-10, 10)
    SYNTHETIC_PERSPECTIVE_PROB = 0.3
    SYNTHETIC_BLUR_PROB = 0.3
    SYNTHETIC_MOTION_BLUR_PROB = 0.2
    
    # ========== 课程学习配置 ==========
    USE_CURRICULUM = True
    CURRICULUM_STAGES = 3  # 分3个难度阶段
    CURRICULUM_SCHEDULE = [0.3, 0.6, 1.0]  # 每个阶段结束时的进度
    
    # 难度评估权重
    DIFFICULTY_NUM_CHARS_WEIGHT = 0.3
    DIFFICULTY_BLUR_WEIGHT = 0.3
    DIFFICULTY_CONTRAST_WEIGHT = 0.2
    DIFFICULTY_ANGLE_WEIGHT = 0.2
    
    
    # # 自适应温度
    # ADAPTIVE_TEMPERATURE = True
    # TEMPERATURE_RANGE = (2.0, 5.0)
    
    # ========== 评估配置 ==========
    # 评估指标
    EVAL_METRICS = ['accuracy', 'edit_distance', 'precision', 'recall', 'f1']
    
    # 可视化
    VISUALIZE_PREDICTIONS = True
    NUM_VIS_SAMPLES = 10  # 可视化样本数量
    
    # ========== CTC配置 ==========
    CTC_BLANK = BLANK_INDEX
    CTC_ZERO_INFINITY = True
    
    # ========== 推理配置 ==========
    # 批处理推理
    INFERENCE_BATCH_SIZE = 64
    
    # TTA (Test Time Augmentation)
    USE_TTA = False
    TTA_TRANSFORMS = ['original', 'flip', 'rotate_5', 'rotate_-5']
    
    # 后处理
    POST_PROCESS = True
    REMOVE_DUPLICATE_CHARS = True  # 移除重复字符
    REMOVE_BLANK_SPACES = False  # 是否移除所有空格
    
    # ========== 日志配置 ==========
    LOG_INTERVAL = 10  # 每N个batch打印一次日志
    TENSORBOARD = True  # 是否使用TensorBoard
    
    # ========== 实验配置 ==========
    EXPERIMENT_NAME = 'LAENet_v1'  # 实验名称
    SEED = 42  # 随机种子
    
    # ========== 模型量化配置 ==========
    QUANTIZATION = False  # 是否量化
    QUANTIZATION_TYPE = 'dynamic'  # 'dynamic' or 'static'
    
    # ========== ONNX导出配置 ==========
    EXPORT_ONNX = False
    ONNX_OPSET_VERSION = 11
    
    @classmethod
    def display_config(cls):
        """打印当前配置"""
        print("=" * 80)
        print("当前配置:")
        print("=" * 80)
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                print(f"{key}: {value}")
        print("=" * 80)
    
    @classmethod
    def save_config(cls, save_path):
        """保存配置到文件"""
        import json
        config_dict = {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith('_') and not callable(value) and not isinstance(value, type)
        }
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4, ensure_ascii=False)
        print(f"配置已保存到: {save_path}")
    
    @classmethod
    def load_config(cls, load_path):
        """从文件加载配置"""
        import json
        with open(load_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        for key, value in config_dict.items():
            setattr(cls, key, value)
        print(f"配置已从文件加载: {load_path}")


# 快速访问常用配置
def get_config():
    """获取配置对象"""
    return Config


if __name__ == '__main__':
    # 显示配置
    Config.display_config()
    
    # 保存配置示例
    Config.save_config('config.json')
