"""
模型定义文件
包含LAENet (Lightweight Attention-Enhanced Network) 和相关模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small, mobilenet_v3_large
import torchvision.ops as ops


class EnhancedCoordinateAttention(nn.Module):
    """增强的坐标注意力 - 添加方向敏感性"""

    def __init__(self, in_channels, reduction=8):
        super().__init__()

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mid_channels = max(8, in_channels // reduction)

        # 分别处理水平和垂直方向
        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1),
            nn.Sigmoid()
        )

        self.conv_w = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        n, c, h, w = x.size()

        # 分别提取水平和垂直特征
        x_h = self.pool_h(x)  # (n, c, h, 1)
        x_w = self.pool_w(x)  # (n, c, 1, w)

        # 生成注意力权重
        a_h = self.conv_h(x_h)
        a_w = self.conv_w(x_w)

        # 应用注意力
        out = x * a_h * a_w

        return out



class CoordinateAttention(nn.Module):
    """
    坐标注意力模块
    论文: Coordinate Attention for Efficient Mobile Network Design
    
    相比CBAM，坐标注意力:
    1. 分别建模水平和垂直方向的注意力
    2. 计算复杂度更低 (约1/4)
    3. 更适合仪表数字的横向排列特性
    """
    def __init__(self, in_channels, reduction=8):
        super(CoordinateAttention, self).__init__()
        
        # 自适应池化
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # 垂直方向池化
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # 水平方向池化
        
        # 计算中间通道数
        mid_channels = max(8, in_channels // reduction)
        
        # 共享卷积层
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.ReLU(inplace=True)
        
        # 分别为高度和宽度方向生成注意力权重
        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
    
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
        # X方向注意力 (水平方向)
        x_h = self.pool_h(x)  # (n, c, h, 1)
        # Y方向注意力 (垂直方向)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (n, c, 1, w) -> (n, c, w, 1)
        
        # 拼接
        y = torch.cat([x_h, x_w], dim=2)  # (n, c, h+w, 1)
        
        # 共享变换
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        
        # 分离
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (n, c, w, 1) -> (n, c, 1, w)
        
        # 生成注意力权重
        a_h = self.conv_h(x_h).sigmoid()  # (n, c, h, 1)
        a_w = self.conv_w(x_w).sigmoid()  # (n, c, 1, w)
        
        # 应用注意力
        out = identity * a_h * a_w
        
        return out


class SEAttention(nn.Module):
    """
    Squeeze-and-Excitation注意力模块
    用于对比实验
    """
    def __init__(self, in_channels, reduction=16):
        super(SEAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CBAMAttention(nn.Module):
    """
    CBAM (Convolutional Block Attention Module)
    用于对比实验
    """
    def __init__(self, in_channels, reduction=16):
        super(CBAMAttention, self).__init__()
        
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        
        # Spatial attention
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Channel attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att
        
        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_att
        
        return x


class SpatialTransformerNetwork(nn.Module):
    """空间变换网络 - 自动学习图像校正"""

    def __init__(self, input_height=64, input_width=256):
        super().__init__()
        self.input_height = input_height
        self.input_width = input_width

        # 计算经过3次池化后的特征图尺寸
        self.feature_h = input_height // 8  # 64/8=8
        self.feature_w = input_width // 8  # 256/8=32

        # 定位网络 (Localization Network)
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, padding=3),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )

        # 回归器 (预测变换参数)
        # 计算展平后的维度: 128 * feature_h * feature_w
        fc_input_dim = 128 * self.feature_h * self.feature_w
        print(f"[STN] 输入图像尺寸: {input_height}x{input_width}")
        print(f"[STN] 特征图尺寸: {self.feature_h}x{self.feature_w}")
        print(f"[STN] FC输入维度: {fc_input_dim}")

        self.fc_loc = nn.Sequential(
            nn.Linear(fc_input_dim, 256),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(256, 6)  # 输出仿射变换矩阵的6个参数
        )

        # 初始化为单位矩阵 (不做变换)
        self.fc_loc[-1].weight.data.zero_()
        self.fc_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        batch_size = x.size(0)

        # 预测变换参数
        xs = self.localization(x)
        xs = xs.view(batch_size, -1)  # 展平

        # 检查维度
        if xs.size(1) != self.fc_loc[0].in_features:
            print(f"[STN Warning] 输入维度不匹配: {xs.size(1)} vs {self.fc_loc[0].in_features}")
            # 自适应调整
            xs = F.adaptive_avg_pool2d(xs.view(batch_size, 128, self.feature_h, self.feature_w),
                                       (self.feature_h, self.feature_w))
            xs = xs.view(batch_size, -1)

        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        # 应用仿射变换
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)

        return x


class ResidualSTN(nn.Module):
    """带残差连接的STN - 即使STN学习不好，也不会破坏原始信息"""

    def __init__(self, input_height=64, input_width=256):
        super().__init__()
        self.input_height = input_height
        self.input_width = input_width

        # 计算特征图尺寸
        self.feature_h = input_height // 8  # 64/8=8
        self.feature_w = input_width // 8  # 256/8=32

        # 轻量级定位网络
        self.localization = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # 32x128
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2),  # 16x64
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 8x32
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((4, 16))  # 固定尺寸
        )

        # 回归器
        fc_input_dim = 32 * 4 * 16  # 2048
        self.fc_loc = nn.Sequential(
            nn.Linear(fc_input_dim, 128),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(128, 6)
        )

        # 初始化为接近单位矩阵的小变换
        self._initialize_weights()

        # 残差权重（可学习）
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 初始STN权重很小

    def _initialize_weights(self):
        # 初始化为轻微变换
        self.fc_loc[-1].weight.data.normal_(0, 0.001)
        self.fc_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        batch_size = x.size(0)

        # 提取特征
        xs = self.localization(x)
        xs = xs.view(batch_size, -1)

        # 预测变换参数
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        # 应用变换
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        transformed = F.grid_sample(x, grid, align_corners=False)

        # 残差连接：原始图像 + STN变换
        # 使用sigmoid限制alpha在0-1之间
        alpha = torch.sigmoid(self.alpha)
        output = (1 - alpha) * x + alpha * transformed

        return output

# 在model.py中替换LAENet类
class LAENet(nn.Module):
    def __init__(self,
                 num_classes,
                 num_hidden=128,  # 增加隐藏单元
                 mobilenet_version='small',
                 pretrained=True,
                 attention_type='coordinate',
                 use_multi_scale=False,
                 input_height=64,  # 新增参数
                 input_width=256,  # 新增参数
        ):
        super(LAENet, self).__init__()

        self.num_classes = num_classes
        self.num_hidden = num_hidden
        self.use_multi_scale = use_multi_scale
        # # 初始化STN，传递图像尺寸
        # self.stn = SpatialTransformerNetwork(
        #     input_height=input_height,
        #     input_width=input_width
        # )
        # # 使用残差STN
        # self.stn = ResidualSTN(input_height=64, input_width=256)

        # 2. 方向检测
        # self.orientation_detector = OrientationDetectionAndCorrection()

        # ===== Backbone: MobileNetV3 =====
        if mobilenet_version == 'small':
            mobilenet = mobilenet_v3_small(pretrained=pretrained)
            stage_channels = [16, 16, 24, 40, 576]
        else:
            mobilenet = mobilenet_v3_large(pretrained=pretrained)
            stage_channels = [16, 24, 40, 112, 960]

        features = list(mobilenet.features)
        self.stage1 = nn.Sequential(*features[:2])
        self.stage2 = nn.Sequential(*features[2:4])
        self.stage3 = nn.Sequential(*features[4:7])
        self.stage4 = nn.Sequential(*features[7:])


        # ===== 多尺度特征融合 =====
        if use_multi_scale:
            print("using multi-scale feature extractor")
            fusion_channels = 64  # 增加融合通道数
            self.fuse_conv2 = nn.Sequential(
                nn.Conv2d(stage_channels[2], fusion_channels, 1),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True)
            )
            self.fuse_conv3 = nn.Sequential(
                nn.Conv2d(stage_channels[3], fusion_channels, 1),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True)
            )
            self.fuse_conv4 = nn.Sequential(
                nn.Conv2d(stage_channels[4], fusion_channels, 1),
                nn.BatchNorm2d(fusion_channels),
                nn.ReLU(inplace=True)
            )
            total_channels = fusion_channels * 3
        else:
            total_channels = 24
            print("No multiscale")

        # ===== 注意力模块 =====
        print(f"使用:{attention_type}")
        if attention_type == 'coordinate':
            self.attention = CoordinateAttention(total_channels, reduction=8)
        elif attention_type == 'en_coordinate':
            self.attention = EnhancedCoordinateAttention(total_channels, reduction=8)
        elif attention_type == 'se':
            self.attention = SEAttention(total_channels, reduction=16)
        elif attention_type == 'cbam':
            self.attention = CBAMAttention(total_channels, reduction=16)
        else:
            self.attention = None

        # ===== 增强特征压缩 =====
        self.compress = nn.Sequential(
            nn.Conv2d(total_channels, 128, 3, padding=1),  # 使用3x3卷积
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),
            nn.Conv2d(128, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # ===== 增强序列建模 =====
        self.rnn = nn.GRU(
            input_size=64 * 1,
            hidden_size=num_hidden,
            num_layers=3,  # 增加层数
            bidirectional=True,
            dropout=0.5,   # 增加dropout
            batch_first=False
        )
        # self.rnn = nn.LSTM(
        #     input_size=64 * 1,
        #     hidden_size=num_hidden,
        #     num_layers=3,
        #     bidirectional=True,
        #     dropout=0.5,
        #     batch_first=False
        # )

        # ===== 增强输出层 =====
        self.fc = nn.Sequential(
            nn.Linear(num_hidden * 2, 128),
            nn.LayerNorm(128),  # 添加BatchNorm
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x_origin = x
        # x_st = self.stn(x_origin)

        # 方向检测与校正
        # x_st, orientation_logits = self.orientation_detector(x_origin)
        # 多尺度特征提取
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        if self.use_multi_scale:
            target_size = x2.shape[2:]
            x3_up = F.interpolate(self.fuse_conv3(x3), size=target_size, mode='bilinear', align_corners=False)
            x4_up = F.interpolate(self.fuse_conv4(x4), size=target_size, mode='bilinear', align_corners=False)
            x2_conv = self.fuse_conv2(x2)
            x_fuse = torch.cat([x3_up, x4_up, x2_conv], dim=1)
        else:
            x_fuse = x2

        # 应用注意力
        if self.attention is not None:
            x_att = self.attention(x_fuse)
        else:
            x_att = x_fuse

        # 特征压缩
        x_comp = self.compress(x_att)

        # 转换为序列格式
        batch, c, h, w = x_comp.size()
        # x_seq = x_comp.view(batch, c * h, w)
        # x_seq = x_seq.permute(2, 0, 1)
        # 确保高度为1，便于序列处理
        if h > 1:
            # 如果高度>1，进行全局平均池化
            x_comp = F.adaptive_avg_pool2d(x_comp, (1, w))
            h = 1
        x_seq = x_comp.reshape(batch, c * h, w)  # (batch, c*h, w)
        x_seq = x_seq.permute(2, 0, 1)  # (w, batch, c*h)

        # 序列建模
        rnn_out, _ = self.rnn(x_seq)

        # 输出
        output = self.fc(rnn_out)

        return output


    def count_parameters(self):
        """统计模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_size_mb(self):
        """估算模型大小(MB)"""
        param_size = self.count_parameters() * 4 / (1024 ** 2)  # float32 = 4 bytes
        return param_size

def create_model(config):
    """
    根据配置创建模型
    
    Args:
        config: 配置对象
    Returns:
        model: 创建的模型
    """
    model = LAENet(
        num_classes=config.NUM_CLASSES,
        num_hidden=config.NUM_HIDDEN,
        mobilenet_version=config.MOBILENET_VERSION,
        pretrained=config.PRETRAINED,
        attention_type=config.ATTENTION_TYPE if config.USE_ATTENTION else None,
        use_multi_scale=config.USE_MULTI_SCALE,
        input_height=config.IMAGE_HEIGHT,  # 传递图像高度
        input_width=config.IMAGE_WIDTH  # 传递图像宽
    )

    # model = EnhancedLAENet(
    #     num_classes=config.NUM_CLASSES,
    #     input_height=config.IMAGE_HEIGHT,  # 传递图像高度
    #     input_width=config.IMAGE_WIDTH  # 传递图像宽
    # )
    #
    return model







