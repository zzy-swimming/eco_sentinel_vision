import torch
import torch.nn as nn


# ==========================================
# 1. 单模态特征提取分支 (模拟 PaRNet 的基础卷积块)
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# ==========================================
# 2. 交叉注意力融合模块 (Cross-Attention Fusion)
# 让 RGB 注意红外的高亮热源，让红外注意 RGB 的边缘细节
# ==========================================
class CrossAttentionFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 使用 1x1 卷积生成 Query, Key, Value
        self.q_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.k_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.v_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_main, x_aux):
        """
        x_main: 主导模态特征 (例如 RGB)
        x_aux: 辅助模态特征 (例如 IR)
        """
        B, C, H, W = x_main.size()

        # 主模态作为 Query，辅助模态提供 Key 和 Value
        proj_query = self.q_conv(x_main).view(B, -1, H * W).permute(0, 2, 1)  # B, N, C'
        proj_key = self.k_conv(x_aux).view(B, -1, H * W)  # B, C', N

        # 计算注意力权重图
        energy = torch.bmm(proj_query, proj_key)  # B, N, N
        attention = self.softmax(energy)

        proj_value = self.v_conv(x_aux).view(B, -1, H * W)  # B, C, N

        # 将注意力施加到 Value 上
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # B, C, N
        out = out.view(B, C, H, W)

        # 残差连接：融合后的特征加上主导模态原本的特征
        return out + x_main


# ==========================================
# 3. 终极多模态网络封装 (PaRNet 双流架构)
# ==========================================
class MultimodalWeedNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        # 1. RGB 分支 (输入 3 通道)
        self.rgb_branch = nn.Sequential(
            ConvBlock(3, 64),
            ConvBlock(64, 128)
        )

        # 2. 红外 IR 分支 (输入 1 通道)
        self.ir_branch = nn.Sequential(
            ConvBlock(1, 64),
            ConvBlock(64, 128)
        )

        # 3. 模态融合器
        self.fusion_module = CrossAttentionFusion(channels=128)

        # 4. 全局池化与分类头
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, rgb, ir):
        # 分别提取特征
        feat_rgb = self.rgb_branch(rgb)
        feat_ir = self.ir_branch(ir)

        # 进行特征融合 (以 RGB 为主，IR 辅助增强)
        fused_feat = self.fusion_module(feat_rgb, feat_ir)

        # 输出分类结果
        pooled = self.global_pool(fused_feat).view(fused_feat.size(0), -1)
        out = self.classifier(pooled)
        return out


# ==========================================
# 4. 无数据状态下的“张量点火测试”
# ==========================================
if __name__ == '__main__':
    print("🚀 启动 PaRNet 多模态融合引擎 (无数据张量测试)...")

    # 模拟环境配置
    BATCH_SIZE = 4
    IMG_SIZE = 512
    NUM_CLASSES = 6

    # 建立模型
    model = MultimodalWeedNet(num_classes=NUM_CLASSES)

    # 凭空捏造伪数据 (Dummy Data)
    # 模拟 4 张 RGB 图片 (B=4, C=3, H=512, W=512)
    dummy_rgb = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    # 模拟 4 张 红外 图片 (B=4, C=1, H=512, W=512)
    dummy_ir = torch.randn(BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE)

    print(f"📦 模拟输入生成完毕 -> RGB维度: {dummy_rgb.shape}, IR维度: {dummy_ir.shape}")

    # 将伪数据塞入发动机试运转
    try:
        output = model(dummy_rgb, dummy_ir)
        print(f"✅ 发动机运转成功！网络输出维度: {output.shape}")
        print("💡 结论：不管未来接入什么真实数据，只要尺寸符合，融合管线畅通无阻！")
    except Exception as e:
        print(f"❌ 管线崩了，报错信息: {e}")