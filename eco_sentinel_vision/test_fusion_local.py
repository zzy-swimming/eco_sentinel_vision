import cv2
import numpy as np
import os

# 导入目的三封装好的核心 API
from eco_sentinel_vision.core.api_fusion import MultimodalFusionAPI


def generate_dummy_image():
    """生成一张带有强烈几何特征的图片，防止 SIFT 算法找不到特征点"""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # 画几个高对比度的几何图形作为特征锚点
    cv2.circle(img, (150, 150), 50, (255, 255, 255), -1)
    cv2.circle(img, (400, 300), 80, (200, 200, 200), -1)
    cv2.rectangle(img, (450, 100), (550, 200), (150, 150, 150), -1)
    return img


def main():
    print("⏳ 正在初始化多模态融合 API (非 ROS 模式)...")
    try:
        # 1. 测试模型能否成功加载目的三的 parnet_overfit.pth 权重
        api = MultimodalFusionAPI()
        print("✅ API 与 PaRNet 融合模型加载成功！\n")
    except Exception as e:
        print(f"❌ 初始化失败，请检查权重路径或代码: {e}")
        return

    # 2. 准备测试图像
    # 我们生成两张一模一样的带特征图，模拟完美配准的 RGB 和 IR 图像
    print("⚠️ 正在生成带几何特征的模拟 RGB 和 IR 图像（测试 SIFT 配准连通性）...")
    dummy_rgb = generate_dummy_image()
    dummy_ir = generate_dummy_image()

    # 3. 核心推理调用
    print("📸 开始执行【前端特征对齐 -> 后端双流融合】全链路...")
    try:
        # 接口接收两张图
        result = api.process_and_infer(dummy_rgb, dummy_ir)

        print("\n" + "=" * 40)
        print("📊 [多模态融合 API 接口输出测试结果]")
        print("=" * 40)
        print(f"模块执行状态: {result['status']}")

        if result['status'] == 'SUCCESS':
            # 打印输出张量的前几个值，证明神经网络成功吐出了结果
            sample_data = result['data'][0][:4]
            print(f"融合特征输出 (截取前4个值): {sample_data}")
            print("=" * 40 + "\n")
            print("✅ 纯 Python 本地双流接口联调完美通过！数据握手成功！")
        else:
            print("=" * 40 + "\n")
            print("⚠️ 图像配准失败 (ALIGN_FAILED)。")

    except Exception as e:
        print(f"❌ 推理执行报错: {e}")


if __name__ == '__main__':
    main()