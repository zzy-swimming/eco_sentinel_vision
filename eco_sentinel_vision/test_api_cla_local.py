import cv2
import numpy as np
import os

# 导入你封装好的核心 API
from core.api_classifier import InvasiveClassifierAPI


def main():
    print("⏳ 正在初始化防误拔分类 API (非 ROS 模式)...")
    try:
        # 1. 测试模型能否成功加载权重
        api = InvasiveClassifierAPI()
        print("✅ API 与 RegNetX-400MF 模型加载成功！\n")
    except Exception as e:
        print(f"❌ 初始化失败，请检查权重路径或代码: {e}")
        return

    # 2. 准备测试图像
    # 如果根目录下有 test_image.jpg 就用真图，没有就生成一张全黑的 numpy 数组做管线测试
    test_img_path = "test_image.jpg"
    if os.path.exists(test_img_path):
        print(f"📸 找到真实图片 '{test_img_path}'，开始推理...")
        cv_image = cv2.imread(test_img_path)
    else:
        print(f"⚠️ 未找到 '{test_img_path}'，已自动生成 (640x480) 纯黑矩阵进行管线连通性测试...")
        cv_image = np.zeros((480, 640, 3), dtype=np.uint8)

    # 3. 核心推理调用
    try:
        # api.infer 接收 OpenCV 格式图像 (BGR)
        action, confidence, pred_class = api.infer(cv_image)

        print("\n" + "=" * 30)
        print("📊 [API 接口输出测试结果]")
        print("=" * 30)
        print(f"预测植物类别: {pred_class}")
        print(f"识别置信度:   {confidence * 100:.2f}%")
        print(f"硬件控制指令: {action}")
        print("=" * 30 + "\n")
        print("✅ 纯 Python 本地接口联调通过！随时可接入 ROS。")

    except Exception as e:
        print(f"❌ 推理执行报错: {e}")


if __name__ == '__main__':
    main()