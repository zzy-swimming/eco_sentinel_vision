import os
import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image

# 导入你从 Windows 拷过来的双流网络模型
from .parnet_fusion import MultimodalWeedNet

class MultimodalFusionAPI:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 定位目标三的融合权重
        # 往上跳三级：core -> 内层 eco_sentinel_vision -> 外层根目录
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        weight_path = os.path.join(base_dir, 'weights', 'parnet_overfit.pth')
        
        # 召唤你在本地跑通单Batch过拟合的双流发动机 (假设2类)
        self.model = MultimodalWeedNet(num_classes=2) 
        self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # 对齐多模态张量转换逻辑 (256x256，防爆显存版)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def _lpc_align(self, img_rgb_cv, img_ir_cv):
        """你在本地验证通过的 SIFT + RANSAC 配准封装"""
        # 转灰度
        gray_rgb = cv2.cvtColor(img_rgb_cv, cv2.COLOR_BGR2GRAY)
        
        # 强制将 IR 拉伸至 RGB 尺寸 (解决 Sizes of input arguments do not match 报错)
        h_rgb, w_rgb = gray_rgb.shape
        gray_ir = cv2.resize(img_ir_cv, (w_rgb, h_rgb))
        
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(gray_rgb, None)
        kp2, des2 = sift.detectAndCompute(gray_ir, None)

        # FLANN 匹配
        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des1, des2, k=2)

        good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]

        if len(good_matches) > 10:
            src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            # 透视变换修复 IR 图像
            aligned_ir = cv2.warpPerspective(gray_ir, H, (w_rgb, h_rgb))
            return aligned_ir
        else:
            return None # 配准失败

    def process_and_infer(self, rgb_cv, ir_cv):
        """ROS2 节点通过 ApproxTime 接收双图后调用此函数"""
        # 1. 前端物理配准
        aligned_ir = self._lpc_align(rgb_cv, ir_cv)
        
        if aligned_ir is None:
            return {"status": "ALIGN_FAILED", "data": None}
            
        # 2. 转换为 PIL 以便通过 torchvision 预处理
        # pil_rgb = Image.fromarray(cv2.cvtColor(rgb_cv, cv2.COLOR_BGR2RGB))
        # pil_ir = Image.fromarray(aligned_ir) # IR已经是单通道
        # 2. 转换为 PIL 以便通过 torchvision 预处理
        pil_rgb = Image.fromarray(cv2.cvtColor(rgb_cv, cv2.COLOR_BGR2RGB))

        # 👇 核心修复：强制将 IR 压回单通道灰度，彻底免疫 3 通道报错
        if len(aligned_ir.shape) == 3:
            aligned_ir = cv2.cvtColor(aligned_ir, cv2.COLOR_BGR2GRAY)
        pil_ir = Image.fromarray(aligned_ir)
        
        rgb_tensor = self.transform(pil_rgb).unsqueeze(0).to(self.device)
        ir_tensor = self.transform(pil_ir).unsqueeze(0).to(self.device)
        
        # 3. 后端双流融合推理
        with torch.no_grad():
            output = self.model(rgb_tensor, ir_tensor)
            
        return {"status": "SUCCESS", "data": output.cpu().tolist()}