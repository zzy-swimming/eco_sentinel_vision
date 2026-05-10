import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import torch.nn.functional as F
from PIL import Image
import cv2

class InvasiveClassifierAPI:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. 动态获取权重绝对路径 (兼容 Linux ROS2 运行环境)
        # 假设当前文件在 eco_sentinel_vision/core/，权重在 eco_sentinel_vision/weights/
        # 往上跳三级：core -> 内层 eco_sentinel_vision -> 外层根目录
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        weight_path = os.path.join(base_dir, 'weights', 'robot_final_model.pth')
        
        # 2. 严格对齐你在 Windows 本地训练时的 6 个类别
        self.class_names = ['baihuaguizhencao', 'fengyanlian', 'guangjiahanxiucao', 'mayingdan', 'negative', 'sanlieyepengqiju']
        self.num_classes = len(self.class_names)

        # 3. 唤醒你在本地训练的 RegNetX-400MF 大脑
        self.model = models.regnet_x_400mf(pretrained=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, self.num_classes)
        self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval() # 开启评估模式

        # 4. 对齐 512x512 的预处理逻辑
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def infer(self, cv_image):
        """ROS2 节点会把摄像头图像传给这个函数"""
        # 将 OpenCV 图像(BGR) 转为 PIL 图像(RGB) 喂给 PyTorch
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_image)
        
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]

        max_prob, top_class_idx = torch.max(probabilities, 0)
        confidence = max_prob.item()
        pred_class = self.class_names[top_class_idx]

        # 核心防误拔逻辑：不是 negative 且置信度极高才执行
        if pred_class != 'negative' and confidence >= 0.98:
            return "EXECUTE_CLEAR", confidence, pred_class
        else:
            return "ABORT_AND_REPORT", confidence, pred_class