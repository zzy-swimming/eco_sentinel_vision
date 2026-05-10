import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2

# 导入你封装好的纯算法 API
from .core.api_classifier import InvasiveClassifierAPI

class ClassifierNode(Node):
    def __init__(self):
        super().__init__('invasive_classifier_node')
        self.bridge = CvBridge()
        
        # 1. 算法引擎初始化
        self.get_logger().info('正在加载 RegNet 防误拔引擎...')
        self.api = InvasiveClassifierAPI()
        
        # 2. 对接目标一：订阅机械臂末端的近距离相机图像
        self.subscription = self.create_subscription(
            Image,
            '/hardware/camera/close_up_image', # 需与目标一协商的话题名
            self.image_callback,
            10)
            
        # 3. 对接目标四：发布执行指令 (EXECUTE_CLEAR 或 ABORT_AND_REPORT)
        self.publisher_ = self.create_publisher(
            String, 
            '/vision/execution_command', # 目标四订阅此话题进行机构控制
            10)

    def image_callback(self, msg):
        try:
            # 将 ROS2 图像转为 OpenCV 图像
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 调用你的算法核心
            action, conf = self.api.infer(cv_image)
            
            # 组装消息并发送给控制组 (目标四)
            command_msg = String()
            command_msg.data = f"{action}:{conf:.4f}"
            self.publisher_.publish(command_msg)
            
            self.get_logger().info(f'已发布控制指令: {action}, 置信度: {conf:.2f}')
        except Exception as e:
            self.get_logger().error(f'处理图像失败: {e}')

def main(args=None):
    rclpy.init(args=args)
    node = ClassifierNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()