import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String # 实际联调中建议换为自定义包含坐标的 Msg
import message_filters
from cv_bridge import CvBridge

from .core.api_fusion import MultimodalFusionAPI

class FusionNode(Node):
    def __init__(self):
        super().__init__('multimodal_fusion_node')
        self.bridge = CvBridge()
        self.api = MultimodalFusionAPI()
        
        # 1. 对接目标一：利用 message_filters 接收时间同步的双光图像
        self.rgb_sub = message_filters.Subscriber(self, Image, '/hardware/camera/rgb')
        self.ir_sub = message_filters.Subscriber(self, Image, '/hardware/camera/ir')
        
        # 同步器：容忍微小的时间戳误差
        self.ts = message_filters.ApproximateTimeSynchronizer([self.rgb_sub, self.ir_sub], 10, 0.05)
        self.ts.registerCallback(self.sync_callback)
        
        # 2. 对接目标三：将融合检测结果发给他们生成“预警地图”
        self.result_pub = self.create_publisher(String, '/vision/fusion_warning_map_data', 10)

    def sync_callback(self, rgb_msg, ir_msg):
        cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        cv_ir = self.bridge.imgmsg_to_cv2(ir_msg, "mono8") # IR 通常转为单通道
        
        # 调用配准与 PaRNet 融合核心
        result = self.api.process_and_infer(cv_rgb, cv_ir)
        
        if result["status"] == "SUCCESS":
            msg = String()
            msg.data = str(result["data"]) # 实际应封装为 JSON 或 BoundingBox 数组
            self.result_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()