from setuptools import setup
import os
from glob import glob

package_name = 'eco_sentinel_vision'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name, package_name + '.core'], # 确保包含核心算法文件夹
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='YourName',
    maintainer_email='your@email.com',
    description='Invasive Plant Vision Algorithms for ROS2',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # 这里注册你的节点执行入口
            'classifier_node = eco_sentinel_vision.classifier_node:main',
            'fusion_node = eco_sentinel_vision.fusion_node:main',
        ],
    },
)