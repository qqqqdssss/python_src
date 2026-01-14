import os

os.environ['ULTRALYTICS_OFFLINE'] = '1'

from ultralytics import YOLO
import torch

# 直接加载本地权重
model_path = "E:/DDYY/Yolo/ultralytics-8.3.40/runs/segment/train11/weights/best.pt"

# 确保路径存在
if os.path.exists(model_path):
    print(f"找到模型文件: {model_path}")

    # 加载模型
    model = YOLO(model_path)

    # 导出ONNX
    model.export(format="onnx")
    print("ONNX导出完成！")
else:
    print(f"模型文件不存在: {model_path}")