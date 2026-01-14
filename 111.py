#环境检测脚本
import torch
import cv2
import os
import sys


def check_environment():
    print("=== 环境检查 ===")
    print(f"Python版本: {sys.version}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"OpenCV版本: {cv2.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

    # # 检查模型文件
    # model_path = "./best_10.31.pt"
    # if os.path.exists(model_path):
    #     file_size = os.path.getsize(model_path) / 1024 ** 2
    #     print(f"模型文件存在: {model_path} ({file_size:.1f} MB)")
    # else:
    #     print(f"模型文件不存在: {model_path}")


if __name__ == "__main__":
    check_environment()