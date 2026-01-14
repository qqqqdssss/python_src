from ultralytics import YOLO

if __name__ == "__main__":
    # 直接验证模型
    model = YOLO("E:/DDYY/Yolo/ultralytics-8.3.40/runs/detect/v10s/weights/best.pt")

    # 使用最小参数设置
    results = model.val(
        #data="E:/DDYY/Yolo/ultralytics-8.3.40/saidi.yaml",
        data="E:/DDYY/Yolo/ultralytics-8.3.40/infrared.yaml",
        device=0
    )
