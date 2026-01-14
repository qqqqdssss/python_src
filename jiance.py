from ultralytics import YOLO
import os
from pathlib import Path


def detect_images_with_segmentation(model_path, input_folder, output_folder, conf=0.9):
    """
    使用YOLOv8分割模型检测文件夹中的图片

    参数:
        model_path: 训练好的模型路径(.pt文件)
        input_folder: 包含待检测图片的文件夹路径
        output_folder: 保存检测结果的文件夹路径
        conf: 置信度阈值(默认0.5)
    """
    # 加载模型
    model = YOLO(model_path)

    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 获取所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = [f for f in os.listdir(input_folder)
                   if os.path.splitext(f)[1].lower() in image_extensions]

    print(f"找到 {len(image_files)} 张图片待处理")

    # 处理每张图片
    for i, image_file in enumerate(image_files, 1):
        image_path = os.path.join(input_folder, image_file)
        print(f"正在处理 {i}/{len(image_files)}: {image_file}")

        # 使用模型进行预测
        results = model.predict(image_path, conf=conf)

        # 保存结果
        for r in results:
            # 保存带标注的图片
            output_path = os.path.join(output_folder, f"result_{image_file}")
            r.save(filename=output_path)

            # # 如果需要保存分割掩码，可以取消下面的注释
            # mask_path = os.path.join(output_folder, f"mask_{os.path.splitext(image_file)[0]}.png")
            # r.masks[0].save(mask_path)

    print(f"处理完成! 结果保存在: {output_folder}")


# 使用示例
if __name__ == "__main__":
    # 模型路径 (替换为你的.pt文件路径)
    model_path = r"E:\DDYY\Yolo\ultralytics-8.3.40\runs\segment\train9\weights\best.pt"

    # 输入图片文件夹路径
    input_folder = r"C:\Users\Administrator\Desktop\111"

    # 输出结果文件夹路径
    output_folder = r"C:\Users\Administrator\Desktop\111\222"

    # 调用函数
    detect_images_with_segmentation(model_path, input_folder, output_folder)
