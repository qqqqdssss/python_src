import cv2
import os

# 在这里直接设置你的路径
IMAGE_DIR = "E:/hongwai_dataset/images"  # 图片文件夹路径
LABEL_DIR = "E:/hongwai_dataset/labels"  # 标注文件夹路径
OUTPUT_DIR = "E:/chakan"  # 输出文件夹路径
CLASS_NAMES = []  # 类别名称列表（可选）


def draw_yolo_annotations(image_path, label_path, output_dir, class_names=None):
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图片: {image_path}")
        return

    img_height, img_width = image.shape[:2]

    # 读取标注文件
    if not os.path.exists(label_path):
        print(f"标注文件不存在: {label_path}")
        return

    with open(label_path, 'r') as f:
        lines = f.readlines()

    # 绘制每个标注
    for line in lines:
        line = line.strip()
        if not line:
            continue

        class_id, x_center, y_center, width, height = map(float, line.split())

        # 转换为绝对坐标
        x_center *= img_width
        y_center *= img_height
        width *= img_width
        height *= img_height

        # 计算边界框的左上角和右下角坐标
        x_min = int(x_center - width / 2)
        y_min = int(y_center - height / 2)
        x_max = int(x_center + width / 2)
        y_max = int(y_center + height / 2)

        # 绘制边界框
        color = (0, 255, 0)  # 绿色
        thickness = 2
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)

        # 添加类别标签
        if class_names and int(class_id) < len(class_names):
            class_name = class_names[int(class_id)]
        else:
            class_name = str(int(class_id))

        label = f"{class_name}"
        cv2.putText(image, label, (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 保存图片
    output_path = os.path.join(output_dir, os.path.basename(image_path))
    cv2.imwrite(output_path, image)
    print(f"已保存: {output_path}")


def main():
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 处理目录中的所有图片
    for filename in os.listdir(IMAGE_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(IMAGE_DIR, filename)
            label_filename = os.path.splitext(filename)[0] + '.txt'
            label_path = os.path.join(LABEL_DIR, label_filename)

            print(f"处理: {image_path}")
            draw_yolo_annotations(image_path, label_path, OUTPUT_DIR, CLASS_NAMES)


if __name__ == '__main__':
    main()