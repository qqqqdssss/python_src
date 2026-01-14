import os
import cv2
import numpy as np
from tqdm import tqdm
import random

# 目录配置
images_dir = r"E:\DDYY\dataset\pic"    # 原始图片文件夹
labels_dir = r"E:\DDYY\dataset\new_labels"    # YOLO格式的标注文件夹
output_dir = r"E:\DDYY\dataset\keshihua" # 输出可视化图片的文件夹
os.makedirs(output_dir, exist_ok=True)

# 生成类别颜色（最多支持100类）
def generate_colors(num_classes):
    random.seed(42)
    colors = []
    for _ in range(num_classes):
        colors.append([random.randint(0, 255) for _ in range(3)])
    return colors

# 获取所有存在的类别数
all_classes = set()
for label_file in os.listdir(labels_dir):
    if not label_file.endswith(".txt"):
        continue
    with open(os.path.join(labels_dir, label_file), 'r') as f:
        for line in f:
            if line.strip():
                cls_id = int(line.split()[0])
                all_classes.add(cls_id)
max_class_id = max(all_classes) if all_classes else 0
colors = generate_colors(max_class_id + 1)

# 开始可视化
print("开始生成可视化图像...")
for image_name in tqdm(os.listdir(images_dir)):
    if not image_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    image_path = os.path.join(images_dir, image_name)
    label_path = os.path.join(labels_dir, os.path.splitext(image_name)[0] + ".txt")

    if not os.path.exists(label_path):
        continue  # 没有对应的标注，跳过

    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue  # 至少三个点（x1 y1 x2 y2 x3 y3）
            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))

            # 将归一化坐标还原为像素坐标
            points = np.array(coords).reshape(-1, 2)
            points[:, 0] *= w
            points[:, 1] *= h
            points = points.astype(np.int32)

            # 绘制多边形区域
            cv2.polylines(image, [points], isClosed=True, color=colors[cls_id], thickness=2)
            cv2.fillPoly(image, [points], color=colors[cls_id])

            # 计算中心点用于显示类别ID
            moments = cv2.moments(points)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                text = str(cls_id)
                # 黑色边框
                cv2.putText(image, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 0), 3, cv2.LINE_AA)
                # 白色前景
                cv2.putText(image, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 255), 1, cv2.LINE_AA)

    # 保存可视化图像
    out_path = os.path.join(output_dir, image_name)
    cv2.imwrite(out_path, image)

print(f"\n✅ 可视化完成，图像已保存至：{output_dir}")
