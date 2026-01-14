import os
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm

# 配置路径
input_img_dir = r"E:\DDYY\tujian\images\test"  # 原始图片路径
input_lbl_dir = r"E:\DDYY\tujian\labels\test"  # 原始YOLO标注路径
output_img_dir = r"E:\hongwai_dataset\image"  # 增强后的图像输出路径
output_lbl_dir = r"E:\hongwai_dataset\labels"  # 增强后的标注输出路径
os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_lbl_dir, exist_ok=True)

# 增强组合（只保留几何变换）
augmentations = A.Compose([
    A.OneOf([
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
        A.RandomRotate90(p=1.0),
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.05, 0.1), rotate=(-20, 20), p=1.0),
    ], p=1.0)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def load_yolo_boxes(label_path):
    boxes = []
    class_ids = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            boxes.append([x_center, y_center, width, height])
            class_ids.append(cls_id)
    return boxes, class_ids


def save_yolo_boxes(output_path, boxes, class_ids):
    with open(output_path, 'w') as f:
        for cls_id, box in zip(class_ids, boxes):
            x_center, y_center, width, height = box
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


print("🚀 开始数据增强...")
counter = 0
for img_file in tqdm(os.listdir(input_img_dir)):
    if not img_file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    base_name = os.path.splitext(img_file)[0]
    img_path = os.path.join(input_img_dir, img_file)
    lbl_path = os.path.join(input_lbl_dir, base_name + ".txt")

    if not os.path.exists(lbl_path):
        continue

    image = cv2.imread(img_path)
    if image is None:
        continue

    boxes, class_ids = load_yolo_boxes(lbl_path)

    for aug_idx in range(8):  # 每张生成8张
        try:
            augmented = augmentations(image=image, bboxes=boxes, class_labels=class_ids)
        except Exception as e:
            print(f"增强失败: {e}")
            continue

        # 检查增强后的边界框是否有效
        new_boxes = []
        new_class_ids = []
        for box, cls_id in zip(augmented['bboxes'], augmented['class_labels']):
            x_center, y_center, width, height = box
            # 确保边界框在图像范围内且尺寸合理
            if (0 <= x_center <= 1 and 0 <= y_center <= 1 and
                    0 < width <= 1 and 0 < height <= 1 and
                    width * height > 0.0001):  # 面积不能太小
                new_boxes.append(box)
                new_class_ids.append(cls_id)

        if not new_boxes:
            continue

        # 保存增强图像和标注
        counter += 1
        new_img_name = f"aug_{counter:05d}.jpg"
        new_lbl_name = f"aug_{counter:05d}.txt"
        cv2.imwrite(os.path.join(output_img_dir, new_img_name), augmented['image'])
        save_yolo_boxes(os.path.join(output_lbl_dir, new_lbl_name), new_boxes, new_class_ids)

print(f"\n✅ 增强完成！共生成：{counter} 张图像和标注")