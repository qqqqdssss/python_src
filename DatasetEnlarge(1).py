import os
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm

# 配置路径
input_img_dir = r"E:\saidi_dataset\yuan_dataset\src_pic"  # 原始图片路径
input_lbl_dir = r"E:\saidi_dataset\yuan_dataset\labels"  # 原始YOLO分割标注路径
output_img_dir = r"E:\saidi_dataset\yuan_dataset\enlarged\images"  # 增强后的图像输出路径
output_lbl_dir = r"E:\saidi_dataset\yuan_dataset\enlarged\labels"  # 增强后的标注输出路径
os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_lbl_dir, exist_ok=True)

# 增强组合（每张生成8张不同版本）
augmentations = A.Compose([
    A.OneOf([
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
        A.RandomRotate90(p=1.0),
        A.Affine(scale=(0.9, 1.1), translate_percent=(0.05, 0.1), rotate=(-20, 20), p=1.0),
    ], p=1.0),
    A.OneOf([
        A.RandomBrightnessContrast(p=1.0),
        A.HueSaturationValue(p=1.0),
        A.CLAHE(p=1.0),
    ], p=0.8)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']), 
   keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

def load_yolo_polygons(label_path, img_width, img_height):
    polygons = []
    class_ids = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= img_width
            pts[:, 1] *= img_height
            polygons.append(pts.tolist())
            class_ids.append(cls_id)
    return polygons, class_ids

def save_yolo_polygons(output_path, polygons, class_ids, img_w, img_h):
    with open(output_path, 'w') as f:
        for cls_id, poly in zip(class_ids, polygons):
            poly = np.array(poly)
            poly[:, 0] = np.clip(poly[:, 0] / img_w, 0, 1)
            poly[:, 1] = np.clip(poly[:, 1] / img_h, 0, 1)
            flat = poly.flatten()
            coords_str = ' '.join([f"{x:.6f}" for x in flat])
            f.write(f"{cls_id} {coords_str}\n")

print("开始数据增强...")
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
    h, w = image.shape[:2]
    polygons, class_ids = load_yolo_polygons(lbl_path, w, h)

    for aug_idx in range(8):  # 每张生成8张
        transformed_polygons = []
        transformed_classes = []
        keypoints = [pt for poly in polygons for pt in poly]
        keypoint_class_ids = [cls for cls, poly in zip(class_ids, polygons) for _ in poly]
        if not keypoints:
            continue
        try:
            augmented = augmentations(image=image, keypoints=keypoints, class_labels=keypoint_class_ids)
        except Exception:
            continue

        # 重组轮廓
        new_polygons = []
        new_class_ids = []
        idx = 0
        for poly, cls in zip(polygons, class_ids):
            num_pts = len(poly)
            new_poly = augmented['keypoints'][idx:idx+num_pts]
            if len(new_poly) >= 3:
                new_polygons.append(new_poly)
                new_class_ids.append(cls)
            idx += num_pts

        if not new_polygons:
            continue

        # 保存增强图像和标注
        counter += 1
        new_img_name = f"aug_{counter:05d}.jpg"
        new_lbl_name = f"aug_{counter:05d}.txt"
        cv2.imwrite(os.path.join(output_img_dir, new_img_name), augmented['image'])
        save_yolo_polygons(os.path.join(output_lbl_dir, new_lbl_name), new_polygons, new_class_ids, augmented['image'].shape[1], augmented['image'].shape[0])

print(f"\n增强完成 共生成：{counter} 张图像和标注")
