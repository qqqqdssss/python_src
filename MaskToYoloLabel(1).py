import os
import cv2
import numpy as np
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt

# ==== 配置路径 ====
mask_dir = r"E:\saidi_dataset\data\mask"          #原mask图片路径
origin_dir = r"E:\saidi_dataset\data\pic"         # 可选：原图目录
output_txt_dir = r"E:\DDYY\dataset\labels"        #转换成yolo格式的txt文件路径
output_vis_dir = r"E:\DDYY\dataset\images"
os.makedirs(output_txt_dir, exist_ok=True)
os.makedirs(output_vis_dir, exist_ok=True)

# ==== 第一步：收集所有颜色类别 ====
print("正在扫描所有掩码图，收集颜色类别...")
all_colors = set()

for filename in os.listdir(mask_dir):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    mask_path = os.path.join(mask_dir, filename)
    mask = cv2.imread(mask_path)
    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    unique_colors = np.unique(mask_rgb.reshape(-1, 3), axis=0)
    for color in unique_colors:
        if not np.all(color == [0, 0, 0]):  # 非黑色
            all_colors.add(tuple(color))

# 构建颜色 → 类别ID 映射
color_to_class = {color: idx for idx, color in enumerate(sorted(all_colors))}
print(f"\n 共检测到 {len(color_to_class)} 个类别颜色（不含背景）：")
for color, cls_id in color_to_class.items():
    print(f"  类别 {cls_id}: RGB{color}")

# ==== 第二步：正式转换每张掩码图 ====
print("\n 开始转换为 YOLO 实例分割格式...\n")

for filename in os.listdir(mask_dir):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    mask_path = os.path.join(mask_dir, filename)
    mask_img = cv2.imread(mask_path)
    mask_rgb = cv2.cvtColor(mask_img, cv2.COLOR_BGR2RGB)
    height, width = mask_rgb.shape[:2]

    # 原图加载（用于可视化）
    origin_path = os.path.join(origin_dir, filename)
    if os.path.exists(origin_path):
        orig_img = cv2.imread(origin_path)
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    else:
        orig_img = np.ones_like(mask_rgb) * 255  # 用白图替代

    vis_img = orig_img.copy()
    txt_lines = []
    instance_id = 1

    for color, cls_id in color_to_class.items():
        color_mask = cv2.inRange(mask_rgb, np.array(color), np.array(color))
        labeled_mask = label(color_mask)
        props = regionprops(labeled_mask)

        if len(props) == 0:
            continue

        print(f"   文件 {filename} - 类别 {cls_id} (RGB{color}) - 实例数: {len(props)}")

        for prop in props:
            instance_mask = np.zeros_like(color_mask)
            coords = prop.coords
            for y, x in coords:
                instance_mask[y, x] = 255
                vis_img[y, x] = color

            # 提取轮廓
            contours, _ = cv2.findContours(instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                contour = contour.squeeze()
                if contour.ndim != 2 or len(contour) < 3:
                    continue
                norm = contour.astype(np.float32) / np.array([width, height])
                norm = norm.reshape(-1)
                norm_str = " ".join([f"{v:.6f}" for v in norm])
                line = f"{cls_id} {norm_str}"
                txt_lines.append(line)

            # 标注编号
            y0, x0 = prop.centroid
            cv2.putText(vis_img, f"{instance_id}", (int(x0), int(y0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            instance_id += 1

    # 写入txt
    txt_name = os.path.splitext(filename)[0] + ".txt"
    with open(os.path.join(output_txt_dir, txt_name), "w") as f:
        f.write("\n".join(txt_lines))

    # 保存可视化图
    vis_out = os.path.join(output_vis_dir, os.path.splitext(filename)[0] + "_vis.jpg")
    vis_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(vis_out, vis_bgr)

print("\n 全部掩码转换完成！")
print(f" YOLO标注输出目录: {output_txt_dir}")
print(f" 可视化图像保存目录: {output_vis_dir}")
