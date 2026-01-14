import os
import random
import shutil
from pathlib import Path

def split_dataset(image_dir, label_dir, train_image_dir, train_label_dir, val_image_dir, val_label_dir, split_ratio=0.8889):
    """
    将图片和对应的标注文件按照比例分割为训练集和验证集
    
    参数:
        image_dir: 原始图片目录
        label_dir: 原始标注目录
        train_image_dir: 训练集图片目录
        train_label_dir: 训练集标注目录
        val_image_dir: 验证集图片目录
        val_label_dir: 验证集标注目录
        split_ratio: 训练集比例 (8:1 对应 8/9 ≈ 0.8889)
    """
    # 确保输出目录存在
    Path(train_image_dir).mkdir(parents=True, exist_ok=True)
    Path(train_label_dir).mkdir(parents=True, exist_ok=True)
    Path(val_image_dir).mkdir(parents=True, exist_ok=True)
    Path(val_label_dir).mkdir(parents=True, exist_ok=True)
    
    # 获取所有图片文件名（不带扩展名）
    image_files = [os.path.splitext(f)[0] for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    random.shuffle(image_files)  # 随机打乱
    
    # 计算分割点
    split_point = int(len(image_files) * split_ratio)
    
    train_files = image_files[:split_point]
    val_files = image_files[split_point:]
    
    print(f"总样本数: {len(image_files)}")
    print(f"训练集数量: {len(train_files)}")
    print(f"验证集数量: {len(val_files)}")
    
    # 复制训练集文件
    for base_name in train_files:
        # 查找图片文件（考虑不同扩展名）
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            src_image = os.path.join(image_dir, base_name + ext)
            if os.path.exists(src_image):
                dst_image = os.path.join(train_image_dir, base_name + ext)
                shutil.copy2(src_image, dst_image)
                break
        
        # 复制标注文件
        src_label = os.path.join(label_dir, base_name + '.txt')
        if os.path.exists(src_label):
            dst_label = os.path.join(train_label_dir, base_name + '.txt')
            shutil.copy2(src_label, dst_label)
    
    # 复制验证集文件
    for base_name in val_files:
        # 查找图片文件（考虑不同扩展名）
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            src_image = os.path.join(image_dir, base_name + ext)
            if os.path.exists(src_image):
                dst_image = os.path.join(val_image_dir, base_name + ext)
                shutil.copy2(src_image, dst_image)
                break
        
        # 复制标注文件
        src_label = os.path.join(label_dir, base_name + '.txt')
        if os.path.exists(src_label):
            dst_label = os.path.join(val_label_dir, base_name + '.txt')
            shutil.copy2(src_label, dst_label)
    
    print("数据集分割完成！")

if __name__ == "__main__":
    # 输入目录
    image_dir = r"E:\saidi_dataset\yuan_dataset\enlarged\images"
    label_dir = r"E:\saidi_dataset\yuan_dataset\enlarged\labels"
    
    # 输出目录
    train_image_dir = r"E:/saidi_dataset/images/train"
    train_label_dir = r"E:/saidi_dataset/labels/train"
    val_image_dir = r"E:/saidi_dataset/images/val"
    val_label_dir = r"E:/saidi_dataset/labels/val"
    
    # 执行分割 (8:1 比例，8/9≈0.8889)
    split_dataset(image_dir, label_dir, train_image_dir, train_label_dir, val_image_dir, val_label_dir, split_ratio=8/9)