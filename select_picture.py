import os
import shutil


def select_images_every_two(src_folder, dst_folder):
    """
    从源文件夹中每隔两张图片选择一张保存到目标文件夹

    参数:
        src_folder: 源图片文件夹路径
        dst_folder: 目标文件夹路径
    """
    # 确保目标文件夹存在
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)

    # 获取源文件夹中所有图片文件并按名称排序
    image_files = sorted([f for f in os.listdir(src_folder)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))])

    # 每隔两张选择一张
    selected_images = image_files[::3]  # 从第0张开始，每隔两张选一张

    # 复制选中的图片到目标文件夹
    for i, image in enumerate(selected_images, 1):
        src_path = os.path.join(src_folder, image)
        dst_path = os.path.join(dst_folder, image)
        shutil.copy2(src_path, dst_path)
        print(f"已复制: {image} ({i}/{len(selected_images)})")

    print(f"\n完成！共复制了 {len(selected_images)} 张图片到 {dst_folder}")


# 使用示例
source_folder = r"F:\DY\pictures\12_1data\料堆未识别出来\2025-11-27-10-00-01"  # 替换为你的源文件夹路径
destination_folder = r"F:\DY\pictures\12_1data\1\料堆未识别出来"  # 替换为目标文件夹路径

select_images_every_two(source_folder, destination_folder)