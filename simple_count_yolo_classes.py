import os
import glob
from collections import Counter

# 直接在这里设置你的文件夹路径
FOLDER_PATH = r"E:\saidi_dataset\labels\val"  # 修改为你的实际路径


def count_yolo_classes():
    """
    统计YOLO标注文件中各个类别的数量
    """
    class_counter = Counter()

    # 检查路径是否存在
    if not os.path.exists(FOLDER_PATH):
        print(f"错误：路径 '{FOLDER_PATH}' 不存在")
        return

    # 获取所有txt文件
    txt_files = glob.glob(os.path.join(FOLDER_PATH, "*.txt"))

    if not txt_files:
        print(f"在 '{FOLDER_PATH}' 中没有找到txt文件")
        return

    print(f"找到 {len(txt_files)} 个标注文件，开始统计...")

    # 统计类别
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        class_id = line.split()[0]
                        class_counter[class_id] += 1
        except Exception as e:
            print(f"处理文件 {os.path.basename(txt_file)} 时出错: {e}")

    # 显示结果
    print(f"\n统计完成！共 {sum(class_counter.values())} 个目标，{len(class_counter)} 个类别")
    print("\n类别分布:")
    for class_id in sorted(class_counter.keys(), key=int):
        print(f"  类别 {class_id}: {class_counter[class_id]} 个")

    return class_counter


if __name__ == "__main__":
    count_yolo_classes()