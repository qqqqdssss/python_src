import os
import shutil


def modify_yolo_labels(input_dir, output_dir):
    """
    修改YOLO分割标注文件的类别索引
    :param input_dir: 原始标注文件夹路径
    :param output_dir: 修改后的输出文件夹路径
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 类别映射规则
    class_mapping = {
        0: 2,#就是mask转换后中的类别0换成与saidi.yaml中对应的类别2
        1: 3,
        2: 4,
        3: 7,
        4: 8,
        5: 9,
        6: 11,
    }
    # 类别2,3,4保持不变（不需要在映射字典中特别指定）

    # 遍历所有txt文件
    for filename in os.listdir(input_dir):
        if filename.endswith(".txt"):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
                for line in f_in:
                    parts = line.strip().split()
                    if not parts:  # 跳过空行
                        continue

                    # 获取当前类别索引
                    class_idx = int(parts[0])

                    # 应用映射规则
                    new_class = class_mapping.get(class_idx, class_idx)

                    # 构建新行（保留原始坐标数据）
                    new_line = f"{new_class} {' '.join(parts[1:])}\n"
                    f_out.write(new_line)


if __name__ == "__main__":
    # 配置路径（请根据实际情况修改）
    input_folder = r"E:\DDYY\dataset\labels"  # 原始标注文件夹
    output_folder = r"E:\DDYY\dataset\new_labels"  # 修改后保存的文件夹

    modify_yolo_labels(input_folder, output_folder)
    print(f"标注修改完成！修改后的文件已保存至: {output_folder}")