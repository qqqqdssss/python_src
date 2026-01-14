import os
import shutil
from pathlib import Path


def rename_files_sequential_by_name(source_folder, target_folder, start_number=1):
    """
    按文件名排序重命名文件
    """
    # 创建目标文件夹
    Path(target_folder).mkdir(parents=True, exist_ok=True)

    # 获取源文件夹中的所有文件并按文件名排序
    files = sorted([f for f in Path(source_folder).iterdir() if f.is_file()])

    # 重命名文件
    for i, file_path in enumerate(files, start=start_number):
        extension = file_path.suffix
        new_filename = f"{i:04d}{extension}"
        new_filepath = Path(target_folder) / new_filename

        shutil.copy2(file_path, new_filepath)
        print(f"已复制: {file_path.name} -> {new_filename}")


# 使用示例
if __name__ == "__main__":
    source = r"F:\DY\AfterImages"
    target = r"F:\DY\biaoding\image"

    rename_files_sequential_by_name(source, target)