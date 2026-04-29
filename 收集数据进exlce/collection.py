import os
import re
from openpyxl import load_workbook

g_dataset_name = 'A'

def extract_values_from_log(log_file):
    """从training_log.txt的最后一行提取acc和kappa值"""
    try:
        with open(log_file, 'r') as f:
            lines = f.readlines()

            last_line = lines[-1] if lines else ""

            acc_match = re.search(r'is: ([\d.]+) ', last_line)
            acc = acc_match.group(1) if acc_match else "N/A"

            # 匹配括号内的浮点数
            kappa_match = re.search(r' \(([\d.]+)\)', last_line)
            kappa = kappa_match.group(1) if kappa_match else "N/A"

            # 匹配f1_macro
            f1_macro_match = re.search(r'f1_macro: ([\d.]+) ', last_line)
            f1_macro = f1_macro_match.group(1) if f1_macro_match else "N/A"


            return acc, kappa, f1_macro
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
        return "N/A", "N/A"


def extract_values_from_first_file(log_file):
    """从training_log.txt的最后一行提取acc和kappa值"""
    try:
        with open(log_file, 'r') as f:
            lines = f.readlines()
            last_line = lines[-1] if lines else ""

            # 提取acc值
            acc_match = re.search(r'is: ([^\s]+)', last_line)
            acc = acc_match.group(1) if acc_match else "N/A"

            return acc
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
        return "N/A", "N/A"


def update_excel(excel_file, sorted_folders):
    """按顺序将数据写入Excel"""
    try:
        wb = load_workbook(excel_file)
        ws = wb.active

        # 清空第旧数据（保留表头）
        for col in range(2, ws.max_column + 1):
            ws.cell(row=1, column=col, value="")
            ws.cell(row=2, column=col, value="")
            ws.cell(row=3, column=col, value="")

        # 按顺序写入新数据
        for idx, (folder_name, acc, kappa, f1_macro) in enumerate(sorted_folders, start=2):
            ws.cell(row=1, column=idx, value=float(acc)*100 if acc != "N/A" else acc)
            ws.cell(row=2, column=idx, value=float(kappa) if kappa != "N/A" else kappa)
            ws.cell(row=3, column=idx, value=float(f1_macro) if f1_macro != "N/A" else f1_macro)

        wb.save(excel_file)
        print(f"Excel updated with {len(sorted_folders)} folders in order.")
    except Exception as e:
        print(f"Error updating Excel: {e}")


def process_folders(root_dir, excel_file):
    """遍历并处理符合s+数字格式的文件夹"""
    folders_data = []

    for folder_name in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder_name)

        match = re.match(r'^s(\d+)', folder_name)

        # 检查文件夹名格式是否为s+数字（如s1, s2,...）
        if os.path.isdir(folder_path) and match:
            # 预训练数据
            first_file = os.path.join(folder_path, "training_log.txt")
            acc, kappa, f1_macro = extract_values_from_log(first_file)
            # 提取数字部分用于排序
            folder_num = match.group(1)
            folders_data.append((int(folder_num), folder_name, acc, kappa, f1_macro))

    # 按文件夹数字编号排序
    sorted_folders = sorted(folders_data, key=lambda x: x[0])
    # 提取排序后的（文件夹名, ....）
    sorted_data = []
    for _, name, acc, kappa, f1_macro in sorted_folders:
        print((name, acc, kappa, f1_macro))
        sorted_data.append((name, acc, kappa, f1_macro))

    update_excel(excel_file, sorted_data)


# 使用示例
if __name__ == "__main__":
    # root_directory = f"D:/Users/hm/work/DRDA+DNA+GH/DRDA+DNA+GH-choose4/Model_and_Result/DRDA/id=1.4.3.2.1/{g_dataset_name}/1"  # 替换为实际路径
    root_directory = f"../Model_and_Result/history/"
    g_dataset_name = 'OpenBMI'    # A B HighGamma OpenBMI MI5-1
    root_directory += g_dataset_name
    excel_filename = f'{root_directory}/temp_RESULT.xlsx'

    # 初始化Excel文件（如果不存在）
    if not os.path.exists(excel_filename):
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.cell(row=1, column=1, value="acc")
        ws.cell(row=2, column=1, value="kappa")
        ws.cell(row=3, column=1, value="f1_macro")
        wb.save(excel_filename)

    process_folders(root_directory, excel_filename)