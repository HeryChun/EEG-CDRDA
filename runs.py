#!/usr/bin/env python3
"""
依次执行 ./a.py 文件，传入参数 subject=i，i从1到10
每次等待上一个执行完成再执行下一个
"""

import subprocess
import sys
import time
import os



def run_with_live_output(begin, end):
    """实时显示输出（不等到命令结束才显示）"""
    print("开始执行（实时显示输出）...")

    # for i in range(begin, end+1):
    for i in [50,49,48,47,46,45,44,43,42,41]:
        print(f"\n{'=' * 50}")
        print(f"正在执行第 {i} 次: subject={i}")
        print(f"{'=' * 50}")

        # ✅ 正确的方式：列表中的每个元素都是字符串
        cmd = [
            'D:\\Users\\hm\\.conda\\envs\\hm_tf_2.6\\python.exe',  # str: Python解释器路径
            "main.py",  # str: 脚本文件名
            "--n_targetSub",  # str: 参数名
            str(i)  # str: 参数值（转换为字符串）
        ]
        # print(f"执行命令: {' '.join(cmd)}")

        try:
            # 方法2: 使用 subprocess.Popen() 实时输出
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # 合并错误到输出
                text=True,  # 文本模式
                encoding='utf-8',
                errors='ignore'
            )

            # 实时读取并打印输出
            for line in process.stdout:
                print(line, end='', flush=True)

            # 等待进程完成
            process.wait()

            print(f"返回码: {process.returncode}")



        except Exception as e:
            print(f"❌ 执行时发生错误: {e}")
            import traceback
            traceback.print_exc()


def main(begin, end):
    """主函数"""
    print("=" * 60)
    print("Python 脚本执行器")
    print("依次执行 ./BCI_DA.py")
    print("=" * 60)

    # 记录开始时间
    start_time = time.time()
    run_with_live_output(begin, end)

    # 计算总耗时
    end_time = time.time()
    total_time = end_time - start_time
    print(f"\n总耗时: {total_time:.2f} 秒")


if __name__ == "__main__":
    try:
        begin = 1
        end = 54
        main(begin, end)
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)