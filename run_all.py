"""
run_all.py
qmkit v2.0 一键全流程运行入口：
1. 生成严谨双案例（汽车精密件 + 食品包材）与权威基准/非正态脏数据压测集
2. 运行 cli.py --demo all 生成全部高清图表与 3 份闭环 HTML 分析报告
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print("=" * 66)
    print("  qmkit v2.2 · 工业质量工程全闭环 + QMS/AQL + SECOM 8D/PFMEA 实战")
    print("=" * 66)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "generate_scenarios.py")], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "cli.py"), "--demo", "all"], check=True)
    print("\n" + "=" * 66)
    print("  [ALL DONE] 5 份质量分析 HTML 报告（含 SECOM 8D/PFMEA/CP 交付报告）已生成至 outputs/ 目录！")
    print("  运行 `python webapp.py` 可启动本地交互式 Web 工作台。")
    print("=" * 66)
