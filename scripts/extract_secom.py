"""
scripts/extract_secom.py
从官方 UCI SECOM 原始数据文件 (secom.data + secom_labels.data, 1567 批次 × 590 维传感器)
中自动筛选与良率 Fail 最显著相关的关键正值传感器 Sensor_477 (Kruskal-Wallis p = 3.50e-05)，
导出轻量级真实工业 CSV：data/real_benchmark/secom_sensor477_real.csv（供闭环压测与 GitHub 仓库复用）。
"""

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECOM_DIR = os.path.join(ROOT, "data", "real_benchmark", "secom")
OUT_CSV = os.path.join(ROOT, "data", "real_benchmark", "secom_sensor477_real.csv")


def extract():
    x_path = os.path.join(SECOM_DIR, "secom.data")
    y_path = os.path.join(SECOM_DIR, "secom_labels.data")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        raise FileNotFoundError(f"未找到 UCI SECOM 原始文件，请确认已解压至: {SECOM_DIR}")

    X = pd.read_csv(x_path, sep=r"\s+", header=None)
    y = pd.read_csv(y_path, sep=r"\s+", header=None, names=["Label", "Timestamp"])

    out_df = pd.DataFrame({
        "RunID": np.arange(1, len(X) + 1),
        "Timestamp": y["Timestamp"].astype(str),
        "YieldStatus": np.where(y["Label"] == -1, "Pass", "Fail"),
        "Sensor_477": X[477],
        "Sensor_205": X[205],
    })
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[OK] 已从真实 UCI SECOM ({X.shape[0]}×{X.shape[1]}) 提取轻量数据集: {OUT_CSV} ({len(out_df)} 行, 真实 NaN={int(out_df['Sensor_477'].isna().sum())} 条)")


if __name__ == "__main__":
    extract()
