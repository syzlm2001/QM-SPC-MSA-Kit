"""
scripts/extract_secom.py
从官方 UCI SECOM 原始数据文件 (secom.data + secom_labels.data, 1567 批次 × 590 维传感器)
导出两份轻量级真实工业数据文件（供闭环压测、8D/PFMEA/CP 案例及 GitHub 仓库无损复用）：
1. data/real_benchmark/secom_sensor477_real.csv（单通道非正态 SPC 压测集）
2. data/real_benchmark/secom_top_sensors_real.csv（全部 1,567 批次 × Top 12 显著传感器原始值）
3. data/real_benchmark/secom_590_audit_meta.json（590 维原始数据完整性审计与全量 BH-FDR 统计基准）
"""

import json
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECOM_DIR = os.path.join(ROOT, "data", "real_benchmark", "secom")
OUT_CSV = os.path.join(ROOT, "data", "real_benchmark", "secom_sensor477_real.csv")
OUT_TOP_CSV = os.path.join(ROOT, "data", "real_benchmark", "secom_top_sensors_real.csv")
OUT_META_JSON = os.path.join(ROOT, "data", "real_benchmark", "secom_590_audit_meta.json")


def extract():
    x_path = os.path.join(SECOM_DIR, "secom.data")
    y_path = os.path.join(SECOM_DIR, "secom_labels.data")
    if not (os.path.exists(x_path) and os.path.exists(y_path)):
        raise FileNotFoundError(f"未找到 UCI SECOM 原始文件，请确认已解压至: {SECOM_DIR}")

    X = pd.read_csv(x_path, sep=r"\s+", header=None)
    y = pd.read_csv(y_path, sep=r"\s+", header=None, names=["Label", "Timestamp"])
    fail = (y["Label"] == 1).astype(int)

    # 1) 原轻量单通道数据集（保持向后兼容）
    out_df = pd.DataFrame({
        "RunID": np.arange(1, len(X) + 1),
        "Timestamp": y["Timestamp"].astype(str),
        "YieldStatus": np.where(y["Label"] == -1, "Pass", "Fail"),
        "Sensor_477": X[477],
        "Sensor_205": X[205],
    })
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 2) 全量 590 传感器数据完整性门控 + Mann-Whitney U + Benjamini-Hochberg FDR 筛查
    n_total = int(X.shape[1])
    n_const = int(sum(X[c].nunique(dropna=True) <= 1 for c in X.columns))
    n_high_miss = int(sum((X[c].nunique(dropna=True) > 1) and (X[c].isna().mean() > 0.20) for c in X.columns))
    valid_cols = [c for c in X.columns if X[c].nunique(dropna=True) >= 10 and X[c].isna().mean() <= 0.20]
    n_low_card = n_total - n_const - n_high_miss - len(valid_cols)

    rows = []
    for c in valid_cols:
        s = X[c]
        p_vals = s[fail == 0].dropna()
        f_vals = s[fail == 1].dropna()
        if len(f_vals) < 30:
            continue
        stat, p = stats.mannwhitneyu(f_vals, p_vals, alternative="two-sided")
        rb = 1.0 - (2.0 * stat) / (len(f_vals) * len(p_vals))
        iqr = float(np.subtract(*np.percentile(p_vals, [75, 25])))
        med_shift = float((f_vals.median() - p_vals.median()) / (iqr if iqr > 1e-9 else 1.0))
        q90, q10 = np.percentile(s.dropna(), [90, 10])
        hi_rate = float(fail[s >= q90].mean())
        lo_rate = float(fail[s <= q10].mean())
        direction = "HIGH" if float(f_vals.median()) > float(p_vals.median()) else "LOW"
        rr = (hi_rate / lo_rate) if (direction == "HIGH" and lo_rate > 0) else (
            (lo_rate / hi_rate) if (direction == "LOW" and hi_rate > 0) else float("nan")
        )
        rows.append({
            "sensor_id": int(c),
            "sensor_name": f"Sensor_{int(c)}",
            "missing_count": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100.0), 2),
            "p_value": float(p),
            "abs_rank_biserial": round(abs(float(rb)), 4),
            "drift_dir": direction,
            "pass_median": round(float(p_vals.median()), 4),
            "fail_median": round(float(f_vals.median()), 4),
            "median_shift_iqr": round(med_shift, 3),
            "top10_fail_pct": round(hi_rate * 100.0, 2),
            "bot10_fail_pct": round(lo_rate * 100.0, 2),
            "tail_risk_ratio": round(float(rr), 2) if np.isfinite(rr) else None,
        })

    screen_df = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(screen_df)
    q_vals = np.minimum.accumulate((screen_df["p_value"].values * m / np.arange(1, m + 1))[::-1])[::-1]
    screen_df["q_fdr"] = np.clip(q_vals, 0.0, 1.0)
    fdr_sig_count = int((screen_df["q_fdr"] < 0.05).sum())

    top12_ids = screen_df["sensor_id"].head(12).tolist()
    top_df = pd.DataFrame({
        "RunID": np.arange(1, len(X) + 1),
        "Timestamp": y["Timestamp"].astype(str),
        "YieldStatus": np.where(y["Label"] == -1, "Pass", "Fail"),
    })
    for sid in top12_ids:
        top_df[f"Sensor_{sid}"] = X[sid]
    top_df.to_csv(OUT_TOP_CSV, index=False, encoding="utf-8-sig")

    audit_meta = {
        "source": "UCI Machine Learning Repository - SECOM Semiconductor Manufacturing Dataset",
        "total_runs": int(len(X)),
        "fail_runs": int(fail.sum()),
        "pass_runs": int((fail == 0).sum()),
        "baseline_fail_rate_pct": round(float(fail.mean() * 100.0), 2),
        "baseline_ppm": int(round(float(fail.mean() * 1e6))),
        "total_sensors": n_total,
        "constant_sensors": n_const,
        "high_missing_sensors_gt20pct": n_high_miss,
        "low_cardinality_sensors": int(n_low_card),
        "valid_tested_sensors": int(m),
        "fdr_significant_sensors_lt005": fdr_sig_count,
        "top12_sensors": screen_df.head(12).to_dict(orient="records"),
    }
    with open(OUT_META_JSON, "w", encoding="utf-8") as f:
        json.dump(audit_meta, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] 已提取真实 UCI SECOM ({X.shape[0]}×{X.shape[1]}): "
        f"单通道={OUT_CSV}, Top12面板={OUT_TOP_CSV} ({len(top_df)}×{len(top_df.columns)}), "
        f"590维审计={OUT_META_JSON} (有效={m}, FDR<0.05显著={fdr_sig_count})"
    )


if __name__ == "__main__":
    extract()
