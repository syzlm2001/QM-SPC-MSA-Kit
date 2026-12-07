"""
qmkit/qc7.py
Gate 3 · QC 七大手法统计归因与物理工艺警戒阈值反推引擎：

1. pareto_analysis():                 柏拉图（降序频次、占比、累计占比 + 自动锁定 80% 关键少数 Vital Few）
2. stratification_analysis():         层别法（分组均值/标准差/超差率 + 单因素 ANOVA & Kruskal-Wallis 统计显著性 p 值）
3. correlation_threshold_analysis():  散布图回归分析（Pearson r、p 值、R²、线性回归方程）
                                      + 自动反推物理警戒阈值（直接给 8D-D5 设定防错报警停机参数！）
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


def pareto_analysis(
    df: pd.DataFrame,
    defect_col: str,
    count_col: Optional[str] = None,
    vital_few_threshold: float = 80.0,
) -> dict:
    """执行柏拉图（二八法则）分析，返回降序明细与占 80% 损失的关键少数缺陷。"""
    if defect_col not in df.columns:
        raise KeyError(f"柏拉图缺少缺陷分类列: '{defect_col}'")

    if count_col and count_col in df.columns:
        grouped = df.groupby(defect_col)[count_col].sum().sort_values(ascending=False)
    else:
        grouped = df[defect_col].value_counts()

    total = float(grouped.sum())
    if total <= 0:
        raise ValueError("柏拉图总不良件数必须大于 0。")

    items: List[dict] = []
    cum = 0.0
    vital_few: List[str] = []
    prev_cum = 0.0

    for name, cnt in grouped.items():
        pct = float(cnt) / total * 100.0
        cum += pct
        is_vital = prev_cum < vital_few_threshold
        if is_vital:
            vital_few.append(str(name))
        items.append({
            "defect": str(name),
            "count": int(cnt) if float(cnt).is_integer() else round(float(cnt), 2),
            "pct": round(pct, 2),
            "cum_pct": round(cum, 2),
            "is_vital_few": is_vital,
        })
        prev_cum = cum

    return {
        "total_defects": int(total) if total.is_integer() else round(total, 2),
        "top_defect": items[0]["defect"],
        "top_defect_pct": items[0]["pct"],
        "vital_few": vital_few,
        "items": items,
    }


def stratification_analysis(
    df: pd.DataFrame,
    val_col: str,
    group_col: str,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    alpha: float = 0.05,
) -> dict:
    """
    执行层别法分析 + 组间统计显著性检验（单因素 ANOVA + 非参数 Kruskal-Wallis）：
    证明不同机台/班次/批次之间的质量差异是统计显著的（而非抽样巧合）。
    """
    for c in (val_col, group_col):
        if c not in df.columns:
            raise KeyError(f"层别法缺少必要列: '{c}'")

    groups_data = []
    group_stats = []
    for g_name, sub in df.groupby(group_col, sort=True):
        vals = sub[val_col].dropna().astype(float).values
        if len(vals) == 0:
            continue
        groups_data.append(vals)
        ooc = 0
        if usl is not None:
            ooc += int(np.sum(vals > usl))
        if lsl is not None:
            ooc += int(np.sum(vals < lsl))
        group_stats.append({
            "group": str(g_name),
            "n": int(len(vals)),
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
            "min": round(float(np.min(vals)), 5),
            "max": round(float(np.max(vals)), 5),
            "ooc_count": ooc,
            "ooc_rate_pct": round(ooc / len(vals) * 100.0, 2),
        })

    if len(groups_data) < 2:
        raise ValueError(f"层别法分组列 '{group_col}' 至少需要 2 个有效分组才能做对比检验。")

    f_stat, p_anova = stats.f_oneway(*groups_data)
    kw_stat, p_kw = stats.kruskal(*groups_data)

    significant = (float(p_anova) < alpha) or (float(p_kw) < alpha)
    worst_group = max(group_stats, key=lambda d: (d["ooc_rate_pct"], -d["mean"]))

    conclusion = (
        f"按 '{group_col}' 分层后，组间差异具有极高统计显著性（ANOVA p={float(p_anova):.4e}, Kruskal-Wallis p={float(p_kw):.4e} < {alpha}），"
        f"重点异常源锁定为【{worst_group['group']}】（均值={worst_group['mean']}, 超规格率={worst_group['ooc_rate_pct']}%）。"
        if significant
        else f"按 '{group_col}' 分层后，各组间无显著统计差异（ANOVA p={float(p_anova):.4f} ≥ {alpha}），建议排查其他分层维度。"
    )

    return {
        "group_col": group_col,
        "significant": significant,
        "anova_F": round(float(f_stat), 4),
        "anova_p": float(p_anova),
        "kruskal_H": round(float(kw_stat), 4),
        "kruskal_p": float(p_kw),
        "worst_group": worst_group["group"],
        "groups": group_stats,
        "conclusion": conclusion,
    }


def correlation_threshold_analysis(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    sigma_within: Optional[float] = None,
    safety_margin_sigma: float = 3.0,
) -> dict:
    """
    散布图相关性分析 + 线性回归物理警戒阈值反推（直接对接 8D-D5 防错参数设定）：
    - 计算皮尔逊 r、双侧 p 值、决定系数 R²、斜率 slope 与截距 intercept
    - 若提供 LSL/USL 及过程组内波动 sigma_within，自动反推“触发报警/停机的工艺参数临界值 X_alert”
    """
    for c in (x_col, y_col):
        if c not in df.columns:
            raise KeyError(f"散布图分析缺少必要列: '{c}'")

    sub = df[[x_col, y_col]].dropna().astype(float)
    x = sub[x_col].values
    y = sub[y_col].values
    if len(x) < 5:
        raise ValueError("散布图回归分析至少需要 5 组有效成对数据。")

    lin = stats.linregress(x, y)
    r_val = float(lin.rvalue)
    p_val = float(lin.pvalue)
    r2 = r_val ** 2
    slope = float(lin.slope)
    intercept = float(lin.intercept)

    abs_r = abs(r_val)
    if abs_r >= 0.8:
        strength = "强相关"
    elif abs_r >= 0.5:
        strength = "中等相关"
    elif abs_r >= 0.3:
        strength = "弱相关"
    else:
        strength = "无显著线性相关"
    direction = "负相关" if r_val < 0 else "正相关"

    # 反推工艺参数警戒阈值（预留 safety_margin_sigma * sigma_within 安全缓冲带）
    margin = (safety_margin_sigma * sigma_within) if (sigma_within is not None and sigma_within > 0) else 0.0
    threshold_info: Dict[str, Any] = {}
    if abs(slope) > 1e-12 and abs_r >= 0.5 and p_val < 0.05:
        if lsl is not None:
            safe_y_lsl = lsl + margin
            x_at_lsl = (lsl - intercept) / slope
            x_alert_lsl = (safe_y_lsl - intercept) / slope
            threshold_info["lsl_critical_x"] = round(float(x_at_lsl), 2)
            threshold_info["lsl_safe_alert_x"] = round(float(x_alert_lsl), 2)
            threshold_info["lsl_rule"] = (
                f"当 {x_col} {'≥' if slope < 0 else '≤'} {x_alert_lsl:.2f} 时触发自动报警停机"
                f"（对应安全保护线 Y={safe_y_lsl:.4f}，距 LSL={lsl} 预留 {safety_margin_sigma:.0f}σ 缓冲）"
            )
        if usl is not None:
            safe_y_usl = usl - margin
            x_at_usl = (usl - intercept) / slope
            x_alert_usl = (safe_y_usl - intercept) / slope
            threshold_info["usl_critical_x"] = round(float(x_at_usl), 2)
            threshold_info["usl_safe_alert_x"] = round(float(x_alert_usl), 2)
            threshold_info["usl_rule"] = (
                f"当 {x_col} {'≥' if slope > 0 else '≤'} {x_alert_usl:.2f} 时触发自动报警停机"
                f"（对应安全保护线 Y={safe_y_usl:.4f}，距 USL={usl} 预留 {safety_margin_sigma:.0f}σ 缓冲）"
            )

    return {
        "x_col": x_col,
        "y_col": y_col,
        "n": int(len(x)),
        "pearson_r": round(r_val, 4),
        "p_value": p_val,
        "r_squared": round(r2, 4),
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "summary": f"{strength}（{direction}，r={r_val:.3f}, R²={r2:.3f}, p={p_val:.2e}）",
        "threshold_recommendation": threshold_info,
    }
