"""
qmkit/spc.py
Gate 2 · SPC 统计过程控制与过程能力专业引擎（AIAG SPC 第 2 版 + ISO 22514-2）：

核心能力：
1. check_normality():     前置正态性门控（Shapiro-Wilk + Minitab 默认 Anderson-Darling + 偏度/峰度）
2. detect_nelson_rules(): 完整 8 条 Nelson 判异规则引擎（可灵活配置启用规则子集）
3. calc_capability():     支持双边/单边规格的 Cp/Cpk/Pp/Ppk + PPM 换算
                          + 非正态双兜底（ISO 22514-2 Clements 百分位法 + Box-Cox 幂变换）
4. run_spc_analysis():    多图型自适应控制图引擎（Xbar-R / Xbar-S / I-MR）
                          + 严格 Phase I（建基准受控校验） vs Phase II（实时监控）隔离
                          + 自动工程诊断（区分精度不足、中心偏心、非正态、过程未受控）
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import constants


# ==========================================================
# 1. 正态性检验门控（Shapiro-Wilk + Anderson-Darling）
# ==========================================================
def _ad_p_value(a2: float, n: int) -> float:
    """D'Agostino & Stephens (1986) 经典 Anderson-Darling 正态性近似 p 值公式（与 Minitab 一致）。"""
    a2_star = a2 * (1.0 + 0.75 / n + 2.25 / (n ** 2))
    if a2_star >= 0.6:
        p = math.exp(1.2937 - 5.709 * a2_star + 0.0186 * (a2_star ** 2))
    elif a2_star >= 0.34:
        p = math.exp(0.9177 - 4.279 * a2_star - 1.38 * (a2_star ** 2))
    elif a2_star >= 0.20:
        p = 1.0 - math.exp(-8.318 + 42.796 * a2_star - 59.938 * (a2_star ** 2))
    else:
        p = 1.0 - math.exp(-13.436 + 101.14 * a2_star - 223.73 * (a2_star ** 2))
    return float(min(1.0, max(0.0, p)))


def check_normality(values: Sequence[float], alpha: float = 0.05) -> dict:
    """执行 Shapiro-Wilk + Anderson-Darling 双重正态性门控检验。"""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n < 8:
        return {
            "n": n, "is_normal": False, "alpha": alpha,
            "shapiro_stat": None, "shapiro_p": None,
            "ad_stat": None, "ad_p": None,
            "skewness": None, "kurtosis": None,
            "note": f"样本量 n={n} 过少（建议 >= 25），无法可靠判断正态性。",
        }

    try:
        ad_res = stats.anderson(arr, dist="norm", method="interpolate")
    except TypeError:
        ad_res = stats.anderson(arr, dist="norm")
    ad_stat = float(ad_res.statistic)
    ad_p = _ad_p_value(ad_stat, n)

    if n <= 5000:
        sw_stat, sw_p = stats.shapiro(arr)
        sw_stat, sw_p = float(sw_stat), float(sw_p)
        is_normal = (sw_p >= alpha) and (ad_p >= alpha)
    else:
        sw_stat, sw_p = None, None
        is_normal = ad_p >= alpha

    skew = float(stats.skew(arr, bias=False))
    kurt = float(stats.kurtosis(arr, bias=False))  # excess kurtosis

    if is_normal:
        note = f"通过正态性检验（A-D p={ad_p:.4f} ≥ {alpha}），可直接采用传统正态 Cpk/Ppk 公式。"
    else:
        note = (
            f"未通过正态性检验（A-D p={ad_p:.4f} < {alpha}，偏度={skew:.2f}），"
            "传统正态 Cpk 可能失真，已自动启用非正态 Clements 百分位法与 Box-Cox 变换兜底！"
        )

    return {
        "n": n,
        "alpha": alpha,
        "is_normal": is_normal,
        "shapiro_stat": round(sw_stat, 5) if sw_stat is not None else None,
        "shapiro_p": round(sw_p, 5) if sw_p is not None else None,
        "ad_stat": round(ad_stat, 5),
        "ad_p": round(ad_p, 5),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "note": note,
    }


# ==========================================================
# 2. 完整 8 条 Nelson 判异规则引擎
# ==========================================================
NELSON_RULE_DESC = {
    1: "R1: 任意1点超出±3σ控制限（突发特殊原因）",
    2: "R2: 连续9点落在中心线同侧（均值系统性偏移）",
    3: "R3: 连续6点持续递增或递减（趋势漂移/磨损结垢）",
    4: "R4: 连续14点上下交替振荡（双机台/双模腔混料）",
    5: "R5: 连续3点中2点在同侧2σ外（偏移早期预警）",
    6: "R6: 连续5点中4点在同侧1σ外（持续小幅偏移）",
    7: "R7: 连续15点全在±1σ内（分层未拆分或数据失真）",
    8: "R8: 连续8点全在±1σ外两侧（混合分布或过度调机）",
}


def detect_nelson_rules(
    values: Sequence[float],
    cl: float,
    sigma_line: float,
    labels: Optional[Sequence[Any]] = None,
    enabled_rules: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> List[dict]:
    """
    在控制图序列上执行完整 8 条 Nelson 判异规则检测。
    参数:
        values: 控制图纵轴数值序列（如 Xbar 或单值 I）
        cl: 中心线 CL
        sigma_line: 控制图 1σ 宽度 = (UCL - CL) / 3
        labels: 每个点对应的标签（如子组号 Subgroup，默认 1..N）
        enabled_rules: 启用的规则编号集合（默认全部 1~8）
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if labels is None:
        labels = list(range(1, n + 1))
    rules_set = set(enabled_rules)
    if sigma_line <= 0:
        return []

    z = (arr - cl) / sigma_line
    alerts: List[dict] = []

    for i in range(n):
        hit_codes: List[int] = []

        # Rule 1: 1 点超出 ±3σ
        if 1 in rules_set and abs(z[i]) > 3.0:
            hit_codes.append(1)

        # Rule 2: 连续 9 点在中心线同侧
        if 2 in rules_set and i >= 8:
            win = z[i - 8 : i + 1]
            if np.all(win > 0) or np.all(win < 0):
                hit_codes.append(2)

        # Rule 3: 连续 6 点严格递增或递减
        if 3 in rules_set and i >= 5:
            diffs = np.diff(arr[i - 5 : i + 1])
            if np.all(diffs > 0) or np.all(diffs < 0):
                hit_codes.append(3)

        # Rule 4: 连续 14 点上下交替（13 个相邻差分符号严格正负交替）
        if 4 in rules_set and i >= 13:
            diffs = np.diff(arr[i - 13 : i + 1])
            if np.all(diffs != 0) and np.all(diffs[:-1] * diffs[1:] < 0):
                hit_codes.append(4)

        # Rule 5: 连续 3 点中至少 2 点落在同侧 >2σ（且包含当前点触发避免冗余延迟）
        if 5 in rules_set and i >= 2:
            win = z[i - 2 : i + 1]
            if (np.sum(win > 2.0) >= 2 and z[i] > 2.0) or (np.sum(win < -2.0) >= 2 and z[i] < -2.0):
                hit_codes.append(5)

        # Rule 6: 连续 5 点中至少 4 点落在同侧 >1σ
        if 6 in rules_set and i >= 4:
            win = z[i - 4 : i + 1]
            if (np.sum(win > 1.0) >= 4 and z[i] > 1.0) or (np.sum(win < -1.0) >= 4 and z[i] < -1.0):
                hit_codes.append(6)

        # Rule 7: 连续 15 点落在 ±1σ 内（C 区）
        if 7 in rules_set and i >= 14:
            if np.all(np.abs(z[i - 14 : i + 1]) < 1.0):
                hit_codes.append(7)

        # Rule 8: 连续 8 点落在 ±1σ 外（两侧均可）
        if 8 in rules_set and i >= 7:
            if np.all(np.abs(z[i - 7 : i + 1]) > 1.0):
                hit_codes.append(8)

        if hit_codes:
            alerts.append({
                "index": i,
                "label": labels[i],
                "value": round(float(arr[i]), 5),
                "z_score": round(float(z[i]), 3),
                "rule_codes": hit_codes,
                "rules": [NELSON_RULE_DESC[c] for c in hit_codes],
            })
    return alerts


# ==========================================================
# 3. 过程能力计算（正态 + 非正态 Clements / Box-Cox + PPM）
# ==========================================================
def _calc_ppm(mean: float, sigma: float, usl: Optional[float], lsl: Optional[float]) -> float:
    if sigma <= 0:
        return 0.0
    p_hi = float(1.0 - stats.norm.cdf((usl - mean) / sigma)) if usl is not None else 0.0
    p_lo = float(stats.norm.cdf((lsl - mean) / sigma)) if lsl is not None else 0.0
    return (p_hi + p_lo) * 1e6


def _calc_clements_nonnormal(arr: np.ndarray, usl: Optional[float], lsl: Optional[float]) -> dict:
    """ISO 22514-2 非参数百分位法（Clements 法，适用于偏态/非正态分布）。"""
    q_lo, q_med, q_hi = np.percentile(arr, [0.135, 50.0, 99.865])
    pp = None
    if usl is not None and lsl is not None and (q_hi - q_lo) > 0:
        pp = (usl - lsl) / (q_hi - q_lo)

    ppu = (usl - q_med) / (q_hi - q_med) if (usl is not None and (q_hi - q_med) > 0) else None
    ppl = (q_med - lsl) / (q_med - q_lo) if (lsl is not None and (q_med - q_lo) > 0) else None
    candidates = [v for v in (ppu, ppl) if v is not None]
    ppk = min(candidates) if candidates else None

    return {
        "method": "ISO 22514-2 Clements 百分位法",
        "q_0135": round(float(q_lo), 5),
        "median": round(float(q_med), 5),
        "q_99865": round(float(q_hi), 5),
        "Pp_nonnormal": round(float(pp), 3) if pp is not None else None,
        "Ppk_nonnormal": round(float(ppk), 3) if ppk is not None else None,
    }


def _calc_boxcox_capability(arr: np.ndarray, usl: Optional[float], lsl: Optional[float]) -> Optional[dict]:
    """Box-Cox 幂变换能力评估（要求全部数据与规格限严格 > 0）。"""
    if np.any(arr <= 0):
        return None
    if (usl is not None and usl <= 0) or (lsl is not None and lsl <= 0):
        return None
    try:
        # 遵循 Minitab 工程标准，在硬边界 [-5, 5] 内极大似然寻优 Box-Cox λ，彻底杜绝无界指数上溢
        opt = optimize.minimize_scalar(
            lambda lam: -float(stats.boxcox_llf(lam, arr)),
            bounds=(-5.0, 5.0),
            method="bounded",
        )
        lmbda = float(opt.x)
        transformed = stats.boxcox(arr, lmbda=lmbda)
        if not np.all(np.isfinite(transformed)):
            return None
    except Exception:
        return None

    def _bc_val(v: float) -> float:
        return math.log(v) if abs(lmbda) < 1e-8 else (v ** lmbda - 1.0) / lmbda

    t_usl = _bc_val(usl) if usl is not None else None
    t_lsl = _bc_val(lsl) if lsl is not None else None
    t_mean = float(np.mean(transformed))
    t_sd = float(np.std(transformed, ddof=1))
    if t_sd <= 0:
        return None

    t_norm = check_normality(transformed)
    pp = (t_usl - t_lsl) / (6.0 * t_sd) if (t_usl is not None and t_lsl is not None) else None
    ppu = (t_usl - t_mean) / (3.0 * t_sd) if t_usl is not None else None
    ppl = (t_mean - t_lsl) / (3.0 * t_sd) if t_lsl is not None else None
    cands = [v for v in (ppu, ppl) if v is not None]
    ppk = min(cands) if cands else None

    return {
        "method": "Box-Cox 幂变换法",
        "lambda": round(float(lmbda), 4),
        "transformed_is_normal": t_norm["is_normal"],
        "transformed_ad_p": t_norm["ad_p"],
        "Pp_boxcox": round(float(pp), 3) if pp is not None else None,
        "Ppk_boxcox": round(float(ppk), 3) if ppk is not None else None,
    }


def calc_capability(
    values: Sequence[float],
    sigma_within: float,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    is_in_control: bool = True,
) -> dict:
    """计算完整过程能力指标（支持双边/单边规格 + 正态门控 + 非正态双兜底 + PPM + 工程诊断）。"""
    if usl is None and lsl is None:
        raise ValueError("计算过程能力至少需要提供 USL 或 LSL 之一。")
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    mean_val = float(np.mean(arr))
    sigma_overall = float(np.std(arr, ddof=1))

    normality = check_normality(arr)

    # 短期能力 Cp / Cpk（依赖 sigma_within）
    cp = (usl - lsl) / (6.0 * sigma_within) if (usl is not None and lsl is not None and sigma_within > 0) else None
    cpu = (usl - mean_val) / (3.0 * sigma_within) if (usl is not None and sigma_within > 0) else None
    cpl = (mean_val - lsl) / (3.0 * sigma_within) if (lsl is not None and sigma_within > 0) else None
    cpk_cands = [v for v in (cpu, cpl) if v is not None]
    cpk = min(cpk_cands) if cpk_cands else None

    # 长期性能 Pp / Ppk（依赖 sigma_overall）
    pp = (usl - lsl) / (6.0 * sigma_overall) if (usl is not None and lsl is not None and sigma_overall > 0) else None
    ppu = (usl - mean_val) / (3.0 * sigma_overall) if (usl is not None and sigma_overall > 0) else None
    ppl = (mean_val - lsl) / (3.0 * sigma_overall) if (lsl is not None and sigma_overall > 0) else None
    ppk_cands = [v for v in (ppu, ppl) if v is not None]
    ppk = min(ppk_cands) if ppk_cands else None

    # 实测超规格统计与预期 PPM
    ooc_mask = np.zeros(n, dtype=bool)
    if usl is not None:
        ooc_mask |= (arr > usl)
    if lsl is not None:
        ooc_mask |= (arr < lsl)
    ooc_count = int(np.sum(ooc_mask))
    ppm_observed = round(ooc_count / n * 1e6, 1) if n > 0 else 0.0
    ppm_within = round(_calc_ppm(mean_val, sigma_within, usl, lsl), 1)
    ppm_overall = round(_calc_ppm(mean_val, sigma_overall, usl, lsl), 1)

    # 若未通过正态性检验，自动启用非正态双兜底
    nonnormal_clements = None
    nonnormal_boxcox = None
    if not normality["is_normal"]:
        nonnormal_clements = _calc_clements_nonnormal(arr, usl, lsl)
        nonnormal_boxcox = _calc_boxcox_capability(arr, usl, lsl)

    # 自动工程诊断
    warnings_list: List[str] = []
    if not is_in_control:
        warnings_list.append("【过程未受控警告】控制图存在特殊原因失控点，传统短期 Cpk 不具备统计预测意义，请先消除异常并参考长期 Ppk。")
    if not normality["is_normal"]:
        warnings_list.append("【非正态警告】数据未通过正态性检验，传统 Cpk/Ppk 存在失真风险，已提供 Clements 非参数与 Box-Cox 评估结果。")

    diagnosis = ""
    if cp is not None and cpk is not None and cp >= constants.SPC_CPK_TARGET and cpk < constants.SPC_CPK_TARGET:
        diagnosis = (
            f"【中心偏心诊断】过程潜力 Cp={cp:.3f} 达标，但实际能力 Cpk={cpk:.3f} 不足 —— "
            "说明模具/设备固有精度没问题，仅均值中心偏移，调准工艺中心参数即可救回，无需重开模具！"
        )
    elif cpk is not None and cpk >= constants.SPC_CPK_TARGET and is_in_control and normality["is_normal"]:
        diagnosis = f"过程受控且正态，能力充足（Cpk={cpk:.3f} ≥ {constants.SPC_CPK_TARGET}，Ppk={ppk:.3f}）。"
    elif cpk is not None and cpk < constants.SPC_CPK_TARGET:
        diagnosis = f"过程能力不足（Cpk={cpk:.3f} < {constants.SPC_CPK_TARGET}，预期长期不良率约 {ppm_overall:.0f} PPM），需排查变差源或启动改善。"

    return {
        "n": n,
        "mean": round(mean_val, 5),
        "sigma_within": round(sigma_within, 6),
        "sigma_overall": round(sigma_overall, 6),
        "usl": usl,
        "lsl": lsl,
        "Cp": round(float(cp), 3) if cp is not None else None,
        "Cpk": round(float(cpk), 3) if cpk is not None else None,
        "Pp": round(float(pp), 3) if pp is not None else None,
        "Ppk": round(float(ppk), 3) if ppk is not None else None,
        "ooc_spec_count": ooc_count,
        "ppm_observed": ppm_observed,
        "ppm_within": ppm_within,
        "ppm_overall": ppm_overall,
        "is_in_control": is_in_control,
        "normality": normality,
        "nonnormal_clements": nonnormal_clements,
        "nonnormal_boxcox": nonnormal_boxcox,
        "warnings": warnings_list,
        "diagnosis": diagnosis,
    }


# ==========================================================
# 4. 多图型自适应 SPC 引擎（Phase I 建限 + Phase II 监控）
# ==========================================================
def run_spc_analysis(
    df: pd.DataFrame,
    val_col: str,
    subgroup_col: Optional[str] = None,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    chart_type: str = "auto",
    phase1_end: Optional[int] = None,
    enabled_rules: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
) -> dict:
    """
    运行完整 SPC 分析（自动适配 Xbar-R / Xbar-S / I-MR，严格隔离 Phase I 与 Phase II）：

    参数:
        df: 经 Gate 0 清洗后的 DataFrame
        val_col: CTQ 测量值列名
        subgroup_col: 子组列名；若为 None 或每组样本量=1，则自动使用 I-MR 单值移动极差图
        usl, lsl: 规格上下限（支持双边或单边）
        chart_type: "auto" | "xbar_r" | "xbar_s" | "i_mr"
        phase1_end: Phase I 基准点个数（如前 18 个子组/前 20 个单值）；若为 None 则全量作 Phase I
        enabled_rules: 启用的 Nelson 判异规则编号（默认 1~8 全开）
    """
    if val_col not in df.columns:
        raise KeyError(f"SPC 数据缺少测量列: '{val_col}'")

    work = df.copy()

    # 判定控制图类型
    if subgroup_col is None or subgroup_col not in work.columns:
        detected_type = "i_mr"
        subgroup_size = 1
    else:
        sizes = work.groupby(subgroup_col, sort=False)[val_col].count()
        unique_sizes = sizes.unique()
        if len(unique_sizes) != 1:
            raise ValueError(f"子组大小不一致: {unique_sizes.tolist()}，当前计量型控制图要求等样本量子组。")
        subgroup_size = int(unique_sizes[0])
        if subgroup_size == 1:
            detected_type = "i_mr"
        elif subgroup_size <= 9:
            detected_type = "xbar_r"
        else:
            detected_type = "xbar_s"

    chosen_type = detected_type if chart_type == "auto" else chart_type.lower()

    # 构建主图与辅图数据序列
    if chosen_type == "i_mr":
        primary_vals = work[val_col].astype(float).values
        labels = work[subgroup_col].tolist() if (subgroup_col and subgroup_col in work.columns) else list(range(1, len(primary_vals) + 1))
        secondary_vals = np.abs(np.diff(primary_vals))  # 长度 N-1
        n_points = len(primary_vals)
        p1_cnt = phase1_end if (phase1_end is not None and 2 <= phase1_end <= n_points) else n_points

        p1_primary = primary_vals[:p1_cnt]
        p1_secondary = np.abs(np.diff(p1_primary))

        cl_p = float(np.mean(p1_primary))
        cl_s = float(np.mean(p1_secondary))
        ucl_p = cl_p + constants.IMR_E2 * cl_s
        lcl_p = cl_p - constants.IMR_E2 * cl_s
        ucl_s = constants.IMR_D4 * cl_s
        lcl_s = constants.IMR_D3 * cl_s
        sigma_within = cl_s / constants.IMR_D2
        p1_raw_vals = p1_primary
        primary_name, secondary_name = "I (单值)", "MR (移动极差)"

    elif chosen_type in ("xbar_r", "xbar_s"):
        if subgroup_col is None or subgroup_col not in work.columns:
            raise ValueError(f"{chosen_type} 需要提供有效的子组列 subgroup_col。")
        grouped = work.groupby(subgroup_col, sort=False)[val_col]
        labels = list(grouped.groups.keys())
        primary_vals = grouped.mean().values.astype(float)
        if chosen_type == "xbar_r":
            secondary_vals = (grouped.max() - grouped.min()).values.astype(float)
            c = constants.get_xbar_r_constants(subgroup_size)
            n_points = len(primary_vals)
            p1_cnt = phase1_end if (phase1_end is not None and 2 <= phase1_end <= n_points) else n_points
            cl_p = float(np.mean(primary_vals[:p1_cnt]))
            cl_s = float(np.mean(secondary_vals[:p1_cnt]))
            ucl_p = cl_p + c["A2"] * cl_s
            lcl_p = cl_p - c["A2"] * cl_s
            ucl_s = c["D4"] * cl_s
            lcl_s = c["D3"] * cl_s
            sigma_within = cl_s / c["d2"]
            primary_name, secondary_name = "Xbar (子组均值)", "R (子组极差)"
        else:
            secondary_vals = grouped.std(ddof=1).values.astype(float)
            c = constants.get_xbar_s_constants(subgroup_size)
            n_points = len(primary_vals)
            p1_cnt = phase1_end if (phase1_end is not None and 2 <= phase1_end <= n_points) else n_points
            cl_p = float(np.mean(primary_vals[:p1_cnt]))
            cl_s = float(np.mean(secondary_vals[:p1_cnt]))
            ucl_p = cl_p + c["A3"] * cl_s
            lcl_p = cl_p - c["A3"] * cl_s
            ucl_s = c["B4"] * cl_s
            lcl_s = c["B3"] * cl_s
            sigma_within = cl_s / c["c4"]
            primary_name, secondary_name = "Xbar (子组均值)", "S (子组标准差)"

        p1_labels = set(labels[:p1_cnt])
        p1_raw_vals = work[work[subgroup_col].isin(p1_labels)][val_col].astype(float).values
    else:
        raise ValueError(f"不支持的控制图类型: {chart_type}")

    # 主图 8 条 Nelson 判异检测（区分 Phase I 基准受控性 vs Phase II 实时监控）
    sigma_line = (ucl_p - cl_p) / 3.0
    all_alerts = detect_nelson_rules(primary_vals, cl_p, sigma_line, labels=labels, enabled_rules=enabled_rules)
    p1_alerts = [a for a in all_alerts if a["index"] < p1_cnt]
    p2_alerts = [a for a in all_alerts if a["index"] >= p1_cnt]

    # 辅图（R / S / MR）出界检查
    sec_ooc_indices = [
        int(i) for i, v in enumerate(secondary_vals)
        if v > ucl_s or v < lcl_s
    ]
    p1_sec_ooc = [i for i in sec_ooc_indices if (i < p1_cnt - 1 if chosen_type == "i_mr" else i < p1_cnt)]

    phase1_in_control = (len(p1_alerts) == 0) and (len(p1_sec_ooc) == 0)
    overall_in_control = (len(all_alerts) == 0) and (len(sec_ooc_indices) == 0)

    # 分别计算 Phase I 基准能力 & 全周期能力（当提供规格限时）
    cap_phase1 = None
    cap_overall = None
    if usl is not None or lsl is not None:
        cap_phase1 = calc_capability(p1_raw_vals, sigma_within, usl=usl, lsl=lsl, is_in_control=phase1_in_control)
        cap_overall = calc_capability(
            work[val_col].astype(float).values, sigma_within, usl=usl, lsl=lsl, is_in_control=overall_in_control
        )

    return {
        "chart_type": chosen_type,
        "subgroup_size": subgroup_size,
        "n_points": n_points,
        "phase1_count": p1_cnt,
        "phase1_in_control": phase1_in_control,
        "overall_in_control": overall_in_control,
        "primary_chart": {
            "name": primary_name,
            "labels": labels,
            "values": [round(float(v), 5) for v in primary_vals],
            "CL": round(cl_p, 5),
            "UCL": round(ucl_p, 5),
            "LCL": round(lcl_p, 5),
            "sigma_line": round(sigma_line, 6),
        },
        "secondary_chart": {
            "name": secondary_name,
            "values": [round(float(v), 5) for v in secondary_vals],
            "CL": round(cl_s, 5),
            "UCL": round(ucl_s, 5),
            "LCL": round(lcl_s, 5),
            "ooc_indices": sec_ooc_indices,
        },
        "phase1_alerts": p1_alerts,
        "phase2_alerts": p2_alerts,
        "all_alerts": all_alerts,
        "capability_phase1": cap_phase1,
        "capability_overall": cap_overall,
    }
