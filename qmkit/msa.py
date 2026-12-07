"""
qmkit/msa.py
Gate 1 · MSA 测量系统分析双引擎（AIAG MSA 第 4 版 + Minitab 对标）：

1. msa_average_range(): 计量型均值-极差法（Average & Range Method）
2. msa_anova():         计量型双因素随机效应方差分析法（Two-Way ANOVA，对标 Minitab 默认算法）
                        - 精确计算 Part / Operator / Operator×Part / Repeatability 方差分量
                        - 自动检验交互作用 p 值（默认 alpha_to_remove=0.25，不显著时自动合并进残差池 Reduced Model）
                        - 同步输出 %Contribution、%StudyVar (占 TV)、%Tolerance (占公差带) 与 ndc
3. msa_attribute_kappa(): 计数型属性一致性分析（通止规 / 外观目检）
                        - 检验员内部一致性（Within）、员间一致性（Between）与 Fleiss' Kappa
                        - 对标标准答案（vs Standard）一致率、Cohen's Kappa、漏判率（Miss Rate）与误判率（False Alarm）
4. run_msa_gate():      双引擎综合运行 + Gate 1 流程放行/拦截决策（MSA 红灯时阻止下游 SPC 放行）
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import math
import numpy as np
import pandas as pd
from scipy import stats

from . import constants


@dataclass
class VariableMSAResult:
    method: str                    # "Average & Range" 或 "ANOVA (Reduced)" / "ANOVA (Full)"
    n_operators: int
    n_parts: int
    n_trials: int
    ev: float                      # 重复性标准差 (Repeatability)
    av: float                      # 再现性标准差 (Reproducibility = sqrt(op^2 + inter^2))
    op_sd: float                   # 纯评价人标准差 (Operator)
    inter_sd: float                # 评价人×零件交互作用标准差 (Operator×Part)
    grr: float                     # 合并 GR&R 标准差
    pv: float                      # 零件变差标准差 (Part-to-Part)
    tv: float                      # 总变差标准差 (Total Variation)
    pct_contrib_grr: float         # 方差贡献率 %Contribution (GRR^2 / TV^2)
    pct_study_var_ev: float        # %StudyVar (EV / TV)
    pct_study_var_av: float        # %StudyVar (AV / TV)
    pct_study_var_grr: float       # %StudyVar (GRR / TV) —— 过程控制/SPC 判定基准
    pct_tolerance_grr: Optional[float]  # %Tolerance (6*GRR / Tol) —— 产品放行判定基准
    ndc: int                       # 可区分的类别数 (>=5 合格)
    verdict: str                   # 合格（绿灯）/ 有条件接受（黄灯）/ 不合格（红灯）
    gate_passed: bool              # True=可进入下游 SPC；False=红灯拦截
    dominant_source: str           # EV / AV / Interaction 主因诊断
    operator_means: Dict[str, float] = field(default_factory=dict)
    anova_table: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "design": f"{self.n_operators}×{self.n_parts}×{self.n_trials}",
            "EV": round(self.ev, 5),
            "AV": round(self.av, 5),
            "Op_SD": round(self.op_sd, 5),
            "Interaction_SD": round(self.inter_sd, 5),
            "GRR": round(self.grr, 5),
            "PV": round(self.pv, 5),
            "TV": round(self.tv, 5),
            "pct_contrib_GRR": round(self.pct_contrib_grr, 2),
            "pct_study_var_EV": round(self.pct_study_var_ev, 2),
            "pct_study_var_AV": round(self.pct_study_var_av, 2),
            "pct_study_var_GRR": round(self.pct_study_var_grr, 2),
            "pct_tolerance_GRR": round(self.pct_tolerance_grr, 2) if self.pct_tolerance_grr is not None else None,
            "ndc": self.ndc,
            "verdict": self.verdict,
            "gate_passed": self.gate_passed,
            "dominant_source": self.dominant_source,
            "operator_means": self.operator_means,
            "anova_table": self.anova_table,
        }


def _validate_balanced_msa(df: pd.DataFrame, op_col: str, part_col: str, val_col: str):
    for col in (op_col, part_col, val_col):
        if col not in df.columns:
            raise KeyError(f"MSA 数据缺少必要列: '{col}'")
    counts = df.groupby([op_col, part_col])[val_col].count()
    n_ops = df[op_col].nunique()
    n_parts = df[part_col].nunique()
    if len(counts) != n_ops * n_parts:
        raise ValueError("MSA 数据非完整交叉设计：存在部分评价人-零件组合缺失测量记录。")
    unique_trials = counts.unique()
    if len(unique_trials) != 1 or int(unique_trials[0]) < 2:
        raise ValueError(f"MSA 要求均衡重复测量且每组至少 2 次，当前每组重复次数分布为: {unique_trials.tolist()}")
    return n_ops, n_parts, int(unique_trials[0])


def _judge_variable_msa(pct_grr_tv: float, ndc: int, ev: float, op_sd: float, inter_sd: float):
    if pct_grr_tv < constants.MSA_PASS_THRESHOLD and ndc >= constants.MSA_MIN_NDC:
        verdict = "合格（绿灯）"
        gate_passed = True
    elif pct_grr_tv <= constants.MSA_MARGINAL_THRESHOLD:
        verdict = "有条件接受（黄灯·CTQ建议改善）"
        gate_passed = True
    else:
        verdict = "不合格（红灯·严禁用于SPC）"
        gate_passed = False

    av = math.sqrt(op_sd ** 2 + inter_sd ** 2)
    if inter_sd > op_sd and inter_sd > ev:
        dominant = "评价人×零件交互作用（不同零件上各检验员手法不一致）"
    elif av > ev:
        dominant = "再现性 AV（评价人测量手法/施力差异为主）"
    else:
        dominant = "重复性 EV（量具本身精度不足或夹持不稳为主）"
    return verdict, gate_passed, dominant


def msa_average_range(
    df: pd.DataFrame,
    op_col: str = "Operator",
    part_col: str = "Part",
    val_col: str = "Measurement",
    tolerance: Optional[float] = None,
    study_var_mult: float = 6.0,
) -> VariableMSAResult:
    """AIAG MSA 第 4 版计量型均值-极差法（Average & Range Method）。"""
    n_ops, n_parts, n_trials = _validate_balanced_msa(df, op_col, part_col, val_col)

    if n_trials not in constants.MSA_K1:
        raise ValueError(f"均值-极差法 K1 支持 2 或 3 次重复，当前 r={n_trials}（其他设计请使用 msa_anova）")
    if n_ops not in constants.MSA_K2:
        raise ValueError(f"均值-极差法 K2 支持 2 或 3 位评价人，当前 k={n_ops}（其他设计请使用 msa_anova）")
    if n_parts not in constants.MSA_K3:
        raise ValueError(f"均值-极差法 K3 支持 2~10 个零件，当前 n={n_parts}（其他设计请使用 msa_anova）")

    grp = df.groupby([op_col, part_col])[val_col]
    r_bar_bar = float((grp.max() - grp.min()).mean())

    op_means = df.groupby(op_col)[val_col].mean()
    x_diff = float(op_means.max() - op_means.min())

    part_means = df.groupby(part_col)[val_col].mean()
    r_p = float(part_means.max() - part_means.min())

    ev = r_bar_bar * constants.MSA_K1[n_trials]
    av_sq = (x_diff * constants.MSA_K2[n_ops]) ** 2 - (ev ** 2) / (n_parts * n_trials)
    av = math.sqrt(max(0.0, av_sq))
    grr = math.sqrt(ev ** 2 + av ** 2)
    pv = r_p * constants.MSA_K3[n_parts]
    tv = math.sqrt(grr ** 2 + pv ** 2)

    pct_contrib_grr = (grr ** 2 / tv ** 2 * 100.0) if tv > 0 else 0.0
    pct_sv_ev = (ev / tv * 100.0) if tv > 0 else 0.0
    pct_sv_av = (av / tv * 100.0) if tv > 0 else 0.0
    pct_sv_grr = (grr / tv * 100.0) if tv > 0 else 0.0
    pct_tol_grr = (study_var_mult * grr / tolerance * 100.0) if (tolerance and tolerance > 0) else None
    ndc = max(1, int(math.floor(1.41 * pv / grr))) if grr > 0 else 99

    verdict, gate_passed, dominant = _judge_variable_msa(pct_sv_grr, ndc, ev, av, 0.0)

    return VariableMSAResult(
        method="Average & Range (AIAG 4th)",
        n_operators=n_ops,
        n_parts=n_parts,
        n_trials=n_trials,
        ev=ev,
        av=av,
        op_sd=av,
        inter_sd=0.0,
        grr=grr,
        pv=pv,
        tv=tv,
        pct_contrib_grr=pct_contrib_grr,
        pct_study_var_ev=pct_sv_ev,
        pct_study_var_av=pct_sv_av,
        pct_study_var_grr=pct_sv_grr,
        pct_tolerance_grr=pct_tol_grr,
        ndc=ndc,
        verdict=verdict,
        gate_passed=gate_passed,
        dominant_source=dominant,
        operator_means={str(k): round(float(v), 5) for k, v in op_means.items()},
        anova_table=None,
    )


def msa_anova(
    df: pd.DataFrame,
    op_col: str = "Operator",
    part_col: str = "Part",
    val_col: str = "Measurement",
    tolerance: Optional[float] = None,
    alpha_to_remove: float = 0.25,
    study_var_mult: float = 6.0,
) -> VariableMSAResult:
    """
    双因素随机效应方差分析法（Two-Way ANOVA Gage R&R），严格对标 Minitab 默认算法：
    - 当交互作用 Operator×Part 的 p >= alpha_to_remove（默认 0.25）时，自动合并进残差池（Reduced Model）
    - 当交互作用显著（p < alpha_to_remove）时，保留完整模型（Full Model）并单独量化交互变差
    """
    k, n, r = _validate_balanced_msa(df, op_col, part_col, val_col)

    y = df[val_col].astype(float)
    grand_mean = float(y.mean())

    part_means = df.groupby(part_col)[val_col].mean()
    op_means = df.groupby(op_col)[val_col].mean()
    cell_means = df.groupby([op_col, part_col])[val_col].mean()

    ss_part = float(k * r * ((part_means - grand_mean) ** 2).sum())
    ss_op = float(n * r * ((op_means - grand_mean) ** 2).sum())

    # 交互项平方和 SS_OP
    ss_inter = 0.0
    for (op, part), c_mean in cell_means.items():
        ss_inter += r * (float(c_mean) - float(op_means[op]) - float(part_means[part]) + grand_mean) ** 2

    # 纯重复性误差平方和 SS_Equip
    cell_map = df.set_index([op_col, part_col]).index.map(cell_means)
    ss_equip = float(((y.values - cell_map.values) ** 2).sum())
    ss_total = float(((y.values - grand_mean) ** 2).sum())

    df_part = n - 1
    df_op = k - 1
    df_inter = (k - 1) * (n - 1)
    df_equip = k * n * (r - 1)
    df_total = k * n * r - 1

    ms_part = ss_part / df_part
    ms_op = ss_op / df_op
    ms_inter = ss_inter / df_inter
    ms_equip = ss_equip / df_equip

    # 完整模型检验交互作用显著性
    f_inter = (ms_inter / ms_equip) if ms_equip > 0 else float("inf")
    p_inter = float(1.0 - stats.f.cdf(f_inter, df_inter, df_equip)) if np.isfinite(f_inter) else 0.0

    # Minitab 自动合并准则
    pooled = p_inter >= alpha_to_remove
    if pooled:
        model_label = "ANOVA (Reduced · 交互项已合并)"
        ss_pool = ss_inter + ss_equip
        df_pool = df_inter + df_equip
        ms_pool = ss_pool / df_pool

        f_part = (ms_part / ms_pool) if ms_pool > 0 else float("inf")
        p_part = float(1.0 - stats.f.cdf(f_part, df_part, df_pool)) if np.isfinite(f_part) else 0.0
        f_op = (ms_op / ms_pool) if ms_pool > 0 else float("inf")
        p_op = float(1.0 - stats.f.cdf(f_op, df_op, df_pool)) if np.isfinite(f_op) else 0.0

        var_repeat = ms_pool
        var_inter = 0.0
        var_op = max(0.0, (ms_op - ms_pool) / (n * r))
        var_part = max(0.0, (ms_part - ms_pool) / (k * r))
    else:
        model_label = "ANOVA (Full · 含显著交互作用)"
        f_part = (ms_part / ms_inter) if ms_inter > 0 else float("inf")
        p_part = float(1.0 - stats.f.cdf(f_part, df_part, df_inter)) if np.isfinite(f_part) else 0.0
        f_op = (ms_op / ms_inter) if ms_inter > 0 else float("inf")
        p_op = float(1.0 - stats.f.cdf(f_op, df_op, df_inter)) if np.isfinite(f_op) else 0.0

        var_repeat = ms_equip
        var_inter = max(0.0, (ms_inter - ms_equip) / r)
        var_op = max(0.0, (ms_op - ms_inter) / (n * r))
        var_part = max(0.0, (ms_part - ms_inter) / (k * r))

    var_reprod = var_op + var_inter
    var_grr = var_repeat + var_reprod
    var_tv = var_grr + var_part

    ev = math.sqrt(var_repeat)
    op_sd = math.sqrt(var_op)
    inter_sd = math.sqrt(var_inter)
    av = math.sqrt(var_reprod)
    grr = math.sqrt(var_grr)
    pv = math.sqrt(var_part)
    tv = math.sqrt(var_tv)

    pct_contrib_grr = (var_grr / var_tv * 100.0) if var_tv > 0 else 0.0
    pct_sv_ev = (ev / tv * 100.0) if tv > 0 else 0.0
    pct_sv_av = (av / tv * 100.0) if tv > 0 else 0.0
    pct_sv_grr = (grr / tv * 100.0) if tv > 0 else 0.0
    pct_tol_grr = (study_var_mult * grr / tolerance * 100.0) if (tolerance and tolerance > 0) else None
    ndc = max(1, int(math.floor(1.41 * pv / grr))) if grr > 0 else 99

    verdict, gate_passed, dominant = _judge_variable_msa(pct_sv_grr, ndc, ev, op_sd, inter_sd)

    anova_table = {
        "interaction_pooled": pooled,
        "alpha_to_remove": alpha_to_remove,
        "Part": {"df": df_part, "SS": round(ss_part, 6), "MS": round(ms_part, 6), "F": round(f_part, 4), "p": round(p_part, 5)},
        "Operator": {"df": df_op, "SS": round(ss_op, 6), "MS": round(ms_op, 6), "F": round(f_op, 4), "p": round(p_op, 5)},
        "Operator_x_Part": {"df": df_inter, "SS": round(ss_inter, 6), "MS": round(ms_inter, 6), "F": round(f_inter, 4), "p": round(p_inter, 5)},
        "Repeatability": {"df": df_equip, "SS": round(ss_equip, 6), "MS": round(ms_equip, 6)},
        "Total": {"df": df_total, "SS": round(ss_total, 6)},
    }

    return VariableMSAResult(
        method=model_label,
        n_operators=k,
        n_parts=n,
        n_trials=r,
        ev=ev,
        av=av,
        op_sd=op_sd,
        inter_sd=inter_sd,
        grr=grr,
        pv=pv,
        tv=tv,
        pct_contrib_grr=pct_contrib_grr,
        pct_study_var_ev=pct_sv_ev,
        pct_study_var_av=pct_sv_av,
        pct_study_var_grr=pct_sv_grr,
        pct_tolerance_grr=pct_tol_grr,
        ndc=ndc,
        verdict=verdict,
        gate_passed=gate_passed,
        dominant_source=dominant,
        operator_means={str(o): round(float(v), 5) for o, v in op_means.items()},
        anova_table=anova_table,
    )


def _cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算二分类/多分类 Cohen's Kappa 系数。"""
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = float(np.mean(y_true == y_pred))
    p_e = sum(float(np.mean(y_true == lbl)) * float(np.mean(y_pred == lbl)) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """
    计算 Fleiss' Kappa（多评委/多轮次综合一致性）。
    ratings_matrix: shape (n_parts, n_categories)，每行之和为总评价次数 M。
    """
    n_parts, n_cat = ratings_matrix.shape
    m = ratings_matrix.sum(axis=1)
    if len(set(m.tolist())) != 1 or int(m[0]) < 2:
        raise ValueError("Fleiss' Kappa 要求每个零件的总评价次数相等且 >= 2。")
    M = int(m[0])
    p_j = ratings_matrix.sum(axis=0) / (n_parts * M)
    p_i = (np.sum(ratings_matrix ** 2, axis=1) - M) / (M * (M - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def msa_attribute_kappa(
    df: pd.DataFrame,
    op_col: str = "Operator",
    part_col: str = "Part",
    decision_col: str = "Decision",
    ref_col: Optional[str] = "Reference",
    ok_label: str = "OK",
    ng_label: str = "NG",
) -> dict:
    """
    计数型 MSA 属性一致性分析（适用于通止规、外观目检等 OK/NG 判定场景）：
    - Within-Appraiser：每位检验员自身重复判定一致率
    - Between-Appraiser：所有检验员完全一致率 + Fleiss' Kappa
    - vs Standard（当提供 Reference 标准答案时）：
        * 每位检验员对标标准一致率 & Cohen's Kappa
        * 漏判率（Miss Rate = 真实 NG 被误放为 OK，最致命的流出风险！）
        * 误判率（False Alarm = 真实 OK 被误判为 NG，造成内部误报废）
        * 综合有效性（All Appraisers vs Standard）
    """
    for c in (op_col, part_col, decision_col):
        if c not in df.columns:
            raise KeyError(f"计数型 MSA 缺少必要列: '{c}'")

    work = df.copy()
    work[decision_col] = work[decision_col].astype(str).str.strip()
    operators = sorted(work[op_col].unique())
    parts = sorted(work[part_col].unique())
    n_parts = len(parts)

    # 1. Within-Appraiser（内部一致性）
    within_stats = {}
    for op in operators:
        sub = work[work[op_col] == op]
        consistent_parts = sum(1 for _, g in sub.groupby(part_col) if g[decision_col].nunique() == 1)
        within_stats[str(op)] = round(consistent_parts / n_parts * 100.0, 2)

    # 2. Between-Appraiser（员间完全一致率 + Fleiss' Kappa）
    between_consistent = sum(1 for _, g in work.groupby(part_col) if g[decision_col].nunique() == 1)
    between_pct = round(between_consistent / n_parts * 100.0, 2)

    categories = sorted(work[decision_col].unique())
    mat = np.zeros((n_parts, len(categories)), dtype=float)
    for idx, p in enumerate(parts):
        vc = work[work[part_col] == p][decision_col].value_counts()
        for c_idx, cat in enumerate(categories):
            mat[idx, c_idx] = vc.get(cat, 0)
    fleiss_k = round(_fleiss_kappa(mat), 4)

    result = {
        "n_operators": len(operators),
        "n_parts": n_parts,
        "within_appraiser_pct": within_stats,
        "between_appraiser_pct": between_pct,
        "fleiss_kappa": fleiss_k,
    }

    # 3. vs Standard（标准答案对标 + 漏判率 / 误判率）
    if ref_col and ref_col in work.columns:
        work[ref_col] = work[ref_col].astype(str).str.strip()
        vs_std_op = {}
        for op in operators:
            sub = work[work[op_col] == op]
            y_true = sub[ref_col].values
            y_pred = sub[decision_col].values
            k_val = _cohens_kappa(y_true, y_pred)

            # 按零件：该检验员每次重复都与标准一致
            exact_parts = sum(
                1 for _, g in sub.groupby(part_col)
                if (g[decision_col] == g[ref_col]).all()
            )
            ng_mask = (y_true == ng_label)
            ok_mask = (y_true == ok_label)
            miss_rate = float(np.mean(y_pred[ng_mask] == ok_label) * 100.0) if ng_mask.any() else 0.0
            false_alarm = float(np.mean(y_pred[ok_mask] == ng_label) * 100.0) if ok_mask.any() else 0.0

            vs_std_op[str(op)] = {
                "exact_part_match_pct": round(exact_parts / n_parts * 100.0, 2),
                "cohens_kappa": round(k_val, 4),
                "miss_rate_pct": round(miss_rate, 2),
                "false_alarm_pct": round(false_alarm, 2),
            }

        # 全部检验员全部轮次同时命中标准答案的零件占比
        all_vs_std_parts = sum(
            1 for _, g in work.groupby(part_col)
            if (g[decision_col] == g[ref_col]).all()
        )
        all_y_true = work[ref_col].values
        all_y_pred = work[decision_col].values
        overall_kappa = round(_cohens_kappa(all_y_true, all_y_pred), 4)
        ng_all = (all_y_true == ng_label)
        ok_all = (all_y_true == ok_label)
        overall_miss = round(float(np.mean(all_y_pred[ng_all] == ok_label) * 100.0), 2) if ng_all.any() else 0.0
        overall_fa = round(float(np.mean(all_y_pred[ok_all] == ng_label) * 100.0), 2) if ok_all.any() else 0.0

        result["vs_standard_by_operator"] = vs_std_op
        result["all_vs_standard_pct"] = round(all_vs_std_parts / n_parts * 100.0, 2)
        result["overall_kappa_vs_standard"] = overall_kappa
        result["overall_miss_rate_pct"] = overall_miss
        result["overall_false_alarm_pct"] = overall_fa
        governing_kappa = overall_kappa
    else:
        governing_kappa = fleiss_k

    # AIAG Kappa 判定红线
    if governing_kappa >= 0.75:
        verdict = "合格（绿灯·一致性良好）"
        gate_passed = True
    elif governing_kappa >= 0.40:
        verdict = "有条件接受（黄灯·建议优化限度样件与培训）"
        gate_passed = False
    else:
        verdict = "不合格（红灯·判定一致性差，接近随机猜测）"
        gate_passed = False

    result["verdict"] = verdict
    result["gate_passed"] = gate_passed
    return result


def run_msa_gate(
    df: pd.DataFrame,
    op_col: str = "Operator",
    part_col: str = "Part",
    val_col: str = "Measurement",
    tolerance: Optional[float] = None,
) -> dict:
    """
    Gate 1 计量型 MSA 双引擎联合门控：
    - 主引擎采用 Minitab 对标的 ANOVA 方差分析法（识别人×零件交互作用）
    - 同步运行 AIAG 均值-极差法做交叉验证（若设计符合 2/3 评价人 × 2~10 零件 × 2/3 次）
    - 输出下游 SPC 放行/拦截门控信号 gate_passed
    """
    anova_res = msa_anova(df, op_col=op_col, part_col=part_col, val_col=val_col, tolerance=tolerance)
    ar_res = None
    try:
        ar_res = msa_average_range(df, op_col=op_col, part_col=part_col, val_col=val_col, tolerance=tolerance)
    except ValueError:
        ar_res = None

    # 解释 %StudyVar vs %Tolerance 工程用途
    guidance = (
        f"ANOVA 主引擎 %StudyVar(GR&R) = {anova_res.pct_study_var_grr:.2f}%（用于评估过程控制/SPC 可信度），"
        f"ndc = {anova_res.ndc}。"
    )
    if anova_res.pct_tolerance_grr is not None:
        guidance += f" %Tolerance(GR&R) = {anova_res.pct_tolerance_grr:.2f}%（用于评估产品合格放行检验可靠性）。"
    if not anova_res.gate_passed:
        guidance += f" 【Gate 1 拦截】测量系统不合格，主导原因：{anova_res.dominant_source}，严禁将当前数据直接用于下游 Cpk/PPAP 批准！"

    return {
        "gate_passed": anova_res.gate_passed,
        "verdict": anova_res.verdict,
        "primary_anova": anova_res.to_dict(),
        "cross_check_ar": ar_res.to_dict() if ar_res else None,
        "engineering_guidance": guidance,
    }
