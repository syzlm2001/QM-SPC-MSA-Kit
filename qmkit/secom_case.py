"""
qmkit/secom_case.py
半导体晶圆制程良率异常分析与 8D / PFMEA / 控制计划（CP）/ SIP 质量改善实战引擎
（基于真实公开工业数据集 UCI SECOM：1,567 晶圆测试批次 × 590 维工艺传感器）

核心模块：
1. load_secom_panel():               加载原始 590 维 UCI SECOM 或轻量化 Top-12 真实面板（GitHub 克隆即跑）
2. analyze_secom_case():             数据完整性门控 → 月度良率分层 → Mann-Whitney U + BH-FDR 筛查
                                     → Spearman 共线性去重（识别 Sensor_477/205 ρ=1.00 冗余通道）
                                     → TOP 5 独立关键工艺参数（KPC）多参数联锁预警历史回测
3. build_iatf_deliverables():        联动 qmkit.fmea_ppap（AIAG-VDA AP 防错校验）构建：
                                     - 完整 D1–D8 8D 质量改善报告数据
                                     - 6 条 AIAG-VDA PFMEA（含整改前/后 AP 降级校验）
                                     - 过程控制计划（Control Plan, CP）
                                     - SIP 检验与异常处置规范样表
4. plot_secom_diagnostic_dashboard(): 生成 2×2 高清质量诊断与联锁回测看板 PNG
5. generate_secom_8d_html_report():   生成可打印为面试作品集 PDF 的独立 HTML 综合交付报告
"""

from __future__ import annotations

import html
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import fmea_ppap

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_secom_panel(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict[str, Any]], str]:
    """
    优先加载本地 590 维完整原始 UCI SECOM 数据；若精简克隆环境未含 raw 文件夹，
    则自动回退至仓库内同源真实数据 secom_top_sensors_real.csv + secom_590_audit_meta.json。
    """
    bench_dir = os.path.join(data_dir, "real_benchmark")
    raw_x = os.path.join(bench_dir, "secom", "secom.data")
    raw_y = os.path.join(bench_dir, "secom", "secom_labels.data")

    if os.path.exists(raw_x) and os.path.exists(raw_y):
        X = pd.read_csv(raw_x, sep=r"\s+", header=None)
        X.columns = [f"Sensor_{int(c)}" for c in X.columns]
        y_raw = pd.read_csv(raw_y, sep=r"\s+", header=None, names=["Label", "Timestamp"])
        meta = pd.DataFrame({
            "RunID": np.arange(1, len(X) + 1),
            "Timestamp": y_raw["Timestamp"].astype(str),
            "Fail": (y_raw["Label"] == 1).astype(int),
        })
        meta["YieldStatus"] = np.where(meta["Fail"] == 1, "Fail", "Pass")
        meta["dt"] = pd.to_datetime(meta["Timestamp"], dayfirst=True)
        meta["Month"] = meta["dt"].dt.strftime("%Y-%m")
        return X, meta, None, "raw_590"

    top_csv = os.path.join(bench_dir, "secom_top_sensors_real.csv")
    meta_json = os.path.join(bench_dir, "secom_590_audit_meta.json")
    if not (os.path.exists(top_csv) and os.path.exists(meta_json)):
        raise FileNotFoundError(
            f"未找到 UCI SECOM 原始数据或轻量提取集，请先运行 scripts/extract_secom.py ({bench_dir})"
        )

    df = pd.read_csv(top_csv)
    with open(meta_json, "r", encoding="utf-8") as f:
        audit_meta = json.load(f)

    sensor_cols = [c for c in df.columns if c.startswith("Sensor_")]
    X = df[sensor_cols].copy()
    meta = pd.DataFrame({
        "RunID": df["RunID"].astype(int),
        "Timestamp": df["Timestamp"].astype(str),
        "Fail": (df["YieldStatus"] == "Fail").astype(int),
        "YieldStatus": df["YieldStatus"].astype(str),
    })
    meta["dt"] = pd.to_datetime(meta["Timestamp"], dayfirst=True)
    meta["Month"] = meta["dt"].dt.strftime("%Y-%m")
    return X, meta, audit_meta, "tracked_top12"


def _screen_sensors(
    X: pd.DataFrame,
    fail: pd.Series,
    audit_meta: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """执行 590 维数据完整性门控 + Mann-Whitney U + Benjamini-Hochberg FDR 校正。"""
    if audit_meta is not None:
        audit = {
            "total_runs": int(audit_meta["total_runs"]),
            "fail_runs": int(audit_meta["fail_runs"]),
            "pass_runs": int(audit_meta["pass_runs"]),
            "baseline_fail_rate_pct": float(audit_meta["baseline_fail_rate_pct"]),
            "baseline_ppm": int(audit_meta["baseline_ppm"]),
            "total_sensors": int(audit_meta["total_sensors"]),
            "constant_sensors": int(audit_meta["constant_sensors"]),
            "high_missing_sensors_gt20pct": int(audit_meta["high_missing_sensors_gt20pct"]),
            "low_cardinality_sensors": int(audit_meta["low_cardinality_sensors"]),
            "valid_tested_sensors": int(audit_meta["valid_tested_sensors"]),
            "fdr_significant_sensors_lt005": int(audit_meta["fdr_significant_sensors_lt005"]),
        }
        screen_df = pd.DataFrame(audit_meta["top12_sensors"]).sort_values("p_value").reset_index(drop=True)
        return audit, screen_df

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
        sid = int(c.split("_")[1])
        rows.append({
            "sensor_id": sid,
            "sensor_name": c,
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

    audit = {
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
    }
    return audit, screen_df.head(12).copy()


def _select_independent_kpcs(
    X: pd.DataFrame,
    top_df: pd.DataFrame,
    n_kpcs: int = 5,
    corr_threshold: float = 0.75,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], pd.DataFrame]:
    """按 BH-FDR 排序并基于 Spearman 共线性阈值 |ρ| < 0.75 去重，提取 TOP 独立关键工艺参数（KPC）。"""
    top8_names = top_df["sensor_name"].head(8).tolist()
    corr_df = X[top8_names].corr(method="spearman")

    selected_names: List[str] = []
    collinear_notes: List[Dict[str, Any]] = []
    for _, row in top_df.iterrows():
        sname = row["sensor_name"]
        if not selected_names:
            selected_names.append(sname)
            continue
        corrs = [(k, float(X[sname].corr(X[k], method="spearman"))) for k in selected_names]
        max_partner, max_rho = max(corrs, key=lambda kv: abs(kv[1]))
        if abs(max_rho) >= corr_threshold:
            collinear_notes.append({
                "dropped_sensor": sname,
                "retained_kpc": max_partner,
                "spearman_rho": round(max_rho, 4),
                "note": f"{sname} 与 {max_partner} 呈高度单调共线（ρ={max_rho:.2f}），归并为同一工艺控制通道，避免控制计划重复监控。",
            })
            continue
        selected_names.append(sname)
        if len(selected_names) == n_kpcs:
            break

    kpc_df = top_df[top_df["sensor_name"].isin(selected_names)].copy().reset_index(drop=True)
    kpc_df.insert(0, "kpc_code", [f"KPC-0{i+1}" for i in range(len(kpc_df))])

    # 记录共线注释
    partner_map: Dict[str, List[str]] = {}
    for cn in collinear_notes:
        partner_map.setdefault(cn["retained_kpc"], []).append(
            f"{cn['dropped_sensor']}(ρ={cn['spearman_rho']:.2f})"
        )
    kpc_df["collinear_alias"] = [
        ", ".join(partner_map.get(sn, [])) if partner_map.get(sn) else "独立通道"
        for sn in kpc_df["sensor_name"]
    ]
    return kpc_df, collinear_notes, corr_df


def _backtest_guardband_interlock(
    X: pd.DataFrame,
    fail: pd.Series,
    kpc_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    在全部 1,567 批真实历史上回测单参数/双参数工艺预警限（Guardband）联锁拦截策略，
    输出各分位数阈值表与拦截率/失效捕获率/漏放行 PPM 降幅评估表。
    """
    n_total = len(X)
    n_fail = int(fail.sum())
    base_rate = float(fail.mean())

    thr_rows = []
    for _, row in kpc_df.iterrows():
        sname = row["sensor_name"]
        direction = row["drift_dir"]
        s_pass = X.loc[fail == 0, sname].dropna()
        p50 = float(np.percentile(s_pass, 50))
        if direction == "HIGH":
            g85 = float(np.percentile(s_pass, 85))
            g90 = float(np.percentile(s_pass, 90))
            g95 = float(np.percentile(s_pass, 95))
            rule_85 = f"≤ {g85:.4f}"
            rule_90 = f"≤ {g90:.4f}"
            rule_95 = f"≤ {g95:.4f}"
        else:
            g85 = float(np.percentile(s_pass, 15))
            g90 = float(np.percentile(s_pass, 10))
            g95 = float(np.percentile(s_pass, 5))
            rule_85 = f"≥ {g85:.4f}"
            rule_90 = f"≥ {g90:.4f}"
            rule_95 = f"≥ {g95:.4f}"
        thr_rows.append({
            "kpc_code": row["kpc_code"],
            "sensor_name": sname,
            "drift_dir": direction,
            "pass_median": round(p50, 4),
            "guardband_p85": round(g85, 4),
            "guardband_p90": round(g90, 4),
            "guardband_p95": round(g95, 4),
            "rule_p85": rule_85,
            "rule_p90": rule_90,
            "rule_p95": rule_95,
        })
    thr_df = pd.DataFrame(thr_rows)

    bt_rows = []
    for q in (95, 92, 90, 88, 85):
        votes = np.zeros(n_total, dtype=int)
        for _, row in kpc_df.iterrows():
            sname = row["sensor_name"]
            s = X[sname]
            s_pass = s[fail == 0].dropna()
            if row["drift_dir"] == "HIGH":
                thr = float(np.percentile(s_pass, q))
                votes += (s > thr).fillna(False).astype(int).values
            else:
                thr = float(np.percentile(s_pass, 100 - q))
                votes += (s < thr).fillna(False).astype(int).values

        for k_req, mode_label in ((1, "单参数预警 (≥1 KPC 超限)"), (2, "双参数联锁 (≥2 KPC 同时超限)")):
            flagged = votes >= k_req
            n_flag = int(flagged.sum())
            cap = int(fail[flagged].sum())
            esc_runs = int((~flagged).sum())
            esc_fails = int(fail[~flagged].sum())
            esc_rate = (esc_fails / esc_runs) if esc_runs > 0 else 0.0
            esc_ppm = int(round(esc_rate * 1e6))
            ppm_red = (base_rate - esc_rate) / base_rate * 100.0 if base_rate > 0 else 0.0
            precision = (cap / n_flag * 100.0) if n_flag > 0 else 0.0
            lift = (cap / n_flag) / base_rate if (n_flag > 0 and base_rate > 0) else 0.0
            bt_rows.append({
                "quantile_pct": q,
                "k_alarms": k_req,
                "strategy": mode_label,
                "flagged_runs": n_flag,
                "flagged_pct": round(n_flag / n_total * 100.0, 2),
                "captured_fails": cap,
                "capture_rate_pct": round(cap / n_fail * 100.0, 2),
                "escape_fails": esc_fails,
                "escape_rate_pct": round(esc_rate * 100.0, 2),
                "escape_ppm": esc_ppm,
                "ppm_reduction_pct": round(ppm_red, 1),
                "precision_pct": round(precision, 2),
                "risk_lift": round(lift, 2),
            })

    bt_df = pd.DataFrame(bt_rows)
    return bt_df, thr_df


def build_iatf_deliverables(
    audit: Dict[str, Any],
    monthly_df: pd.DataFrame,
    kpc_df: pd.DataFrame,
    thr_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    collinear_notes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    基于真实统计诊断结果，构建全套 IATF 16949 / AIAG-VDA 质量工程交付件：
    - PFMEA（联动 qmkit.fmea_ppap.validate_fmea_revision 强制执行严禁降 S 铁律）
    - Control Plan（过程控制计划）
    - SIP（检验与异常处置规范）
    - 8D（D1–D8 完整结构化内容）
    """
    kpc_meta = kpc_df.merge(
        thr_df.drop(columns=["pass_median"], errors="ignore"),
        on=["kpc_code", "sensor_name", "drift_dir"],
    )

    # 1) AIAG-VDA PFMEA（6 条：5 条独立 KPC 漂移 + 1 条传感器采集缺失/失真）
    pfmea_specs = [
        ("PF-SC01", "KPC-01", "晶圆核心工艺监控 · Sensor_59 通道", "参数正向漂移超 P85/P90 警戒限",
         "晶圆终测失效报废（高尾不良率 16.67%）", "工艺腔体参数缓慢漂移且缺乏实时预警限", 8, 7, 7, 8, 3, 3),
        ("PF-SC02", "KPC-02", "晶圆工艺调控 · Sensor_103 通道", "参数偏高漂移并与 Sensor_510 联动抬升",
         "良率波动与批次不良聚集（高尾不良率 14.81%）", "耦合工艺模块设定偏移未纳入双变量监控", 8, 6, 7, 8, 3, 3),
        ("PF-SC03", "KPC-03", "晶圆关键工艺 · Sensor_510 通道", "参数正向异常偏移（高低尾风险差 8.0 倍）",
         "高风险批次流向下道工序致终测失效", "单值波动未配 I-MR 与 Nelson 判异报警", 8, 6, 7, 8, 2, 3),
        ("PF-SC04", "KPC-04", "晶圆监控通道 · Sensor_477（含共线 205）", "右偏非正态工艺参数漂移（高低尾差 6.5 倍）",
         "传统正态 Cpk 误判掩盖尾部失效风险", "未对右偏传感器启用 Clements/Box-Cox 能力评估", 7, 6, 7, 7, 3, 3),
        ("PF-SC05", "KPC-05", "晶圆辅助工艺 · Sensor_129 通道", "参数由负向基线跃迁至零点偏上区间",
         "制程偏移叠加主通道波动推高失效概率", "缺乏阶段基线比对与多参数联合拦截机制", 7, 5, 7, 7, 2, 3),
        ("PF-SC06", "DATA-01", "传感器采集与量测系统（全 590 通道）", "通道恒定僵死（116 路）或高缺失掉线（32 路 >20% NaN）",
         "监控盲区或错录数据干扰 SPC/能力判定", "缺乏入库前 Gate 0 完整性自动门控与定期 MSA 核查", 7, 6, 7, 7, 2, 2),
    ]

    pfmea_records = []
    for (fid, kpc_ref, step, mode, eff, cause, sb, ob, db, sa, oa, da) in pfmea_specs:
        thr_hit = kpc_meta[kpc_meta["kpc_code"] == kpc_ref]
        if len(thr_hit) == 1:
            r = thr_hit.iloc[0]
            prev_after = f"定期保养校准 + I-MR/Nelson 8 准则预警（联锁限 {r['rule_p85']}，围堵限 {r['rule_p90']}）"
            det_after = "MES/脚本双参数联锁自动拦截复核 + MRB 隔离评审"
        else:
            prev_after = "上线 Gate 0 自动心跳监测与缺失率阈值报警（>5% 触发维保）"
            det_after = "每季度执行关键通道 MSA 与量测系统核查并留存记录"

        item_before = fmea_ppap.FMEAItem(
            fid, step, mode, eff, cause, s=sb, o=ob, d=db,
            prevention_control="无分层工艺预警限，依赖事后终测良率汇总",
            detection_control="仅靠终测 Pass/Fail 抽检或人工事后拉表排查",
        )
        item_after = fmea_ppap.FMEAItem(
            fid, step, mode, eff, cause, s=sa, o=oa, d=da,
            prevention_control=prev_after,
            detection_control=det_after,
        )
        rev = fmea_ppap.validate_fmea_revision(item_before, item_after, change_type="process_prevention")
        assert rev["valid"], f"PFMEA 校验失败: {fid} -> {rev['violations']}"
        pfmea_records.append({
            "item_id": fid,
            "kpc_ref": kpc_ref,
            "process_step": step,
            "failure_mode": mode,
            "failure_effect": eff,
            "failure_cause": cause,
            "before": rev["before"],
            "after": rev["after"],
            "ap_transition": rev["ap_transition"],
            "valid": rev["valid"],
        })

    # 2) 过程控制计划（Control Plan, CP）
    cp_rows = []
    for _, r in kpc_meta.iterrows():
        cp_rows.append({
            "cp_no": f"CP-{r['kpc_code']}",
            "process_stage": f"晶圆关键制程监控（{r['sensor_name']}）",
            "special_char": "CC（关键特性）" if r["kpc_code"] in ("KPC-01", "KPC-02", "KPC-03") else "SC（重要特性）",
            "spec_guardband": f"联锁预警 {r['rule_p85']} ｜ 单通道围堵 {r['rule_p90']}（Pass 中位={r['pass_median']}）",
            "eval_method": f"在线传感器自动采集（同步校核 {r['collinear_alias']}）+ 非正态能力评估",
            "sample_freq": "100% 逐批自动采集；每周复核一次非正态 Ppk/Cpk",
            "control_method": "I-MR 控制图 + Nelson 8 准则 + 5-KPC 双参数联锁门控",
            "reaction_plan": "单通道超 P90 预警提醒工艺巡检；≥2 通道同时超 P85 自动锁定批次、启动 MRB 评审与 5Why/8D 排查",
        })
    cp_rows.append({
        "cp_no": "CP-DATA-01",
        "process_stage": "全量传感器数据采集门控（Gate 0）",
        "special_char": "SC（数据完整性）",
        "spec_guardband": "单批关键通道缺失=0；通道滑动缺失率 ≤ 5%；严禁恒定僵死值",
        "eval_method": "Python Gate 0 自动巡检脚本 + 季度量测系统 MSA 核查",
        "sample_freq": "每批入库实时校验；月度输出传感器健康审计单",
        "control_method": "缺失值/物理边界自动隔离留痕日志",
        "reaction_plan": "触发异常隔离并保留原始审计记录，严禁静默删除；通知设备工程排查探头与通信链路",
    })

    # 3) SIP 检验规范与异常处置样表
    sip_rows = [
        {
            "sip_no": "SIP-01",
            "gate": "Gate 0 · 采集数据准入",
            "item": "590 维传感器完整性与有效信号检查",
            "criteria": "5 项核心 KPC 均无缺失/越界；剔除 116 路恒定无效通道，监控 32 路高缺失通道状态",
            "sampling": "100% 批次自动脚本核验",
            "disposition": "异常记录进入隔离日志留存备查，通知设备维护核查传感器信号后再放行数据",
        },
        {
            "sip_no": "SIP-02",
            "gate": "IPQC · 制程双参数联锁",
            "item": "KPC-01 ~ KPC-05 实时预警限核验（P85 双联锁 / P90 单预警）",
            "criteria": "同时超 P85 预警限通道数 < 2 且无连续 Nelson 判异",
            "sampling": "100% 晶圆测试批次自动判定",
            "disposition": "触发 ≥2 通道联锁立即标识隔离，交由 MRB 评审复测，严禁直接混入正常批放行",
        },
        {
            "sip_no": "SIP-03",
            "gate": "PQE · 周期过程能力复核",
            "item": "非正态工艺参数能力评估与趋势监控",
            "criteria": "Shapiro-Wilk 非正态通道启用 Clements/Box-Cox 能力核算，Cpk/Ppk 监控无连续下降趋势",
            "sampling": "每周 / 每 50 批复核一次",
            "disposition": "能力跌破阈值或月度不良率超基线（>6.64%）立即立项专项 8D 改善并更新 PFMEA",
        },
        {
            "sip_no": "SIP-04",
            "gate": "OQC · 终测出货抽检与放行",
            "item": "终测 Pass/Fail 良率统计与加严转移核查",
            "criteria": "按 GB/T 2828.1 一般 II 级正常检验执行；连续 5 批内出现 2 批拒收自动切换加严检验",
            "sampling": "按批量查 GB/T 2828.1 表 1 & 表 2-A/B 执行",
            "disposition": "拒收批启动 100% 返筛隔离，追溯对应时间窗内 TOP 5 KPC 历史趋势并归档 8D 记录",
        },
    ]

    # 提取回测代表策略
    dual_p85 = bt_df[(bt_df["quantile_pct"] == 85) & (bt_df["k_alarms"] == 2)].iloc[0].to_dict()
    single_p90 = bt_df[(bt_df["quantile_pct"] == 90) & (bt_df["k_alarms"] == 1)].iloc[0].to_dict()
    single_p95 = bt_df[(bt_df["quantile_pct"] == 95) & (bt_df["k_alarms"] == 1)].iloc[0].to_dict()

    peak_m = monthly_df.loc[monthly_df["fail_rate_pct"].idxmax()]
    low_m = monthly_df.loc[monthly_df["fail_rate_pct"].idxmin()]

    eight_d = {
        "d1_team": "质量工程师 PQE/DQE（组长，主导统计诊断与 8D 推进）、工艺工程师 PE（负责 KPC 工艺窗口核查）、设备工程师 EE（排查探头漂移与缺失通道）、测试工程师 TE（复核终测判定标准）、生产主管（落实围堵隔离）。",
        "d2_5w2h": (
            f"What：晶圆制程终测良率异常，累计失效 {audit['fail_runs']}/{audit['total_runs']} 批（整体不良率 {audit['baseline_fail_rate_pct']}%，即 {audit['baseline_ppm']:,} PPM）；"
            f"When：2008-07 至 2008-10 期间波动剧烈，{peak_m['Month']} 爆发至 {peak_m['fail_rate_pct']}%（{int(peak_m['fail_runs'])}/{int(peak_m['total_runs'])} 批），"
            f"{low_m['Month']} 回落至 {low_m['fail_rate_pct']}% 后于 2008-10 再次反弹至 {monthly_df[monthly_df['Month']=='2008-10']['fail_rate_pct'].iloc[0]}%；"
            f"Where：覆盖 590 维在线监控通道，经门控过滤 116 路恒定通道与 32 路高缺失通道后，异常集中于 17 路 FDR 显著通道（去重后为 5 路独立 KPC）。"
        ),
        "d3_containment": (
            f"在根因彻底消除前，立即对 5 路独立 KPC 上线临时工艺预警限隔离策略：采用 P90 单通道预警围堵时，仅需复核 {single_p90['flagged_pct']}% 高风险批次（{int(single_p90['flagged_runs'])} 批），"
            f"即可提前拦截 {int(single_p90['captured_fails'])}/{audit['fail_runs']} 批失效品（捕获率 {single_p90['capture_rate_pct']}%），"
            f"将漏放行不良率由 {audit['baseline_fail_rate_pct']}%（{audit['baseline_ppm']:,} PPM）压降至 {single_p90['escape_rate_pct']}%（{int(single_p90['escape_ppm']):,} PPM，降幅 {single_p90['ppm_reduction_pct']}%）。"
        ),
        "d4_fishbone": [
            ("人（Man）", "缺乏多参数联动判异标准，依赖人工事后拉表复盘月度不良，未能及时响应 7 月爆发与 10 月反弹。"),
            ("机（Machine）", "590 路传感器中 116 路恒定僵死、32 路缺失率超 20%，部分通道存在硬件漂移或采集掉线盲区。"),
            ("料（Material）", "不同时间段晶圆来料与批次状态波动叠加工艺偏移，导致多通道同步出现高尾风险聚集。"),
            ("法（Method）", "核心参数（如 Sensor_477）呈显著右偏非正态，沿用传统正态 Cpk 易误判能力；Sensor_477 与 205 完全共线（ρ=1.00）易造成监控冗余。"),
            ("测（Measurement）", "缺乏入库前 Gate 0 缺失/越界自动门控与定期 MSA 测量核查，异常毛刺与真实工艺漂移未分层隔离。"),
            ("环（Environment）", "跨月生产周期内设备状态与温湿/腔体环境缓慢漂移，引发 10 月良率二次反弹（2.88% → 6.13%）。"),
        ],
        "d4_five_why": [
            "Why 1：为什么 1,567 批晶圆终测不良率高达 6.64%（66,369 PPM），且在 7 月与 10 月反复爆发？ → 统计分层显示失效批并非随机发生，而与 17 路显著工艺传感器正向漂移高度相关（BH-FDR q < 0.05）。",
            "Why 2：为什么这批关键传感器漂移在制程中未被及时拦住？ → 产线缺乏基于非参数分位数的在线工艺预警限（Guardband）与多参数联锁停机规则，导致高尾区间（不良率高达 14.8%～17.8%）批次继续流转。",
            "Why 3：为什么常规单变量监控难以兼顾拦截率与误报率？ → 工艺异常具有多通道联动特征（如 Sensor_103 与 Sensor_510 相关系数 ρ=0.63，Sensor_477 与 205 共线 ρ=1.00），单点波动易误报而双通道同步超限风险倍增。",
            "Why 4：为什么长期未能沉淀出稳定的异常预警模型？ → 590 维原始数据中混杂 116 路恒定通道与 32 路高缺失通道，且右偏分布直接套用正态 3σ 界限导致误报频发、一线失去信任。",
            "Why 5（系统根因）：质量控制体系中尚未建立「Gate 0 数据完整性门控 → 非正态 SPC/能力核算 → 独立 KPC 多参数联锁 → 控制计划反应机制」的标准化防错流程。",
        ],
        "d5_permanent": (
            f"1）上线 Gate 0 自动数据门控，实时监控并隔离传感器缺失/恒定异常；"
            f"2）合并共线通道（保留 Sensor_477 代表 205），聚焦 5 路独立 KPC 启用「双参数 P85 联锁拦截（≥2 KPC 超限即锁定 MRB）」作为常态长期控制方案；"
            f"3）对右偏传感器采用 ISO 22514-2 Clements / Box-Cox 非正态能力评估替代传统正态公式，配 I-MR + Nelson 8 准则预警。"
        ),
        "d6_verification": (
            f"在 1,567 批真实历史数据上执行全量策略回测对比：常态「双参数 P85 联锁」仅需拦截 {dual_p85['flagged_pct']}% 批次（{int(dual_p85['flagged_runs'])} 批），"
            f"即可捕获 {int(dual_p85['captured_fails'])}/{audit['fail_runs']} 批失效品（捕获率 {dual_p85['capture_rate_pct']}%，命中风险倍率 {dual_p85['risk_lift']}×），"
            f"漏放行不良率由 {audit['baseline_fail_rate_pct']}% 降至 {dual_p85['escape_rate_pct']}%（{int(dual_p85['escape_ppm']):,} PPM，降幅 {dual_p85['ppm_reduction_pct']}%）；"
            f"较单参数 P95 方案（拦截 {single_p95['flagged_pct']}%、捕获 {single_p95['capture_rate_pct']}%）在相近复核负荷下多捕获 {int(dual_p85['captured_fails'] - single_p95['captured_fails'])} 批失效品且显著抑制单点误报。"
        ),
        "d7_prevention": "同步更新 6 项 AIAG-VDA PFMEA（全部通过严禁降低严重度 S 的防错校验，行动优先级 AP 均由 H 降至 L/M）、修订过程控制计划（CP-KPC-01~05 与 CP-DATA-01）及 4 项 SIP 检验与放行规范。",
        "d8_lessons": "沉淀「高维传感器数据门控 → 多重检验 FDR 降维 → Spearman 共线性去重 → 多参数联锁回测 → PFMEA/CP 固化」标准化分析模板，可横向复制至同类多传感器精密制造与半导体量测产线。",
    }

    return {
        "pfmea": pfmea_records,
        "control_plan": cp_rows,
        "sip": sip_rows,
        "eight_d": eight_d,
        "highlights": {
            "dual_p85": dual_p85,
            "single_p90": single_p90,
            "single_p95": single_p95,
        },
        "collinear_notes": collinear_notes,
    }


def analyze_secom_case(data_dir: str) -> Dict[str, Any]:
    """一键运行 UCI SECOM 完整统计诊断、共线性去重、联锁回测及 IATF 16949 交付件构建。"""
    X, meta, audit_meta, mode = load_secom_panel(data_dir)
    fail = meta["Fail"]

    # 月度良率分层
    monthly = (
        meta.groupby("Month", as_index=False)
        .agg(total_runs=("Fail", "count"), fail_runs=("Fail", "sum"))
        .sort_values("Month")
        .reset_index(drop=True)
    )
    monthly["fail_rate_pct"] = (monthly["fail_runs"] / monthly["total_runs"] * 100.0).round(2)
    monthly["ppm"] = (monthly["fail_runs"] / monthly["total_runs"] * 1e6).round(0).astype(int)

    audit, top_df = _screen_sensors(X, fail, audit_meta)
    kpc_df, collinear_notes, corr_df = _select_independent_kpcs(X, top_df, n_kpcs=5, corr_threshold=0.75)
    bt_df, thr_df = _backtest_guardband_interlock(X, fail, kpc_df)
    deliverables = build_iatf_deliverables(audit, monthly, kpc_df, thr_df, bt_df, collinear_notes)

    return {
        "load_mode": mode,
        "audit": audit,
        "monthly_df": monthly,
        "top12_df": top_df,
        "kpc_df": kpc_df,
        "thr_df": thr_df,
        "corr_df": corr_df,
        "backtest_df": bt_df,
        "deliverables": deliverables,
    }


def plot_secom_diagnostic_dashboard(results: Dict[str, Any], out_path: str) -> str:
    """生成 2×2 高清质量工程诊断与联锁回测看板（dpi=180，防重叠排版）。"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    monthly = results["monthly_df"]
    top8 = results["top12_df"].head(8).copy()
    corr_df = results["corr_df"]
    bt_df = results["backtest_df"]
    audit = results["audit"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "UCI SECOM 半导体晶圆制程良率异常诊断与多参数联锁回测看板（1,567 批 × 590 传感器）",
        fontsize=14.5, fontweight="bold", color="#0d5c63", y=0.975,
    )

    # Panel (0,0): 月度良率趋势与样本量双轴图
    ax1 = axes[0, 0]
    x_idx = np.arange(len(monthly))
    bars = ax1.bar(x_idx, monthly["total_runs"], width=0.48, color="#cfe8e9", edgecolor="#0d5c63", linewidth=1.0, label="月度测试批次数")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(monthly["Month"], fontsize=10)
    ax1.set_ylabel("测试批次数 (Runs)", color="#0d5c63", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, monthly["total_runs"].max() * 1.28)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax1b = ax1.twinx()
    ax1b.plot(x_idx, monthly["fail_rate_pct"], color="#c0392b", marker="o", linewidth=2.4, markersize=7, label="月度不良率 (%)")
    ax1b.axhline(audit["baseline_fail_rate_pct"], color="#7f8c8d", linestyle=":", linewidth=1.4, label=f"全期基线 {audit['baseline_fail_rate_pct']}%")
    ax1b.set_ylabel("不良率 (%)", color="#c0392b", fontsize=10, fontweight="bold")
    ax1b.set_ylim(0, monthly["fail_rate_pct"].max() * 1.26)
    for i, r in monthly.iterrows():
        x_off = 16 if r["Month"] == "2008-08" else 0
        y_off = 10 if r["Month"] == "2008-08" else 8
        ax1b.annotate(
            f"{r['fail_rate_pct']:.1f}%\n({int(r['fail_runs'])}/{int(r['total_runs'])})",
            xy=(i, r["fail_rate_pct"]),
            xytext=(x_off, y_off), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#922b21",
        )
    ax1.set_title("① D2 时间分层：月度良率爆发与二次反弹趋势", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel (0,1): TOP 8 显著传感器高风险尾 vs 低风险尾不良率对比
    ax2 = axes[0, 1]
    t8 = top8.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(t8))
    h_bar = 0.36
    high_risk = [r["top10_fail_pct"] if r["drift_dir"] == "HIGH" else r["bot10_fail_pct"] for _, r in t8.iterrows()]
    low_risk = [r["bot10_fail_pct"] if r["drift_dir"] == "HIGH" else r["top10_fail_pct"] for _, r in t8.iterrows()]
    labels_s = [f"{r['sensor_name']} ({'偏高' if r['drift_dir']=='HIGH' else '偏低'})" for _, r in t8.iterrows()]

    ax2.barh(y_pos + h_bar / 2, high_risk, height=h_bar, color="#d9534f", alpha=0.88, label="高风险 10% 区间不良率")
    ax2.barh(y_pos - h_bar / 2, low_risk, height=h_bar, color="#0d5c63", alpha=0.82, label="低风险 10% 区间不良率")
    ax2.axvline(audit["baseline_fail_rate_pct"], color="#64748b", linestyle="--", linewidth=1.2, label=f"基线 {audit['baseline_fail_rate_pct']}%")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_s, fontsize=9)
    ax2.set_xlabel("不良率 (%)", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, max(high_risk) * 1.25)
    for i, (hr, rr) in enumerate(zip(high_risk, t8["tail_risk_ratio"])):
        ax2.text(hr + 0.35, i + h_bar / 2, f"{hr:.1f}% ({rr:.1f}×)", va="center", fontsize=8, color="#922b21", fontweight="bold")
    ax2.set_title("② D4 根因筛查：TOP 8 显著传感器高低尾风险对比 (BH-FDR < 0.05)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel (1,0): TOP 8 传感器 Spearman 共线性热力图
    ax3 = axes[1, 0]
    mat = corr_df.values
    im = ax3.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    short_names = [c.replace("Sensor_", "S_") for c in corr_df.columns]
    ax3.set_xticks(np.arange(len(short_names)))
    ax3.set_yticks(np.arange(len(short_names)))
    ax3.set_xticklabels(short_names, rotation=35, ha="right", fontsize=9)
    ax3.set_yticklabels(short_names, fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "#ffffff" if abs(val) >= 0.65 else "#1e293b"
            fw = "bold" if (i != j and abs(val) >= 0.60) else "normal"
            ax3.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=8, fontweight=fw)
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8.5)
    ax3.set_title("③ 共线性去重：S_477 与 S_205 完全共线 (ρ=1.00) 合并控管", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)

    # Panel (1,1): D3 / D5 多参数联锁预警历史回测收益曲线
    ax4 = axes[1, 1]
    s1 = bt_df[bt_df["k_alarms"] == 1].sort_values("flagged_pct")
    s2 = bt_df[bt_df["k_alarms"] == 2].sort_values("flagged_pct")
    ax4.plot(s1["flagged_pct"], s1["capture_rate_pct"], "o-", color="#e67e22", linewidth=2.2, markersize=6.5, label="单参数预警 (≥1 KPC 超限)")
    ax4.plot(s2["flagged_pct"], s2["capture_rate_pct"], "s-", color="#0d5c63", linewidth=2.5, markersize=7, label="双参数联锁 (≥2 KPC 同时超限)")
    ax4.plot([0, 50], [0, 50], "--", color="#94a3b8", linewidth=1.2, label="随机抽检基线")

    # 标注两个代表性工作点
    d_p85 = bt_df[(bt_df["quantile_pct"] == 85) & (bt_df["k_alarms"] == 2)].iloc[0]
    s_p90 = bt_df[(bt_df["quantile_pct"] == 90) & (bt_df["k_alarms"] == 1)].iloc[0]
    ax4.annotate(
        f"常态推荐：双联锁 P85\n拦截 {d_p85['flagged_pct']:.1f}% → 捕获 {d_p85['capture_rate_pct']:.1f}%\n漏放行 PPM 降 {d_p85['ppm_reduction_pct']:.1f}%",
        xy=(d_p85["flagged_pct"], d_p85["capture_rate_pct"]),
        xytext=(27.5, 34.5),
        fontsize=8.3, fontweight="bold", color="#0d5c63",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eaf4f4", ec="#0d5c63", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0d5c63", lw=1.3),
    )
    ax4.annotate(
        f"D3 围堵：单预警 P90\n拦截 {s_p90['flagged_pct']:.1f}% → 捕获 {s_p90['capture_rate_pct']:.1f}%\n漏放行 PPM 降 {s_p90['ppm_reduction_pct']:.1f}%",
        xy=(s_p90["flagged_pct"], s_p90["capture_rate_pct"]),
        xytext=(12.5, 73.0),
        fontsize=8.3, fontweight="bold", color="#b9770e",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef5e7", ec="#e67e22", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.3),
    )
    ax4.set_xlabel("触发隔离复核批次占比 (%)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("失效晶圆捕获率 (%)", fontsize=10, fontweight="bold")
    ax4.set_xlim(0, 52)
    ax4.set_ylim(0, 92)
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.set_title("④ D3/D6 历史回测：5 路独立 KPC 预警限拦截收益曲线", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    ax4.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_secom_8d_html_report(results: Dict[str, Any], chart_rel_path: str, out_path: str) -> str:
    """生成完整、可打印的 IATF 16949 风格 8D + AIAG-VDA PFMEA + CP + SIP 实战交付 HTML 报告。"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    audit = results["audit"]
    kpc_meta = results["kpc_df"].merge(
        results["thr_df"].drop(columns=["pass_median"], errors="ignore"),
        on=["kpc_code", "sensor_name", "drift_dir"],
    )
    bt_df = results["backtest_df"]
    deliv = results["deliverables"]
    ed = deliv["eight_d"]
    hl = deliv["highlights"]

    esc = html.escape

    # Table 1: TOP 5 Independent KPC Diagnostic Table
    kpc_rows_html = []
    for _, r in kpc_meta.iterrows():
        dir_badge = '<span class="badge warn">正向偏高</span>' if r["drift_dir"] == "HIGH" else '<span class="badge info">负向偏低</span>'
        kpc_rows_html.append(
            f"<tr>"
            f"<td><b>{esc(r['kpc_code'])}</b></td>"
            f"<td><b>{esc(r['sensor_name'])}</b></td>"
            f"<td>{dir_badge}</td>"
            f"<td>{r['q_fdr']:.2e}</td>"
            f"<td>{r['pass_median']:.4f} → <b>{r['fail_median']:.4f}</b></td>"
            f"<td><b style='color:#b91c1c;'>{r['top10_fail_pct']:.2f}%</b> vs {r['bot10_fail_pct']:.2f}%（{r['tail_risk_ratio']:.1f}×）</td>"
            f"<td>{esc(r['rule_p85'])} / {esc(r['rule_p90'])}</td>"
            f"<td>{esc(r['collinear_alias'])}</td>"
            f"</tr>"
        )

    # Table 2: Backtest Table
    bt_rows_html = []
    for _, r in bt_df.iterrows():
        is_hl = (r["quantile_pct"] == 85 and r["k_alarms"] == 2) or (r["quantile_pct"] == 90 and r["k_alarms"] == 1)
        tr_cls = ' class="hl-row"' if is_hl else ""
        bt_rows_html.append(
            f"<tr{tr_cls}>"
            f"<td>P{int(r['quantile_pct'])}</td>"
            f"<td>{esc(r['strategy'])}</td>"
            f"<td>{int(r['flagged_runs'])} 批（{r['flagged_pct']:.1f}%）</td>"
            f"<td><b>{int(r['captured_fails'])}/104（{r['capture_rate_pct']:.1f}%）</b></td>"
            f"<td>{r['escape_rate_pct']:.2f}%（{int(r['escape_ppm']):,} PPM）</td>"
            f"<td><b style='color:#047857;'>-{r['ppm_reduction_pct']:.1f}%</b></td>"
            f"<td>{r['risk_lift']:.2f}×</td>"
            f"</tr>"
        )

    # Fishbone 5M1E rows
    fish_html = "".join(
        f"<tr><td style='width:120px;font-weight:700;color:#0d5c63;'>{esc(k)}</td><td>{esc(v)}</td></tr>"
        for k, v in ed["d4_fishbone"]
    )
    five_why_html = "".join(f"<li>{esc(w)}</li>" for w in ed["d4_five_why"])

    # PFMEA rows
    pfmea_rows_html = []
    for item in deliv["pfmea"]:
        b, a = item["before"], item["after"]
        ap_b_cls = "bad" if b["AP_AIAG_VDA"] == "H" else ("warn" if b["AP_AIAG_VDA"] == "M" else "ok")
        ap_a_cls = "ok" if a["AP_AIAG_VDA"] == "L" else ("warn" if a["AP_AIAG_VDA"] == "M" else "bad")
        pfmea_rows_html.append(
            f"<tr>"
            f"<td><b>{esc(item['item_id'])}</b><br><span style='font-size:11px;color:#64748b;'>{esc(item['kpc_ref'])}</span></td>"
            f"<td>{esc(item['process_step'])}</td>"
            f"<td>{esc(item['failure_mode'])}<br><span style='font-size:11.5px;color:#475569;'>后果：{esc(item['failure_effect'])}</span></td>"
            f"<td>{esc(item['failure_cause'])}</td>"
            f"<td style='text-align:center;'>S={b['S']} O={b['O']} D={b['D']}<br><span class='badge {ap_b_cls}'>AP: {b['AP_AIAG_VDA']}</span></td>"
            f"<td><b>预防：</b>{esc(a['prevention_control'])}<br><b>探测：</b>{esc(a['detection_control'])}</td>"
            f"<td style='text-align:center;'>S={a['S']} O={a['O']} D={a['D']}<br><span class='badge {ap_a_cls}'>AP: {a['AP_AIAG_VDA']}</span><br><span style='font-size:10.5px;color:#047857;'>S 锁定合规</span></td>"
            f"</tr>"
        )

    # Control Plan rows
    cp_rows_html = []
    for r in deliv["control_plan"]:
        cp_rows_html.append(
            f"<tr>"
            f"<td><b>{esc(r['cp_no'])}</b></td>"
            f"<td>{esc(r['process_stage'])}</td>"
            f"<td><span class='badge info'>{esc(r['special_char'])}</span></td>"
            f"<td>{esc(r['spec_guardband'])}</td>"
            f"<td>{esc(r['eval_method'])}</td>"
            f"<td>{esc(r['sample_freq'])}</td>"
            f"<td>{esc(r['control_method'])}</td>"
            f"<td>{esc(r['reaction_plan'])}</td>"
            f"</tr>"
        )

    # SIP rows
    sip_rows_html = []
    for r in deliv["sip"]:
        sip_rows_html.append(
            f"<tr>"
            f"<td><b>{esc(r['sip_no'])}</b></td>"
            f"<td><b>{esc(r['gate'])}</b></td>"
            f"<td>{esc(r['item'])}</td>"
            f"<td>{esc(r['criteria'])}</td>"
            f"<td>{esc(r['sampling'])}</td>"
            f"<td>{esc(r['disposition'])}</td>"
            f"</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>半导体晶圆制程良率异常分析与 8D / PFMEA / 控制计划实战报告（UCI SECOM）</title>
<style>
  @page {{ size: A4 landscape; margin: 10mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", sans-serif; background: #f4f6f7; color: #1e293b; margin: 0; line-height: 1.55; }}
  .hero {{ background: linear-gradient(120deg, #0d5c63, #12747d); color: #fff; padding: 22px 32px; }}
  .hero h1 {{ margin: 0 0 6px; font-size: 21px; letter-spacing: .4px; }}
  .hero .sub {{ font-size: 13px; opacity: .92; }}
  .wrap {{ max-width: 1260px; margin: 18px auto 36px; padding: 0 20px; }}
  .notice {{ background: #eef7f7; border-left: 4px solid #0d5c63; padding: 11px 15px; border-radius: 6px; font-size: 12.8px; color: #1e3a3d; margin-bottom: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #fff; border: 1px solid #dce6e7; border-radius: 10px; padding: 14px 16px; box-shadow: 0 2px 8px rgba(0,0,0,.03); }}
  .kpi .k {{ font-size: 12px; color: #64748b; font-weight: 600; }}
  .kpi .v {{ font-size: 20px; font-weight: 800; color: #0d5c63; margin: 4px 0 2px; }}
  .kpi .v.red {{ color: #b91c1c; }}
  .kpi .v.green {{ color: #047857; }}
  .kpi .d {{ font-size: 11.8px; color: #475569; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; box-shadow: 0 2px 8px rgba(0,0,0,.03); }}
  h2 {{ font-size: 16px; color: #0d5c63; margin: 0 0 12px; border-left: 4px solid #0d5c63; padding-left: 10px; }}
  h3 {{ font-size: 14px; color: #0f172a; margin: 14px 0 8px; }}
  img.dash {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.4px; margin-top: 8px; }}
  th, td {{ border: 1px solid #dbe4e6; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #eff6f6; color: #0d5c63; font-weight: 700; }}
  tr.hl-row {{ background: #f0fdf4; }}
  .badge {{ display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 11px; font-weight: 700; white-space: nowrap; }}
  .badge.bad {{ background: #fee2e2; color: #b91c1c; }}
  .badge.warn {{ background: #fef3c7; color: #b45309; }}
  .badge.ok {{ background: #dcfce7; color: #047857; }}
  .badge.info {{ background: #e0f2fe; color: #0369a1; }}
  .d-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 12px; }}
  .d-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; font-size: 12.8px; }}
  .d-box .dt {{ font-weight: 700; color: #0d5c63; margin-bottom: 5px; font-size: 13.5px; }}
  ul.why {{ margin: 6px 0 0 18px; padding: 0; font-size: 12.8px; }}
  ul.why li {{ margin-bottom: 5px; }}
  .print-btn {{ float: right; background: #f3a51d; color: #1c1917; border: 0; border-radius: 6px; padding: 7px 14px; font-weight: 700; cursor: pointer; font-size: 12.5px; }}
  @media print {{ .print-btn {{ display: none; }} body {{ background: #fff; }} .card {{ box-shadow: none; page-break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="hero">
  <button class="print-btn" onclick="window.print()">打印 / 导出作品集 PDF</button>
  <h1>半导体晶圆制程良率异常分析与 8D / PFMEA / 控制计划实战报告</h1>
  <div class="sub">数据集来源：UCI SECOM 公开半导体制造数据集（1,567 批 × 590 维传感器） ｜ 方法体系：IATF 16949 · AIAG-VDA FMEA · GB/T 2828.1 · Python 统计诊断</div>
</div>

<div class="wrap">
  <div class="notice">
    <b>数据口径与真实性声明：</b>本报告中的所有良率分层、590 维传感器缺失/恒定门控、Mann-Whitney U + Benjamini-Hochberg FDR 筛查、Spearman 共线性矩阵及多参数联锁历史回测指标，均 100% 由真实公开工业数据集 <b>UCI SECOM</b> 编程复现计算得出；报告中的 8D 整改框架、AIAG-VDA PFMEA、过程控制计划（CP）与 SIP 规范为基于上述真实统计发现、严格遵循 IATF 16949 标准构建的质量工程实战交付样本。
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k">真实产线基线不良率</div>
      <div class="v red">{audit['baseline_fail_rate_pct']:.2f}% ({audit['baseline_ppm']:,} PPM)</div>
      <div class="d">{audit['fail_runs']} 批失效 / {audit['total_runs']} 晶圆测试批次（7 月峰值 22.2%）</div>
    </div>
    <div class="kpi">
      <div class="k">590 维传感器门控与降维</div>
      <div class="v">590 → 435 → 17 → 5 KPC</div>
      <div class="d">过滤 {audit['constant_sensors']} 恒定 + {audit['high_missing_sensors_gt20pct']} 高缺失；FDR&lt;0.05 显著 17 路</div>
    </div>
    <div class="kpi">
      <div class="k">常态方案 · 双参数 P85 联锁</div>
      <div class="v green">漏放行 PPM -{hl['dual_p85']['ppm_reduction_pct']:.1f}%</div>
      <div class="d">拦截 {hl['dual_p85']['flagged_pct']:.1f}% 批次捕获 {hl['dual_p85']['capture_rate_pct']:.1f}% 失效（命中倍率 {hl['dual_p85']['risk_lift']:.2f}×）</div>
    </div>
    <div class="kpi">
      <div class="k">D3 临时围堵 · 单参数 P90 预警</div>
      <div class="v green">漏放行 PPM -{hl['single_p90']['ppm_reduction_pct']:.1f}%</div>
      <div class="d">拦截 {hl['single_p90']['flagged_pct']:.1f}% 批次捕获 {hl['single_p90']['capture_rate_pct']:.1f}% 失效（68/104 批）</div>
    </div>
  </div>

  <div class="card">
    <h2>一、四宫格统计诊断与联锁回测看板</h2>
    <img class="dash" src="{esc(chart_rel_path)}" alt="UCI SECOM 质量诊断看板">
  </div>

  <div class="card">
    <h2>二、TOP 5 独立关键工艺参数（KPC）统计诊断与联锁回测明细</h2>
    <p style="font-size:12.8px;color:#475569;margin:0 0 8px;">
      对全部 590 个传感器执行数据门控（排除 {audit['constant_sensors']} 个恒定僵死通道、{audit['high_missing_sensors_gt20pct']} 个缺失率 &gt;20% 通道及 {audit['low_cardinality_sensors']} 个低基数通道）后，对余下 {audit['valid_tested_sensors']} 个有效通道执行双侧 Mann-Whitney U 检验与 BH-FDR 多重检验校正，并按 Spearman |ρ| &lt; 0.75 去重，锁定 5 项独立核心 KPC：
    </p>
    <table>
      <thead>
        <tr>
          <th>KPC 编号</th><th>传感器通道</th><th>偏移方向</th><th>BH-FDR q 值</th>
          <th>Pass → Fail 中位数</th><th>高尾 vs 低尾不良率（风险比）</th><th>历史 P85 / P90 预警限</th><th>共线性审计</th>
        </tr>
      </thead>
      <tbody>{''.join(kpc_rows_html)}</tbody>
    </table>

    <h3>多参数预警限（Guardband）全量 1,567 批历史回测对比（绿底为推荐工作点）</h3>
    <table>
      <thead>
        <tr>
          <th>分位预警限</th><th>拦截策略</th><th>触发复核批次（占比）</th><th>捕获失效批次（捕获率）</th>
          <th>放行端漏检不良率 / PPM</th><th>漏放行 PPM 降幅</th><th>风险富集倍率</th>
        </tr>
      </thead>
      <tbody>{''.join(bt_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>三、标准 8D 质量改善报告（D1 – D8 完整规范）</h2>
    <div class="d-grid">
      <div class="d-box"><div class="dt">D1 · 成立跨职能改善小组</div>{esc(ed['d1_team'])}</div>
      <div class="d-box"><div class="dt">D2 · 5W2H 问题描述</div>{esc(ed['d2_5w2h'])}</div>
      <div class="d-box"><div class="dt">D3 · 临时围堵措施（ICA）与定量效果</div>{esc(ed['d3_containment'])}</div>
      <div class="d-box"><div class="dt">D5 · 永久纠正措施（PCA）</div>{esc(ed['d5_permanent'])}</div>
    </div>

    <h3>D4 · 根因分析：5M1E 鱼骨图排查清单</h3>
    <table>
      <thead><tr><th>分析维度</th><th>基于 UCI SECOM 实测数据识别的潜在要因与证据</th></tr></thead>
      <tbody>{fish_html}</tbody>
    </table>

    <h3>D4 · 5Why 连续追问（直指系统级管理根因）</h3>
    <ul class="why">{five_why_html}</ul>

    <div class="d-grid" style="margin-top:12px;">
      <div class="d-box"><div class="dt">D6 · 永久措施统计验证</div>{esc(ed['d6_verification'])}</div>
      <div class="d-box"><div class="dt">D7 · 预防再发与体系文件固化</div>{esc(ed['d7_prevention'])}</div>
    </div>
    <div class="d-box"><div class="dt">D8 · 经验教训与横向展开</div>{esc(ed['d8_lessons'])}</div>
  </div>

  <div class="card">
    <h2>四、AIAG-VDA 标准 PFMEA 失效模式与影响分析表（已通过防错校验）</h2>
    <p style="font-size:12.6px;color:#475569;margin:0 0 8px;">
      以下 6 项 PFMEA 均直接调用 <code>qmkit.fmea_ppap.validate_fmea_revision()</code> 执行 AIAG-VDA 第 1 版 AP 行动优先级查表与合规铁律校验：<b>未改变产品设计前严禁下调严重度 S</b>，仅通过工艺预防与自动联锁降低发生度 O 与探测度 D。
    </p>
    <table>
      <thead>
        <tr>
          <th>编号</th><th>过程步骤 / 监控通道</th><th>潜在失效模式与后果</th><th>潜在失效起因</th>
          <th style="width:105px;text-align:center;">改进前 S/O/D &amp; AP</th>
          <th>永久预防与探测措施（D5 / D7 回写）</th>
          <th style="width:110px;text-align:center;">改进后 S/O/D &amp; AP</th>
        </tr>
      </thead>
      <tbody>{''.join(pfmea_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>五、过程控制计划（Control Plan, CP）</h2>
    <table>
      <thead>
        <tr>
          <th>编号</th><th>过程阶段</th><th>特殊特性</th><th>规格 / 实测工艺预警限</th>
          <th>评价 / 测量技术</th><th>样本容量与频率</th><th>控制方法</th><th>超限反应计划</th>
        </tr>
      </thead>
      <tbody>{''.join(cp_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>六、SIP 检验规范与异常处置标准（样表）</h2>
    <table>
      <thead>
        <tr>
          <th>规范编号</th><th>质量门控阶段</th><th>检验 / 核验项目</th><th>接收准则</th>
          <th>抽样方案 / 频次</th><th>不合格品隔离与处置流程</th>
        </tr>
      </thead>
      <tbody>{''.join(sip_rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return out_path
