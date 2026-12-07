"""
qmkit/report.py
统一高质量图表绘制 + 8D 全闭环 HTML 质量分析报告生成器（零外部前端依赖，直接双击打开/打印 PDF）。
"""

from typing import Any, Dict, List, Optional
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def plot_msa_comparison(before_gate: dict, after_gate: dict, out_path: str, title_prefix: str = "") -> str:
    """绘制 MSA 整改前 vs 整改后双引擎（ANOVA）对比图。"""
    b = before_gate["primary_anova"]
    a = after_gate["primary_anova"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160, facecolor="#f7f9f8")
    fig.suptitle(f"{title_prefix}MSA 测量系统分析（ANOVA 对标 Minitab）· 整改前 vs 整改后",
                 fontsize=15, fontweight="bold", color="#0d5c63", y=0.97)

    ax1 = axes[0]
    ax1.set_facecolor("#ffffff")
    labels = ["重复性 %EV", "再现性 %AV", "%StudyVar(TV)", "%Tolerance(公差)"]
    b_vals = [b["pct_study_var_EV"], b["pct_study_var_AV"], b["pct_study_var_GRR"], b["pct_tolerance_GRR"] or 0.0]
    a_vals = [a["pct_study_var_EV"], a["pct_study_var_AV"], a["pct_study_var_GRR"], a["pct_tolerance_GRR"] or 0.0]

    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax1.bar(x - w / 2, b_vals, width=w, color="#dc2626", alpha=0.85, label=f"整改前（{b['verdict']}）")
    bars2 = ax1.bar(x + w / 2, a_vals, width=w, color="#059669", alpha=0.88, label=f"整改后（{a['verdict']}）")
    ax1.axhline(10, color="#059669", linestyle="--", lw=1.4, label="10% 绿灯合格线")
    ax1.axhline(30, color="#dc2626", linestyle=":", lw=1.5, label="30% 红灯拦截线")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3)
    ax1.set_ylim(0, max(max(b_vals), 35) + 15)
    ax1.set_ylabel("测量误差占比 (%)", fontsize=10)
    ax1.set_title(f"1. GR&R 变差分解（ndc: {b['ndc']} -> {a['ndc']}）", fontsize=11.5, fontweight="bold", color="#0d5c63", pad=8)
    ax1.legend(loc="upper left", fontsize=8.1)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    ax2.set_facecolor("#ffffff")
    ops = list(b["operator_means"].keys())
    bm = [b["operator_means"][o] for o in ops]
    am = [a["operator_means"][o] for o in ops]
    ax2.plot(ops, bm, marker="o", color="#dc2626", lw=2.2, markersize=8, label="整改前（评价人均值差异显著）")
    ax2.plot(ops, am, marker="s", color="#059669", lw=2.2, markersize=8, label="整改后（统一SOP + 防错量具）")
    mid = float(np.mean(am))
    ax2.axhline(mid, color="#64748b", linestyle=":", lw=1.1)
    span = max(max(bm) - min(bm), 0.01) * 1.4
    ax2.set_ylim(mid - span, mid + span)
    for i, (bv, av_) in enumerate(zip(bm, am)):
        ax2.text(i, bv + span * 0.08, f"{bv:.4f}", ha="center", fontsize=8.8, color="#b91c1c", fontweight="bold")
        ax2.text(i, av_ - span * 0.14, f"{av_:.4f}", ha="center", fontsize=8.8, color="#065f46", fontweight="bold")
    ax2.set_ylabel("评价人测量均值", fontsize=10)
    ax2.set_title("2. 评价人均值一致性（再现性 AV 诊断）", fontsize=11.5, fontweight="bold", color="#0d5c63", pad=8)
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def plot_spc_control_chart(spc_res: dict, out_path: str, unit: str = "mm", title_prefix: str = "") -> str:
    """绘制自适应控制图（Xbar-R / Xbar-S / I-MR），清晰隔离 Phase I 与 Phase II 并标红 Nelson 判异点。"""
    p = spc_res["primary_chart"]
    s = spc_res["secondary_chart"]
    p1_cnt = spc_res["phase1_count"]
    cap1 = spc_res.get("capability_phase1") or {}
    cap_all = spc_res.get("capability_overall") or {}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 8.2), dpi=160, facecolor="#f7f9f8",
                                   gridspec_kw={"height_ratios": [1.35, 0.85]})
    fig.suptitle(f"{title_prefix}SPC 统计过程控制（{spc_res['chart_type'].upper()} · 8 条 Nelson 判异规则）",
                 fontsize=15, fontweight="bold", color="#0d5c63", y=0.97)

    xs = np.arange(1, len(p["values"]) + 1)
    ys = np.array(p["values"])

    ax1.set_facecolor("#ffffff")
    ax1.axhspan(p["LCL"], p["UCL"], color="#ecfdf5", alpha=0.52)
    ax1.plot(xs, ys, marker="o", color="#0d5c63", lw=2, markersize=5.2, label=p["name"])

    alert_idxs = [a["index"] for a in spc_res["all_alerts"]]
    if alert_idxs:
        ax1.scatter(xs[alert_idxs], ys[alert_idxs], color="#dc2626", s=82, zorder=6,
                    edgecolors="white", lw=1.1, label=f"触发 Nelson 判异 ({len(alert_idxs)}点)")

    usl, lsl = cap1.get("usl"), cap1.get("lsl")
    if usl is not None:
        ax1.axhline(usl, color="#dc2626", lw=1.7, linestyle="-", label=f"规格限 USL/LSL (VOC)")
    if lsl is not None:
        ax1.axhline(lsl, color="#dc2626", lw=1.7, linestyle="-", label=None if usl is not None else f"规格下限 LSL={lsl}")

    ax1.axhline(p["UCL"], color="#059669", lw=1.5, linestyle="--", label=f"控制限 UCL/LCL ({p['UCL']:.4f}/{p['LCL']:.4f} · VOP)")
    ax1.axhline(p["LCL"], color="#059669", lw=1.5, linestyle="--")
    ax1.axhline(p["CL"], color="#64748b", lw=1.1, linestyle=":")

    if p1_cnt < len(xs):
        ax1.axvline(p1_cnt + 0.5, color="#d97706", lw=1.6, linestyle="-.")
        ax1.text(p1_cnt + 0.7, max(ys.max(), usl or ys.max()), "Phase II 监控区 ->",
                 color="#b45309", fontsize=9, fontweight="bold", va="top")

    if spc_res["phase2_alerts"]:
        fa = spc_res["phase2_alerts"][0]
        ax1.annotate(f"Phase II 首次预警: #{fa['label']}\n{fa['rules'][0]}",
                     xy=(fa["index"] + 1, fa["value"]),
                     xytext=(max(1, fa["index"] - 6), min(ys.min(), p["LCL"])),
                     arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
                     fontsize=8.5, fontweight="bold", color="#b91c1c",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#fee2e2", edgecolor="#fca5a5"))

    p1_tag = "受控" if spc_res["phase1_in_control"] else "未受控!"
    ax1.set_title(
        f"1. {p['name']}  |  Phase I({p1_cnt}组·{p1_tag}): Cp={cap1.get('Cp')}, Cpk={cap1.get('Cpk')}, Ppk={cap1.get('Ppk')}  |  "
        f"全周期 Ppk={cap_all.get('Ppk')}",
        fontsize=10.8, fontweight="bold", color="#0d5c63", pad=8
    )
    ax1.set_ylabel(f"{p['name']} ({unit})", fontsize=10)
    ax1.legend(loc="lower left", fontsize=8.1, ncol=2)
    ax1.grid(alpha=0.25)

    # 辅图 (R / S / MR)
    ax2.set_facecolor("#ffffff")
    s_xs = np.arange(2, len(p["values"]) + 1) if spc_res["chart_type"] == "i_mr" else xs
    ax2.plot(s_xs, s["values"], marker="s", color="#4338ca", lw=1.8, markersize=4.8, label=s["name"])
    ax2.axhline(s["UCL"], color="#dc2626", lw=1.4, linestyle="--", label=f"UCL={s['UCL']:.4f}")
    ax2.axhline(s["CL"], color="#059669", lw=1.2, linestyle=":", label=f"CL={s['CL']:.4f}")
    if s["LCL"] > 0:
        ax2.axhline(s["LCL"], color="#dc2626", lw=1.4, linestyle="--", label=f"LCL={s['LCL']:.4f}")
    if s["ooc_indices"]:
        oi = np.array(s["ooc_indices"])
        ax2.scatter(s_xs[oi], np.array(s["values"])[oi], color="#dc2626", s=72, zorder=6)
    ax2.set_xlabel("生产批次 / 子组顺序", fontsize=10)
    ax2.set_ylabel(f"{s['name']} ({unit})", fontsize=10)
    ax2.set_title(f"2. {s['name']} 辅图（组内离散度监控 · 出界点数={len(s['ooc_indices'])}）",
                  fontsize=10.8, fontweight="bold", color="#4338ca", pad=8)
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def plot_qc7_dashboard(
    pareto_res: dict,
    strat_df: pd.DataFrame,
    strat_res: dict,
    val_col: str,
    group_col: str,
    corr_df: Optional[pd.DataFrame],
    corr_res: Optional[dict],
    out_path: str,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    title_prefix: str = "",
) -> str:
    """绘制 4 联 QC 七大手法统计归因看板（柏拉图 + 层别箱线显著性 + 散布图含反推警戒线 + 直方图叠加密度）。"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6), dpi=160, facecolor="#f7f9f8")
    fig.suptitle(f"{title_prefix}QC 七大手法统计归因看板 · 8D-D4 数据铁证",
                 fontsize=15.5, fontweight="bold", color="#0d5c63", y=0.97)

    # 1. 柏拉图
    ax1 = axes[0, 0]
    ax1.set_facecolor("#ffffff")
    p_items = pareto_res["items"]
    names = [it["defect"] for it in p_items]
    cnts = [it["count"] for it in p_items]
    cums = [it["cum_pct"] for it in p_items]
    bars = ax1.bar(names, cnts, color=["#0d5c63" if it["is_vital_few"] else "#94a3b8" for it in p_items], width=0.55)
    ax1.set_ylim(0, max(cnts) * 1.25)
    ax1.set_ylabel("不良件数", color="#0d5c63")
    for b, c in zip(bars, cnts):
        ax1.text(b.get_x() + b.get_width() / 2, c + max(cnts) * 0.02, str(c), ha="center", fontsize=9, fontweight="bold")
    ax1_t = ax1.twinx()
    ax1_t.plot(names, cums, color="#dc2626", marker="o", lw=2.1)
    ax1_t.axhline(80, color="#d97706", linestyle="--", lw=1.2)
    ax1_t.set_ylim(0, 114)
    ax1_t.set_ylabel("累计占比 (%)", color="#dc2626")
    for i, pct in enumerate(cums):
        ax1_t.text(i, pct + 3.2, f"{pct:.0f}%", ha="center", fontsize=8.5, color="#dc2626", fontweight="bold")
    ax1.set_title(f"1. 柏拉图（80%关键少数：{', '.join(pareto_res['vital_few'])}）",
                  fontsize=11.2, fontweight="bold", color="#b45309", pad=8)

    # 2. 层别法箱线图（附 ANOVA p 值）
    ax2 = axes[0, 1]
    ax2.set_facecolor("#ffffff")
    g_names = [g["group"] for g in strat_res["groups"]]
    g_vals = [strat_df[strat_df[group_col].astype(str) == gn][val_col].dropna().values for gn in g_names]
    bp = ax2.boxplot(g_vals, tick_labels=g_names, patch_artist=True)
    for patch, gn in zip(bp["boxes"], g_names):
        patch.set_facecolor("#fecaca" if gn == strat_res["worst_group"] else "#d9eef0")
        patch.set_edgecolor("#dc2626" if gn == strat_res["worst_group"] else "#0d5c63")
    if lsl is not None:
        ax2.axhline(lsl, color="#dc2626", linestyle="--", lw=1.4, label=f"LSL={lsl}")
    if usl is not None:
        ax2.axhline(usl, color="#dc2626", linestyle="--", lw=1.4, label=f"USL={usl}")
    ax2.set_ylabel(val_col)
    ax2.set_title(f"2. 层别法对比（ANOVA p={strat_res['anova_p']:.2e} · 锁定：{strat_res['worst_group']}）",
                  fontsize=11.0, fontweight="bold", color="#0d5c63", pad=8)
    ax2.grid(axis="y", alpha=0.25)

    # 3. 散布图 + 物理警戒阈值反推
    ax3 = axes[1, 0]
    ax3.set_facecolor("#ffffff")
    if corr_df is not None and corr_res is not None:
        xc, yc = corr_res["x_col"], corr_res["y_col"]
        sub = corr_df[[xc, yc]].dropna().astype(float)
        ax3.scatter(sub[xc], sub[yc], color="#4338ca", alpha=0.72, s=34, edgecolors="white", lw=0.4)
        xl = np.linspace(sub[xc].min(), sub[xc].max(), 60)
        ax3.plot(xl, corr_res["slope"] * xl + corr_res["intercept"], color="#dc2626", lw=2.0, linestyle="--",
                 label=f"r = {corr_res['pearson_r']:.3f} (R²={corr_res['r_squared']:.3f})")
        if lsl is not None:
            ax3.axhline(lsl, color="#dc2626", linestyle=":", lw=1.3, label=f"LSL={lsl}")
        tr = corr_res.get("threshold_recommendation") or {}
        if "lsl_safe_alert_x" in tr:
            ax3.axvline(tr["lsl_safe_alert_x"], color="#d97706", linestyle="-.", lw=1.8,
                        label=f"建议报警阈值 {xc}={tr['lsl_safe_alert_x']}")
        ax3.set_xlabel(xc)
        ax3.set_ylabel(yc)
        ax3.set_title("3. 散布图回归与 D5 物理警戒阈值反推", fontsize=11.2, fontweight="bold", color="#4338ca", pad=8)
        ax3.legend(loc="best", fontsize=8.2)
        ax3.grid(alpha=0.25)
    else:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "未配置成对工艺变量（跳过散布图）", ha="center", va="center", fontsize=11, color="#64748b")

    # 4. 直方图 + KDE 密度曲线（双峰/偏态识别）
    ax4 = axes[1, 1]
    ax4.set_facecolor("#ffffff")
    all_v = strat_df[val_col].dropna().astype(float).values
    ax4.hist(all_v, bins=18, density=True, alpha=0.68, color="#0d5c63", edgecolor="white", label="实测分布直方图")
    xs_d = np.linspace(all_v.min(), all_v.max(), 200)
    if len(all_v) > 5 and np.std(all_v) > 0:
        kde = stats.gaussian_kde(all_v)
        ax4.plot(xs_d, kde(xs_d), color="#d97706", lw=2.2, label="KDE 核密度曲线（识别双峰/偏态）")
        ax4.plot(xs_d, stats.norm.pdf(xs_d, np.mean(all_v), np.std(all_v, ddof=1)),
                 color="#475569", lw=1.4, linestyle="--", label="理论正态拟合")
    if lsl is not None:
        ax4.axvline(lsl, color="#dc2626", linestyle="--", lw=1.6, label=f"LSL={lsl}")
    if usl is not None:
        ax4.axvline(usl, color="#dc2626", linestyle="--", lw=1.6, label=f"USL={usl}")
    ax4.set_xlabel(val_col)
    ax4.set_ylabel("概率密度")
    ax4.set_title("4. 直方图与分布形态体检（正态 vs 偏态/双峰）", fontsize=11.2, fontweight="bold", color="#059669", pad=8)
    ax4.legend(loc="best", fontsize=8.0)
    ax4.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def generate_closed_loop_html(
    case_title: str,
    case_subtitle: str,
    gate0_summary: dict,
    msa_before_gate: Optional[dict],
    msa_after_gate: Optional[dict],
    attr_msa: Optional[dict],
    spc_res: dict,
    qc7_pareto: Optional[dict],
    qc7_strat: Optional[dict],
    qc7_corr: Optional[dict],
    fmea_rev: Optional[dict],
    ppap_res: Optional[dict],
    charts: Dict[str, str],
    out_path: str,
) -> str:
    """生成 v2.0 端到端闭环 HTML 质量分析报告（Gate 0 -> MSA -> SPC -> QC7 -> FMEA(AP) -> PPAP）。"""
    cap1 = spc_res.get("capability_phase1") or {}
    cap_all = spc_res.get("capability_overall") or {}
    norm1 = cap1.get("normality") or {}

    def _badge(status: str) -> str:
        s_up = str(status).upper()
        if any(k in s_up for k in ("PASS", "FULL", "绿灯", "合格")):
            return f'<span class="tag ok">{status}</span>'
        if any(k in s_up for k in ("CONDITIONAL", "INTERIM", "黄灯", "有条件")):
            return f'<span class="tag warn">{status}</span>'
        return f'<span class="tag bad">{status}</span>'

    audit_html = "".join(
        f"<li><b>[{it['level']}] {it['category']}</b>（{it['count']}条）：{it['message']}</li>"
        for it in gate0_summary.get("audit_items", [])
    )

    msa_section = ""
    if msa_before_gate and msa_after_gate:
        mb = msa_before_gate["primary_anova"]
        ma = msa_after_gate["primary_anova"]
        msa_section = f"""
        <h2>二、Gate 1 · MSA 测量系统双引擎验证（ANOVA 对标 Minitab）</h2>
        <div class="box">
          <b>整改前（拦截）：</b>%StudyVar(GR&amp;R) = <b class="bad">{mb['pct_study_var_GRR']}%</b>，%Tolerance = <b>{mb['pct_tolerance_GRR']}%</b>，ndc = <b>{mb['ndc']}</b>，交互项合并 = {mb['anova_table']['interaction_pooled']}（p={mb['anova_table']['Operator_x_Part']['p']}），主导误差：<b>{mb['dominant_source']}</b>。<br>
          <b>整改后（放行）：</b>%StudyVar(GR&amp;R) = <b class="ok">{ma['pct_study_var_GRR']}%</b>，%Tolerance = <b>{ma['pct_tolerance_GRR']}%</b>，ndc = <b>{ma['ndc']}</b> → {_badge(ma['verdict'])}
        </div>
        {f'<img src="{charts["msa"]}" alt="MSA 对比报告">' if charts.get("msa") else ""}
        """
    elif attr_msa:
        msa_section = f"""
        <h2>二、Gate 1 · 计数型 MSA 属性一致性分析（Kappa）</h2>
        <div class="box">
          员间 Fleiss' Kappa = <b>{attr_msa['fleiss_kappa']}</b>，对标标准答案综合 Kappa = <b>{attr_msa.get('overall_kappa_vs_standard')}</b>，
          <b>漏判率（Miss Rate）= {attr_msa.get('overall_miss_rate_pct')}%</b>，<b>误判率 = {attr_msa.get('overall_false_alarm_pct')}%</b> → {_badge(attr_msa['verdict'])}
        </div>
        """

    nonnormal_html = ""
    if cap1.get("nonnormal_clements"):
        clm = cap1["nonnormal_clements"]
        bc = cap1.get("nonnormal_boxcox")
        bc_txt = f" | Box-Cox (λ={bc['lambda']}): Ppk={bc['Ppk_boxcox']} (变换后正态={bc['transformed_is_normal']})" if bc else ""
        nonnormal_html = f"<br><b>非正态双兜底：</b>Clements 非参数 Ppk = <b>{clm['Ppk_nonnormal']}</b>{bc_txt}"

    qc7_html = ""
    if qc7_pareto and qc7_strat:
        corr_txt = ""
        if qc7_corr:
            tr = qc7_corr.get("threshold_recommendation") or {}
            rule_txt = tr.get("lsl_rule") or tr.get("usl_rule") or ""
            corr_txt = f"<br><b>散布图回归：</b>{qc7_corr['summary']}。{f'<br><b>D5 物理警戒线反推：</b>{rule_txt}' if rule_txt else ''}"
        qc7_html = f"""
        <h2>四、Gate 3 · QC 七大手法统计归因与警戒阈值反推（8D-D4/D5）</h2>
        <div class="box">
          <b>柏拉图 80% 关键少数：</b>{', '.join(qc7_pareto['vital_few'])}（头号缺陷 {qc7_pareto['top_defect']} 占 <b>{qc7_pareto['top_defect_pct']}%</b>）。<br>
          <b>层别法显著性检验：</b>{qc7_strat['conclusion']}{corr_txt}
        </div>
        {f'<img src="{charts["qc7"]}" alt="QC7 归因看板">' if charts.get("qc7") else ""}
        """

    fmea_ppap_html = ""
    if fmea_rev or ppap_res:
        f_block = ""
        if fmea_rev:
            f_block = f"""
            <div class="box" style="margin-bottom:12px;">
              <b>AIAG-VDA 新版 PFMEA 闭环回写校验：</b>{fmea_rev['summary']}<br>
              风险降级：AP <b>{fmea_rev['ap_transition']}</b>（旧版 RPN：{fmea_rev['rpn_transition']}） · 校验状态：{_badge('PASS' if fmea_rev['valid'] else 'REJECT')}
            </div>"""
        p_block = ""
        if ppap_res:
            rows = "".join(
                f"<tr><td>{c['item']}</td><td>{_badge(c['status'])}</td><td>{c['detail']}</td></tr>"
                for c in ppap_res["checks"]
            )
            p_block = f"""
            <div class="box"><b>PPAP 等级 {ppap_res['submission_level']} 综合评审结论：</b>{_badge(ppap_res['decision'])}</div>
            <table><thead><tr><th>PPAP 黄金 6 件套审查项</th><th>状态</th><th>证据摘要</th></tr></thead><tbody>{rows}</tbody></table>
            """
        fmea_ppap_html = f"<h2>五、Gate 4 · 8D-D7 回写 PFMEA（AP 引擎）与 PPAP 准入评审</h2>{f_block}{p_block}"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{case_title} · 质量闭环分析报告</title>
<style>
  body {{ font-family:"Microsoft YaHei","Noto Sans SC",sans-serif; background:#f4f6f5; color:#1e293b; margin:0; padding:24px; }}
  .wrap {{ max-width:1100px; margin:0 auto; background:#fff; border-radius:14px; padding:28px 34px; box-shadow:0 4px 20px rgba(0,0,0,.06); }}
  h1 {{ color:#0d5c63; font-size:22px; margin:0 0 6px; }}
  .sub {{ color:#64748b; font-size:13.5px; margin-bottom:20px; border-bottom:2px solid #0d5c63; padding-bottom:12px; }}
  h2 {{ color:#0d5c63; font-size:16.5px; margin:24px 0 10px; border-left:4px solid #0d5c63; padding-left:10px; }}
  .box {{ background:#f8fafc; border-left:4px solid #0d5c63; padding:12px 16px; border-radius:0 8px 8px 0; font-size:13.5px; line-height:1.68; }}
  img {{ width:100%; border-radius:8px; border:1px solid #e2e8f0; margin:12px 0 14px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
  th, td {{ border:1px solid #e2e8f0; padding:8px 10px; text-align:left; }}
  th {{ background:#0d5c63; color:#fff; }}
  .tag {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:11.5px; font-weight:700; }}
  .tag.ok {{ background:#d1fae5; color:#065f46; }}
  .tag.warn {{ background:#fef3c7; color:#92400e; }}
  .tag.bad {{ background:#fee2e2; color:#991b1b; }}
  .ok {{ color:#059669; }} .bad {{ color:#dc2626; }}
  ul {{ margin:6px 0 0 18px; padding:0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{case_title}</h1>
  <div class="sub">{case_subtitle} ｜ 由 <b>qmkit v2.0</b> 质量工程闭环引擎自动生成</div>

  <h2>一、Gate 0 · 原始数据清洗与合规审计</h2>
  <div class="box">
    原始记录 <b>{gate0_summary['raw_rows']}</b> 条 → 合规放行 <b>{gate0_summary['clean_rows']}</b> 条（保留率 {gate0_summary['retention_rate_pct']}%），隔离脏数据 <b>{gate0_summary['quarantined_rows']}</b> 条 · 状态：{_badge('PASS' if gate0_summary['passed'] else 'BLOCK')}
    <ul>{audit_html}</ul>
  </div>

  {msa_section}

  <h2>三、Gate 2 · SPC 过程能力与 8 条 Nelson 判异监控（{spc_res['chart_type'].upper()}）</h2>
  <div class="box">
    <b>正态性门控（Phase I）：</b>{norm1.get('note', 'N/A')}{nonnormal_html}<br>
    <b>Phase I 基准（前 {spc_res['phase1_count']} 组）：</b>受控状态 = <b>{'全部受控' if spc_res['phase1_in_control'] else '存在失控点!'}</b>，
    Cp = <b>{cap1.get('Cp')}</b>，Cpk = <b>{cap1.get('Cpk')}</b>，Ppk = <b>{cap1.get('Ppk')}</b>，预期短期不良率 = <b>{cap1.get('ppm_within')} PPM</b>。<br>
    <b>全周期监控：</b>共触发 Nelson 判异 <b>{len(spc_res['all_alerts'])}</b> 点（其中 Phase II 监控区报警 <b>{len(spc_res['phase2_alerts'])}</b> 点），全周期 Ppk = <b>{cap_all.get('Ppk')}</b>，实测超规格 <b>{cap_all.get('ooc_spec_count')}</b> 件。<br>
    <b>工程诊断：</b>{cap1.get('diagnosis') or cap_all.get('diagnosis')}
  </div>
  {f'<img src="{charts["spc"]}" alt="SPC 控制图">' if charts.get("spc") else ""}

  {qc7_html}
  {fmea_ppap_html}
</div>
</body>
</html>"""

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
