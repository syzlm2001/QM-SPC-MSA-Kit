"""
tests/test_aql_and_qms_sql.py
GB/T 2828.1-2012 (ISO 2859-1) AQL 抽样检验 + SQLite QMS 分析型 SQL 单元测试
"""

import os
import pytest
from scipy import stats

from qmkit import aql, qms_db


def test_gbt2828_code_letter_table1():
    """验证 GB/T 2828.1-2012 表 1 批量-检验水平-字码检索精度。"""
    assert aql.get_sample_code_letter(100, "II") == "F"
    assert aql.get_sample_code_letter(1000, "II") == "J"
    assert aql.get_sample_code_letter(1000, "I") == "G"
    assert aql.get_sample_code_letter(1000, "III") == "K"
    assert aql.get_sample_code_letter(3000, "II") == "K"
    assert aql.get_sample_code_letter(5000, "S-4") == "G"
    with pytest.raises(ValueError):
        aql.get_sample_code_letter(1, "II")


def test_gbt2828_normal_tightened_reduced_tables_and_arrows():
    """验证表 2-A(正常)、2-B(加严)、2-C(放宽) 精确查表、上下箭头与 100% 全检截断。"""
    # 1) N=1000, Level II -> 字码 J (n=80), AQL=0.65: 正常 Ac=1/Re=2
    p_norm = aql.get_sampling_plan(1000, aql=0.65, level="II", severity="normal")
    assert (p_norm.initial_code_letter, p_norm.effective_code_letter) == ("J", "J")
    assert (p_norm.sample_size, p_norm.ac, p_norm.re) == (80, 1, 2)

    # 2) N=1000, AQL=0.65 加严检验 -> 字码 J(d=17) 遇向下箭头 -> 字码 K(n=125), Ac=1/Re=2
    p_tight = aql.get_sampling_plan(1000, aql=0.65, level="II", severity="tightened")
    assert p_tight.effective_code_letter == "K"
    assert (p_tight.sample_size, p_tight.ac, p_tight.re) == (125, 1, 2)
    assert p_tight.arrow_followed == "DOWN"

    # 3) N=1000, AQL=1.0 正常 (J: n=80, 2/3) vs 加严 (J: n=80, 1/2) vs 放宽 (J: n=32, 1/2)
    pn10 = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="normal")
    pt10 = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="tightened")
    pr10 = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="reduced")
    assert (pn10.sample_size, pn10.ac, pn10.re) == (80, 2, 3)
    assert (pt10.sample_size, pt10.ac, pt10.re) == (80, 1, 2)
    assert (pr10.sample_size, pr10.ac, pr10.re) == (32, 1, 2)

    # 4) 箭头向上与箭头向下核验 (AQL=1.0): F(n=20) 向上 -> E(n=13, 0/1); G(n=32) 向下 -> H(n=50, 1/2)
    pf = aql.get_sampling_plan(120, aql=1.0, level="II", severity="normal")
    pg = aql.get_sampling_plan(200, aql=1.0, level="II", severity="normal")
    assert (pf.initial_code_letter, pf.effective_code_letter, pf.sample_size, pf.ac, pf.arrow_followed) == ("F", "E", 13, 0, "UP")
    assert (pg.initial_code_letter, pg.effective_code_letter, pg.sample_size, pg.ac, pg.arrow_followed) == ("G", "H", 50, 1, "DOWN")

    # 5) GB/T 2828.1 第 11.1 条：小批量 N=10, AQL=0.65 -> 需 n=20 >= 10 -> 自动 100% 全检 (n=10)
    p_small = aql.get_sampling_plan(10, aql=0.65, level="II", severity="normal")
    assert p_small.is_100pct_inspection is True
    assert p_small.sample_size == 10
    assert (p_small.ac, p_small.re) == (0, 1)


def test_gbt2828_oc_curve_and_risks():
    """验证 OC 曲线单调性、放宽>=正常>加严接收概率关系与 LQ(Pa=10%) 精度。"""
    pn = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="normal")
    pt = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="tightened")
    pr = aql.get_sampling_plan(1000, aql=1.0, level="II", severity="reduced")

    # 在 AQL=1.0% 处：放宽接收概率 >= 正常 > 加严
    pa_r = 100.0 - pr.producer_risk_alpha_pct
    pa_n = 100.0 - pn.producer_risk_alpha_pct
    pa_t = 100.0 - pt.producer_risk_alpha_pct
    assert pa_r >= pa_n > pa_t

    # LQ10 处精确满足二项分布 Pa ≈ 0.10
    pa_at_lq = float(stats.binom.cdf(pn.ac, pn.sample_size, pn.lq_10pct_defect_rate_pct / 100.0))
    assert abs(pa_at_lq - 0.10) < 1e-4

    oc = aql.calc_oc_curve(pn)
    assert oc["acceptance_prob_pct"][0] == 100.0
    assert oc["acceptance_prob_pct"][-1] < oc["acceptance_prob_pct"][0]


def test_gbt2828_switching_rules_state_machine():
    """验证正常->加严、加严->正常、加严->暂停检验(STOP_SHIPMENT) 以及正常->放宽->正常状态转移。"""
    # 1) 正常 -> 加严（5批内2拒） -> 连续5批接收恢复正常
    seq1 = [True, False, True, False, True, True, True, True, True]
    res1 = aql.evaluate_switching_rules(seq1, initial_severity="normal")
    assert res1["transitions"][0]["severity_after"] == "tightened"
    assert res1["final_severity"] == "normal"
    assert res1["discontinued"] is False

    # 2) 加严下累计 5 批拒收 -> 触发暂停检验 STOP_SHIPMENT
    seq2 = [False, False, True, False, False, True, False]
    res2 = aql.evaluate_switching_rules(seq2, initial_severity="tightened")
    assert res2["discontinued"] is True
    assert res2["final_severity"] == "discontinued"

    # 3) 连续 10 批接收 -> 放宽；第 11 批拒收 -> 立即恢复正常
    seq3 = [True] * 10 + [False]
    res3 = aql.evaluate_switching_rules(seq3, initial_severity="normal", reduced_threshold=10)
    assert res3["transitions"][0]["severity_after"] == "reduced"
    assert res3["final_severity"] == "normal"


def test_qms_sqlite_analytical_sql_and_report(tmp_path):
    """端到端测试 SQLite QMS 4 表模型、AQL 自动入库判定、4 组分析型 SQL 及看板报告输出。"""
    db = qms_db.QMSDatabase(":memory:")
    qms_db.seed_demo_qms_data(db)

    # 1) 供应商综合计分卡（PPM 降序排名）
    scorecard = db.query_supplier_scorecard()
    assert len(scorecard) == 4
    assert int(scorecard["total_lots"].sum()) == 28
    # SUP-04 应排 PPM 最高风险第 1 名
    assert scorecard.iloc[0]["supplier_id"] == "SUP-04"
    assert scorecard.iloc[0]["ppm_risk_rank"] == 1
    assert scorecard.iloc[0]["rejected_lots"] >= 3

    # 2) 月度 PPM 聚合（CTE + RANK OVER）
    monthly = db.query_supplier_monthly_ppm()
    assert set(monthly["ym"].unique()) == {"2026-02", "2026-03", "2026-04"}

    # 3) 窗口函数 Cpk 连续退化与 <1.33 预警（应精准捕获 SUP-02 连续 3 批退化及 SUP-04 跌破 1.33）
    cpk_alerts = db.query_cpk_degradation_alerts(cpk_threshold=1.33)
    assert "SUP-02" in set(cpk_alerts["supplier_id"])
    assert "SUP-04" in set(cpk_alerts["supplier_id"])
    assert "CONSECUTIVE_3LOT_DEGRADATION" in set(cpk_alerts["alert_type"])
    assert "CRITICAL_BELOW_TARGET_AND_DROPPING" in set(cpk_alerts["alert_type"])

    # 4) 滑动 5 批窗口 AQL 加严切换审计（精准捕获 SUP-04 触发加严）
    aql_audit = db.query_aql_switching_audit()
    assert len(aql_audit) >= 1
    assert "SUP-04" in set(aql_audit["supplier_id"])
    assert "TRIGGER_TIGHTENED_INSPECTION" in set(aql_audit["switching_action"])

    # 5) 多表 LEFT JOIN：超期 8D + Interim PPAP 综合高风险看板
    risk = db.query_overdue_8d_and_ppap_risk(as_of_date="2026-04-30")
    sup4_row = risk[risk["supplier_id"] == "SUP-04"].iloc[0]
    assert sup4_row["composite_risk"] == "HIGH"
    assert sup4_row["overdue_days"] == 20  # 2026-04-30 - 2026-04-10 = 20 天超期
    assert sup4_row["latest_ppap_decision"] == "INTERIM"

    # 6) 看板图与独立 HTML 报告生成
    png_path = os.path.join(tmp_path, "qms_dash.png")
    html_path = os.path.join(tmp_path, "qms_report.html")
    qms_db.plot_qms_aql_dashboard(db, png_path)
    qms_db.generate_qms_html_report(db, "qms_dash.png", html_path, as_of_date="2026-04-30")
    assert os.path.exists(png_path) and os.path.getsize(png_path) > 10_000
    assert os.path.exists(html_path) and os.path.getsize(html_path) > 2_000
    db.close()
