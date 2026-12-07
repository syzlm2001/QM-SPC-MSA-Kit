"""
tests/test_closed_loop.py
阶段 4 闭环引擎单元测试（QC7 统计归因 + AIAG-VDA FMEA AP 防错 + PPAP 准入评审 + HTML 报告）：
1. 验证柏拉图 80% 关键少数自动识别
2. 验证层别法 ANOVA / Kruskal-Wallis 统计显著性 p 值锁定最差机台
3. 验证散布图强负相关拟合 + 物理工艺警戒阈值自动反推（D5 报警温度）
4. 验证 AIAG-VDA FMEA AP 查表精准解决“RPN 乘积悖论” + 严禁全检降 S / 降 O 的红线防错校验
5. 验证 PPAP 等级 3 准入评审三大分支：完全批准 / 临时批准 / 拒收（一票否决）
"""

import pytest
import numpy as np
import pandas as pd
from qmkit import qc7, fmea_ppap, msa, spc, benchmarks, data_gate, report


def test_qc7_pareto_stratification_and_threshold():
    # 1) 柏拉图
    defect_df = pd.DataFrame({
        "Defect": ["孔径偏小", "飞边毛刺", "缩水", "划伤"],
        "Qty": [68, 18, 9, 5],
    })
    p_res = qc7.pareto_analysis(defect_df, defect_col="Defect", count_col="Qty")
    assert p_res["top_defect"] == "孔径偏小"
    assert p_res["top_defect_pct"] == 68.0
    assert p_res["vital_few"] == ["孔径偏小", "飞边毛刺"]

    # 2) 层别法 + ANOVA 显著性
    rng = np.random.default_rng(11)
    strat_df = pd.DataFrame({
        "Machine": ["1#机"] * 30 + ["2#机"] * 30 + ["3#机夜班"] * 30,
        "Diameter": np.concatenate([
            rng.normal(10.00, 0.008, 30),
            rng.normal(10.00, 0.008, 30),
            rng.normal(9.94, 0.008, 30),
        ]),
    })
    s_res = qc7.stratification_analysis(strat_df, val_col="Diameter", group_col="Machine", usl=10.05, lsl=9.95)
    assert s_res["significant"] is True
    assert s_res["anova_p"] < 1e-10
    assert s_res["worst_group"] == "3#机夜班"

    # 3) 散布图回归 + D5 警戒温度反推
    temps = np.linspace(60, 80, 50)
    diams = 10.00 - 0.004 * (temps - 62.0) + rng.normal(0, 0.003, 50)
    corr_df = pd.DataFrame({"MoldTemp_C": temps, "Diameter_mm": diams})
    c_res = qc7.correlation_threshold_analysis(
        corr_df, x_col="MoldTemp_C", y_col="Diameter_mm", lsl=9.95, sigma_within=0.007, safety_margin_sigma=3.0
    )
    assert c_res["pearson_r"] < -0.95
    # 理论值：9.95 + 3*0.007 = 9.971 -> 10.00 - 0.004*(T-62) = 9.971 -> T ≈ 69.25℃
    alert_t = c_res["threshold_recommendation"]["lsl_safe_alert_x"]
    assert 67.5 < alert_t < 71.0


def test_aiag_vda_fmea_ap_and_poka_yoke_validation():
    # 1) 经典 RPN 悖论验证：安全隐患 (S=9, O=2, D=2, RPN=36) AP=M > 轻微划痕 (S=3, O=4, D=4, RPN=48) AP=L!
    assert fmea_ppap.calc_action_priority(9, 2, 2) == "M"
    assert fmea_ppap.calc_action_priority(3, 4, 4) == "L"

    # 2) 外壳孔径 PFMEA 整改前 (S=8, O=6, D=7 -> AP=H) -> 整改后 (S=8, O=2, D=3 -> AP=L)
    before = fmea_ppap.FMEAItem("PF-01", "注塑", "孔径<9.95", "装配卡滞", "水路结垢模温高", s=8, o=6, d=7)
    after_ok = fmea_ppap.FMEAItem("PF-01", "注塑", "孔径<9.95", "装配卡滞", "水路结垢模温高", s=8, o=2, d=3)
    assert before.ap == "H"
    assert after_ok.ap == "L"

    rev_ok = fmea_ppap.validate_fmea_revision(before, after_ok, change_type="process_prevention")
    assert rev_ok["valid"] is True
    assert rev_ok["ap_transition"] == "H -> L"

    # 3) 红线拦截测试：供应商仅加 100% 全检，却偷偷把严重度 S 从 8 改到 3 且改低 O -> 必须拦截！
    after_cheat = fmea_ppap.FMEAItem("PF-01", "注塑", "孔径<9.95", "装配卡滞", "水路结垢模温高", s=3, o=2, d=3)
    rev_bad = fmea_ppap.validate_fmea_revision(before, after_cheat, change_type="detection_only")
    assert rev_bad["valid"] is False
    assert len(rev_bad["violations"]) == 2
    assert any("严禁在未更改产品设计" in v for v in rev_bad["violations"])


def test_ppap_gate_full_interim_and_rejected_branches(tmp_path):
    # 构造绿灯 MSA + 受控高 Ppk SPC + 全 AP=L PFMEA -> 必须判 FULL_APPROVAL
    good_msa = {"gate_passed": True, "primary_anova": {"pct_study_var_GRR": 5.2, "ndc": 22}}
    good_spc = {"phase1_in_control": True, "capability_phase1": {"Ppk": 1.85}}
    low_fmea = [fmea_ppap.FMEAItem("PF-01", "注塑", "孔径小", "卡滞", "模温高", s=8, o=2, d=3)]

    r_full = fmea_ppap.evaluate_ppap_gate(good_msa, good_spc, low_fmea)
    assert r_full["decision_code"] == "FULL_APPROVAL"

    # 仅材料耐久试验未完 -> INTERIM 临时批准
    r_interim = fmea_ppap.evaluate_ppap_gate(good_msa, good_spc, low_fmea, material_perf_passed=False)
    assert r_interim["decision_code"] == "INTERIM"

    # 残留 AP=H 未关闭项 -> 一票否决 REJECTED!
    high_fmea = [fmea_ppap.FMEAItem("PF-01", "注塑", "孔径小", "卡滞", "模温高", s=8, o=6, d=7)]
    r_rej = fmea_ppap.evaluate_ppap_gate(good_msa, good_spc, high_fmea)
    assert r_rej["decision_code"] == "REJECTED"

    # 真实集成回归测试：传入真实 run_msa_gate(AIAG 90点, %GR&R=27.86% 黄灯区) -> 必须命中 CONDITIONAL + INTERIM！
    real_yellow_msa = msa.run_msa_gate(benchmarks.load_aiag_msa_4th_benchmark(), tolerance=6.0)
    r_yellow = fmea_ppap.evaluate_ppap_gate(real_yellow_msa, good_spc, low_fmea)
    assert r_yellow["decision_code"] == "INTERIM"
    assert r_yellow["checks"][0]["status"] == "CONDITIONAL"
    assert "27.86%" in r_yellow["checks"][0]["detail"]

    # 验证 HTML 报告生成无报错
    df = benchmarks.load_montgomery_piston_rings()
    g0 = data_gate.run_data_gate(df, value_col="Diameter_mm", usl=74.05, lsl=73.95)
    spc_r = spc.run_spc_analysis(g0.clean_df, val_col="Diameter_mm", subgroup_col="Subgroup", usl=74.05, lsl=73.95, enabled_rules=(1,))
    html_file = tmp_path / "test_report.html"
    report.generate_closed_loop_html(
        case_title="测试闭环报告", case_subtitle="单测验证",
        gate0_summary=g0.to_summary_dict(), msa_before_gate=None, msa_after_gate=None, attr_msa=None,
        spc_res=spc_r, qc7_pareto=None, qc7_strat=None, qc7_corr=None,
        fmea_rev=None, ppap_res=r_full, charts={}, out_path=str(html_file),
    )
    assert html_file.exists() and "测试闭环报告" in html_file.read_text(encoding="utf-8")


def test_uci_secom_real_dataset_pipeline():
    """真实公开数据集集成测试：UCI SECOM 半导体晶圆制造产线 1,567 批次 Sensor_477。"""
    import os
    secom_csv = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "real_benchmark", "secom_sensor477_real.csv"
    )
    assert os.path.exists(secom_csv)
    raw = data_gate.load_tabular_file(secom_csv)
    assert len(raw) == 1567

    g0 = data_gate.run_data_gate(raw, value_col="Sensor_477", usl=12.0, lsl=1.5, physical_bounds=(0.0, 100.0), order_col="RunID")
    assert g0.passed is True
    assert g0.quarantined_rows == 10  # 6 条真实 NaN + 4 条 >100 传感器毛刺

    s_res = qc7.stratification_analysis(g0.clean_df, val_col="Sensor_477", group_col="YieldStatus", usl=12.0)
    assert s_res["significant"] is True
    assert s_res["kruskal_p"] < 1e-4

    spc_r = spc.run_spc_analysis(g0.clean_df.iloc[:150], val_col="Sensor_477", usl=12.0, lsl=1.5, phase1_end=80)
    cap = spc_r["capability_phase1"]
    assert cap["normality"]["is_normal"] is False
    assert cap["nonnormal_clements"] is not None
    assert cap["nonnormal_boxcox"]["transformed_is_normal"] is True
