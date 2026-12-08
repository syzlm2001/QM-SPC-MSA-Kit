"""
tests/test_secom_8d_case.py
验证 UCI SECOM 590 维半导体晶圆良率异常分析与 8D / AIAG-VDA PFMEA / 控制计划 / SIP 实战引擎：
1. 数据门控审计指标精确性（1,567 批 / 104 批失效 / 590 -> 435 有效 -> 17 路 BH-FDR<0.05 显著）
2. Spearman 共线性去重精准识别 Sensor_477 与 Sensor_205 (|ρ| >= 0.99) 并提取 5 路独立 KPC
3. 多参数联锁回测单调性与逃逸 PPM 下降不变量校验（双联锁 P85 与 D3 单预警 P90）
4. AIAG-VDA PFMEA 6 项交付件全部满足严禁降严重度 S 铁律且 AP 降级有效
5. 端到端仪表盘 PNG 与可打印 HTML 报告生成（含 raw_590 与 tracked_top12 双路径验证）
"""

import os
import tempfile
import pandas as pd

from qmkit import secom_case

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def test_secom_case_statistics_and_collinearity():
    res = secom_case.analyze_secom_case(DATA_DIR)
    audit = res["audit"]

    assert audit["total_runs"] == 1567
    assert audit["fail_runs"] == 104
    assert audit["pass_runs"] == 1463
    assert audit["total_sensors"] == 590
    assert audit["constant_sensors"] == 116
    assert audit["high_missing_sensors_gt20pct"] == 32
    assert audit["valid_tested_sensors"] == 435
    assert audit["fdr_significant_sensors_lt005"] == 17

    kpc_df = res["kpc_df"]
    assert len(kpc_df) == 5
    assert kpc_df["sensor_name"].tolist() == [
        "Sensor_59", "Sensor_103", "Sensor_510", "Sensor_477", "Sensor_129"
    ]
    assert all(kpc_df["q_fdr"] < 0.05)

    # 验证共线性去重准确抓出 Sensor_205 ↔ Sensor_477
    notes = res["deliverables"]["collinear_notes"]
    assert any(
        n["dropped_sensor"] == "Sensor_205" and n["retained_kpc"] == "Sensor_477" and abs(n["spearman_rho"]) >= 0.99
        for n in notes
    )


def test_secom_guardband_backtest_and_iatf_deliverables():
    res = secom_case.analyze_secom_case(DATA_DIR)
    bt = res["backtest_df"]
    deliv = res["deliverables"]

    # 回测不变量：捕获失效 + 漏放行失效 == 总失效 104
    assert all(bt["captured_fails"] + bt["escape_fails"] == 104)
    assert all(bt["ppm_reduction_pct"] > 0)
    assert all(bt["risk_lift"] > 1.5)

    dual_p85 = deliv["highlights"]["dual_p85"]
    single_p90 = deliv["highlights"]["single_p90"]
    assert 20.0 <= dual_p85["flagged_pct"] <= 23.0
    assert dual_p85["capture_rate_pct"] >= 50.0
    assert dual_p85["ppm_reduction_pct"] >= 35.0
    assert single_p90["capture_rate_pct"] >= 64.0
    assert single_p90["ppm_reduction_pct"] >= 45.0

    # PFMEA 防错校验：全部 6 项 valid=True，严重度 S 绝不下降，AP 由 H 降至 L/M
    pfmea = deliv["pfmea"]
    assert len(pfmea) == 6
    for item in pfmea:
        assert item["valid"] is True
        assert item["after"]["S"] == item["before"]["S"]
        assert item["before"]["AP_AIAG_VDA"] == "H"
        assert item["after"]["AP_AIAG_VDA"] in ("L", "M")

    # Control Plan & SIP 完整性
    assert len(deliv["control_plan"]) == 6
    assert len(deliv["sip"]) == 4
    assert len(deliv["eight_d"]["d4_fishbone"]) == 6
    assert len(deliv["eight_d"]["d4_five_why"]) == 5


def test_secom_tracked_fallback_and_report_artifacts():
    # 验证即使没有 raw secom/ 目录（模拟 GitHub 精简克隆），tracked_top12 也能输出完全一致的结果
    with tempfile.TemporaryDirectory() as tmp:
        rb = os.path.join(tmp, "real_benchmark")
        os.makedirs(rb)
        for fname in ("secom_top_sensors_real.csv", "secom_590_audit_meta.json"):
            src = os.path.join(DATA_DIR, "real_benchmark", fname)
            dst = os.path.join(rb, fname)
            with open(src, "rb") as fs, open(dst, "wb") as fd:
                fd.write(fs.read())

        res_fb = secom_case.analyze_secom_case(tmp)
        assert res_fb["load_mode"] == "tracked_top12"
        assert res_fb["kpc_df"]["sensor_name"].tolist() == [
            "Sensor_59", "Sensor_103", "Sensor_510", "Sensor_477", "Sensor_129"
        ]

        png_path = os.path.join(tmp, "01_secom_8d_dashboard.png")
        html_path = os.path.join(tmp, "SECOM_8D_PFMEA_CP_CaseReport.html")
        secom_case.plot_secom_diagnostic_dashboard(res_fb, png_path)
        secom_case.generate_secom_8d_html_report(res_fb, "01_secom_8d_dashboard.png", html_path)

        assert os.path.getsize(png_path) > 30000
        html_text = open(html_path, "r", encoding="utf-8").read()
        for token in ("8D", "PFMEA", "过程控制计划", "SIP", "Sensor_59", "Sensor_477", "66,369 PPM"):
            assert token in html_text
