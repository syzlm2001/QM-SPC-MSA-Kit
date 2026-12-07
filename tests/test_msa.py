"""
tests/test_msa.py
阶段 2 权威对标单元测试：
1. 用 AIAG MSA 第 4 版官方 90 点经典算例，精确验证均值-极差法（EV/AV/GRR/PV/TV/%GR&R/ndc）
2. 用同一 AIAG 官方 90 点算例，精确验证双因素 ANOVA（含交互项 p 值 ≈ 0.93 自动合并进残差池，完全对标 Minitab！）
3. 验证存在显著 Operator×Part 交互作用（p < 0.05）时，ANOVA 自动保留 Full Model 并量化交互变差
4. 验证计数型 MSA（通止规 / 外观目检）的 Within / Between / Fleiss' Kappa / Cohen's Kappa / 漏判率与误判率
"""

import pytest
import numpy as np
import pandas as pd
from qmkit import benchmarks, msa


def test_aiag_4th_average_range_exact_benchmark():
    """
    对标 AIAG MSA 第 4 版官方手册标准算例（pp. 103-118, Tolerance=6.0）：
      R_bar_bar = 0.34167, X_diff = 0.44467 (A=0.19033, B=0.06833, C=-0.25433)
      EV  = 0.20186, AV = 0.22967, GRR = 0.30577
      PV  = 1.10460, TV = 1.14613
      %GR&R (Study Var) = 26.68%, %Tolerance (6*GRR/6.0) = 30.58%, ndc = 5
    """
    df = benchmarks.load_aiag_msa_4th_benchmark()
    res = msa.msa_average_range(df, tolerance=6.0)

    assert res.ev == pytest.approx(0.20186, abs=1e-4)
    assert res.av == pytest.approx(0.22967, abs=1e-4)
    assert res.grr == pytest.approx(0.30577, abs=1e-4)
    assert res.pv == pytest.approx(1.10460, abs=1e-4)
    assert res.tv == pytest.approx(1.14613, abs=1e-4)
    assert res.pct_study_var_grr == pytest.approx(26.68, abs=0.05)
    assert res.pct_tolerance_grr == pytest.approx(30.58, abs=0.05)
    assert res.ndc == 5


def test_aiag_4th_anova_matches_minitab():
    """
    对标 Minitab 在 AIAG MSA 第 4 版 90 点算例上的双因素 ANOVA 官方输出：
      - SS_Part = 88.3619, SS_Op = 3.1673, SS_Inter = 0.3590 (p = 0.9741 > 0.25 -> 自动合并为 Reduced Model!)
      - MS_Pool = 0.039973
      - 标准差：EV = 0.19993, AV = 0.22684, GRR = 0.30237, PV = 1.04233, TV = 1.08530
      - %StudyVar(GRR) = 27.86%, %Contribution(GRR) = 7.76%, %Tolerance = 30.24%, ndc = 4
    """
    df = benchmarks.load_aiag_msa_4th_benchmark()
    res = msa.msa_anova(df, tolerance=6.0, alpha_to_remove=0.25)

    assert res.anova_table["interaction_pooled"] is True
    assert res.anova_table["Part"]["SS"] == pytest.approx(88.3619, abs=1e-3)
    assert res.anova_table["Operator"]["SS"] == pytest.approx(3.1673, abs=1e-3)
    assert res.anova_table["Operator_x_Part"]["p"] == pytest.approx(0.9741, abs=1e-3)
    assert res.inter_sd == 0.0

    assert res.ev == pytest.approx(0.19993, abs=1e-4)
    assert res.av == pytest.approx(0.22684, abs=1e-4)
    assert res.grr == pytest.approx(0.30237, abs=1e-4)
    assert res.pv == pytest.approx(1.04233, abs=1e-4)
    assert res.tv == pytest.approx(1.08530, abs=1e-4)
    assert res.pct_study_var_grr == pytest.approx(27.86, abs=0.05)
    assert res.pct_contrib_grr == pytest.approx(7.76, abs=0.05)
    assert res.pct_tolerance_grr == pytest.approx(30.24, abs=0.05)
    assert res.ndc == 4

    # 验证双引擎门控函数 run_msa_gate
    suite = msa.run_msa_gate(df, tolerance=6.0)
    assert suite["cross_check_ar"] is not None
    assert "SPC" in suite["engineering_guidance"]


def test_anova_detects_significant_operator_part_interaction():
    """构造强交互作用数据（张三测奇数件偏高、测偶数件偏低；李四相反），验证 ANOVA 保留 Full Model！"""
    rng = np.random.default_rng(7)
    rows = []
    for p in range(1, 11):
        base = 10.0 + (p - 5.5) * 0.01
        for op in ["A", "B"]:
            inter_shift = (0.012 if p % 2 == 1 else -0.012) * (1 if op == "A" else -1)
            for t in range(1, 4):
                rows.append({
                    "Operator": op, "Part": f"P{p:02d}", "Trial": t,
                    "Measurement": base + inter_shift + rng.normal(0, 0.001)
                })
    df = pd.DataFrame(rows)
    res = msa.msa_anova(df, alpha_to_remove=0.25)

    assert res.anova_table["interaction_pooled"] is False
    assert res.anova_table["Operator_x_Part"]["p"] < 0.001
    assert res.inter_sd > 0.008
    assert "交互作用" in res.dominant_source


def test_attribute_msa_kappa_and_miss_rate():
    """验证计数型 MSA（通止规/外观目检）的精确一致率、Fleiss/Cohen Kappa 与漏判率/误判率。"""
    # 20 个零件：10 个真实 OK，10 个真实 NG；2 位检验员每人盲测 2 次
    rows = []
    for p in range(1, 21):
        ref = "OK" if p <= 10 else "NG"
        for op in ["张三", "李四"]:
            for t in (1, 2):
                dec = ref
                # 故意让李四在第 11 号坏件（真实 NG）两次都漏判放行成 OK -> 李四漏判率 = 2/20 = 10%
                if op == "李四" and p == 11:
                    dec = "OK"
                # 故意让张三在第 1 号好件（真实 OK）第 1 次误判为 NG -> 张三误判率 = 1/20 = 5%
                if op == "张三" and p == 1 and t == 1:
                    dec = "NG"
                rows.append({"Operator": op, "Part": f"P{p:02d}", "Trial": t, "Decision": dec, "Reference": ref})

    df = pd.DataFrame(rows)
    res = msa.msa_attribute_kappa(df)

    assert res["within_appraiser_pct"]["张三"] == 95.0  # P01 不一致
    assert res["within_appraiser_pct"]["李四"] == 100.0 # 李四虽然错判P11，但两次自己一致！
    assert res["vs_standard_by_operator"]["李四"]["miss_rate_pct"] == pytest.approx(10.0, abs=0.01)
    assert res["vs_standard_by_operator"]["张三"]["false_alarm_pct"] == pytest.approx(5.0, abs=0.01)
    assert res["overall_kappa_vs_standard"] > 0.85
    assert res["gate_passed"] is True
