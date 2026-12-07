"""
tests/test_spc.py
阶段 3 权威对标与边界场景单元测试：
1. 对标 Montgomery《统计质量控制导论》经典活塞环 125 点 Xbar-R 标准算例（误差 < 1e-3）
2. 验证 I-MR（单值移动极差图，支持单边下限如热封强度）与 Xbar-S（大子组 n=10）自动适配
3. 逐条验证全部 8 条 Nelson 判异规则均能精确命中触发
4. 验证非正态右偏数据：正态门控自动报错，并激活 ISO 22514-2 Clements 法与 Box-Cox 幂变换兜底
5. 验证“Cp 高但 Cpk 低（中心偏心）”与“Phase I 未受控警告”自动工程诊断
"""

import pytest
import numpy as np
import pandas as pd
from qmkit import benchmarks, spc


def test_montgomery_piston_rings_xbar_r_exact_benchmark():
    """
    对标 Montgomery 经典汽车活塞环算例（25 组 × 5 件，USL=74.05, LSL=73.95）：
      教科书标准值：
        CL_X = 74.00118, UCL_X = 74.0146, LCL_X = 73.9878
        CL_R = 0.02324,  UCL_R = 0.0491,  LCL_R = 0.0
        sigma_within = 0.02324 / 2.326 = 0.00999
        Cp ≈ 1.668, Cpk ≈ 1.629, 全 25 组受控且服从正态分布！
    """
    df = benchmarks.load_montgomery_piston_rings()
    res = spc.run_spc_analysis(
        df, val_col="Diameter_mm", subgroup_col="Subgroup",
        usl=74.050, lsl=73.950, enabled_rules=(1,)
    )

    assert res["chart_type"] == "xbar_r"
    assert res["phase1_in_control"] is True
    assert res["primary_chart"]["CL"] == pytest.approx(74.00118, abs=1e-4)
    assert res["primary_chart"]["UCL"] == pytest.approx(74.0146, abs=2e-4)
    assert res["primary_chart"]["LCL"] == pytest.approx(73.9878, abs=2e-4)
    assert res["secondary_chart"]["CL"] == pytest.approx(0.02324, abs=1e-4)
    assert res["secondary_chart"]["UCL"] == pytest.approx(0.0491, abs=2e-4)

    cap = res["capability_phase1"]
    assert cap["normality"]["is_normal"] is True
    assert cap["Cp"] == pytest.approx(1.668, abs=0.01)
    assert cap["Cpk"] == pytest.approx(1.629, abs=0.01)
    assert cap["ppm_within"] < 1.0


def test_all_eight_nelson_rules_trigger_accurately():
    """针对 8 条 Nelson 规则分别构造精确序列，逐一验证无漏报！"""
    cl, s = 10.0, 0.01

    # R1: 超出 +3σ
    a1 = spc.detect_nelson_rules([10.0, 10.035], cl, s, enabled_rules=(1,))
    assert len(a1) == 1 and 1 in a1[0]["rule_codes"]

    # R2: 连续 9 点在中心线上方
    a2 = spc.detect_nelson_rules([10.005] * 9, cl, s, enabled_rules=(2,))
    assert len(a2) == 1 and a2[0]["index"] == 8 and 2 in a2[0]["rule_codes"]

    # R3: 连续 6 点严格递减
    a3 = spc.detect_nelson_rules([10.010, 10.008, 10.006, 10.004, 10.002, 10.000], cl, s, enabled_rules=(3,))
    assert len(a3) == 1 and 3 in a3[0]["rule_codes"]

    # R4: 连续 14 点上下交替振荡
    osc = [10.005 if i % 2 == 0 else 9.995 for i in range(14)]
    a4 = spc.detect_nelson_rules(osc, cl, s, enabled_rules=(4,))
    assert len(a4) == 1 and 4 in a4[0]["rule_codes"]

    # R5: 连续 3 点中 2 点在同侧 >2σ
    a5 = spc.detect_nelson_rules([10.022, 10.005, 10.025], cl, s, enabled_rules=(5,))
    assert len(a5) == 1 and 5 in a5[0]["rule_codes"]

    # R6: 连续 5 点中 4 点在同侧 >1σ
    a6 = spc.detect_nelson_rules([10.012, 10.015, 10.002, 10.013, 10.016], cl, s, enabled_rules=(6,))
    assert len(a6) == 1 and 6 in a6[0]["rule_codes"]

    # R7: 连续 15 点全在 ±1σ 内（C区）
    a7 = spc.detect_nelson_rules([10.002] * 15, cl, s, enabled_rules=(7,))
    assert len(a7) == 1 and 7 in a7[0]["rule_codes"]

    # R8: 连续 8 点全在 ±1σ 外（两侧交替）
    outside = [10.015 if i % 2 == 0 else 9.985 for i in range(8)]
    a8 = spc.detect_nelson_rules(outside, cl, s, enabled_rules=(8,))
    assert len(a8) == 1 and 8 in a8[0]["rule_codes"]


def test_nonnormal_triggers_clements_and_boxcox_fallback():
    """构造强右偏对数正态数据，验证正态门控拦截并自动触发 Clements + Box-Cox 兜底！"""
    rng = np.random.default_rng(42)
    skewed = rng.lognormal(mean=2.3, sigma=0.35, size=200)
    cap = spc.calc_capability(skewed, sigma_within=float(np.std(skewed, ddof=1)), usl=35.0, lsl=3.0)

    assert cap["normality"]["is_normal"] is False
    assert cap["normality"]["ad_p"] < 0.05
    assert cap["nonnormal_clements"] is not None
    assert cap["nonnormal_clements"]["Ppk_nonnormal"] is not None
    assert cap["nonnormal_boxcox"] is not None
    assert cap["nonnormal_boxcox"]["transformed_is_normal"] is True  # Box-Cox 成功将对数正态拉回正态！
    assert any("非正态警告" in w for w in cap["warnings"])


def test_imr_single_sided_spec_and_xbar_s_auto_selection():
    """验证食品包材热封强度 I-MR 单边下限（仅 LSL）以及 n=10 自动切 Xbar-S 控制图。"""
    rng = np.random.default_rng(100)
    # 1) I-MR 单值 + 仅下限 LSL=18.0 N（热封强度只要求不低于 18N）
    imr_df = pd.DataFrame({"Batch": range(1, 31), "SealStrength_N": rng.normal(24.0, 1.2, 30)})
    imr_res = spc.run_spc_analysis(imr_df, val_col="SealStrength_N", lsl=18.0)
    assert imr_res["chart_type"] == "i_mr"
    assert imr_res["capability_phase1"]["Cp"] is None   # 单边规格无 Cp，仅看 Cpk(Cpl)！
    assert imr_res["capability_phase1"]["Cpk"] > 1.2

    # 2) n = 10 大子组自动切 Xbar-S
    rows = [{"Subgroup": sg, "Val": float(v)} for sg in range(1, 16) for v in rng.normal(10.0, 0.008, 10)]
    xs_res = spc.run_spc_analysis(pd.DataFrame(rows), val_col="Val", subgroup_col="Subgroup", usl=10.05, lsl=9.95)
    assert xs_res["chart_type"] == "xbar_s"
    assert xs_res["secondary_chart"]["name"].startswith("S")


def test_off_center_diagnosis_and_uncontrolled_warning():
    """验证“Cp 高但 Cpk 低 -> 调中即可无需换模”与“未受控警告”精准触发。"""
    rng = np.random.default_rng(7)
    # 精度很高(sigma=0.009 -> Cp≈1.85) 但均值左偏至 9.968 -> Cpk≈0.67
    shifted = rng.normal(9.968, 0.009, 100)
    cap = spc.calc_capability(shifted, sigma_within=0.009, usl=10.05, lsl=9.95, is_in_control=False)
    assert cap["Cp"] > 1.6
    assert cap["Cpk"] < 0.9
    assert "中心偏心诊断" in cap["diagnosis"]
    assert any("过程未受控警告" in w for w in cap["warnings"])
