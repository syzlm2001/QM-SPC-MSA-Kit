"""
tests/test_gate0_and_constants.py
阶段 1 自动化单元测试：
1. 校验 AIAG SPC/MSA 常数表及 Gamma 精确 c4/A3/B3/B4 公式
2. 校验权威基准数据集完整性（AIAG MSA 90点 + Montgomery 活塞环 125点）
3. 校验 Gate 0 脏数据清洗与工程隔离逻辑：
   - 隔离缺失值、脏字符串、重复行、小数点错位极端错录 (100.0mm)
   - 100% 保留真实制程超差品 (9.92mm)，严禁误删异常点！
   - 自动检测并校正时间/子组乱序
   - 脏数据占比超标时正确触发门控拦截 (passed=False)
"""

import pytest
import pandas as pd
from qmkit import constants, data_gate, benchmarks


def test_spc_constants_accuracy():
    # 对标 AIAG SPC 2nd Ed. 附录标准值
    c5 = constants.get_xbar_r_constants(5)
    assert c5["A2"] == pytest.approx(0.577, abs=1e-3)
    assert c5["D4"] == pytest.approx(2.114, abs=1e-3)
    assert c5["d2"] == pytest.approx(2.326, abs=1e-3)

    # Xbar-S n=10 标准值：c4=0.9727, A3=0.975, B3=0.284, B4=1.716
    s10 = constants.get_xbar_s_constants(10)
    assert s10["c4"] == pytest.approx(0.9727, abs=1e-3)
    assert s10["A3"] == pytest.approx(0.975, abs=2e-3)
    assert s10["B3"] == pytest.approx(0.284, abs=2e-3)
    assert s10["B4"] == pytest.approx(1.716, abs=2e-3)


def test_benchmark_datasets_integrity():
    msa_df = benchmarks.load_aiag_msa_4th_benchmark()
    assert len(msa_df) == 90
    assert msa_df["Operator"].nunique() == 3
    assert msa_df["Part"].nunique() == 10
    assert msa_df["Trial"].nunique() == 3

    spc_df = benchmarks.load_montgomery_piston_rings()
    assert len(spc_df) == 125
    assert spc_df["Subgroup"].nunique() == 25
    assert spc_df["Diameter_mm"].mean() == pytest.approx(74.00118, abs=1e-4)


def test_data_gate_separates_typos_from_real_defects():
    # 构造混合了真实超差(9.92)与各类脏数据的车间原始表（共 25 行，保证脏数据占比 < 20%）
    clean_rows = [{"Seq": i, "Diameter_mm": 10.000 + (i % 3 - 1) * 0.005} for i in range(1, 21)]
    # 故意打乱顺序（Seq 21 插到最前面）+ 注入真实制程超差 9.92mm + 4 类脏数据
    dirty_rows = [
        {"Seq": 21, "Diameter_mm": 9.920},     # 真实制程超差品（< LSL=9.95），必须保留！
        {"Seq": 22, "Diameter_mm": None},      # 缺失值 -> 隔离
        {"Seq": 23, "Diameter_mm": "待复测"},   # 非数值脏字符 -> 隔离
        {"Seq": 24, "Diameter_mm": 100.02},    # 小数点错位极端错录 -> 隔离
        {"Seq": 1,  "Diameter_mm": 10.000},    # 完全重复行 -> 隔离
    ]
    raw_df = pd.DataFrame(dirty_rows + clean_rows)

    res = data_gate.run_data_gate(
        raw_df,
        value_col="Diameter_mm",
        usl=10.05,
        lsl=9.95,
        order_col="Seq",
    )

    assert res.passed is True
    assert res.raw_rows == 25
    assert res.quarantined_rows == 4          # 仅隔离 4 条真脏数据
    assert res.clean_rows == 21               # 20 正常 + 1 条真实超差 9.92 完整保留！
    assert 9.920 in res.clean_df["Diameter_mm"].values
    assert 100.02 not in res.clean_df["Diameter_mm"].values
    assert res.clean_df["Seq"].is_monotonic_increasing  # 乱序已校正

    cats = {item.category for item in res.audit_log}
    assert {"完全重复记录", "关键指标缺失", "非数值脏字符", "极端录入错录", "真实超差保留", "顺序乱序校正"}.issubset(cats)


def test_data_gate_blocks_severely_corrupted_dataset():
    bad_df = pd.DataFrame({"Diameter_mm": [10.00, None, "ERR", 999.0, None]})
    res = data_gate.run_data_gate(bad_df, value_col="Diameter_mm", usl=10.05, lsl=9.95, max_quarantine_ratio=0.20)
    assert res.passed is False
    assert any(item.level == "BLOCK" for item in res.audit_log)


def test_calc_c4_large_subgroup_no_overflow():
    # n = 500 > 340，验证对数 Gamma 无上溢且趋近于 1
    c4_500 = constants.calc_c4(500)
    assert 0.999 < c4_500 < 1.0


def test_data_gate_handles_non_integer_index():
    df = pd.DataFrame(
        {"Diameter_mm": [10.00, 10.01, 9.99, 10.00, None]},
        index=["LOT-01", "LOT-02", "LOT-03", "LOT-04", "LOT-05"],
    )
    res = data_gate.run_data_gate(df, value_col="Diameter_mm", usl=10.05, lsl=9.95, max_quarantine_ratio=0.25)
    assert res.passed is True
    assert res.audit_log[0].row_indices == ["LOT-05"]


def test_load_tabular_file_gbk_and_xlsx(tmp_path):
    sample = pd.DataFrame({"机台": ["3#机", "1#机"], "孔径": [9.98, 10.01]})

    gbk_csv = tmp_path / "gbk_data.csv"
    sample.to_csv(gbk_csv, index=False, encoding="gbk")
    loaded_csv = data_gate.load_tabular_file(str(gbk_csv))
    assert list(loaded_csv["机台"]) == ["3#机", "1#机"]

    xlsx_file = tmp_path / "excel_data.xlsx"
    sample.to_excel(xlsx_file, index=False)
    loaded_xlsx = data_gate.load_tabular_file(str(xlsx_file))
    assert len(loaded_xlsx) == 2
    assert loaded_xlsx["孔径"].iloc[1] == pytest.approx(10.01)
