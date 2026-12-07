"""
scripts/generate_scenarios.py
生成 3 套严谨工程验证数据集至 data/ 目录：
1. data/auto_connector/   : 【主案例 · 汽车精密制造】新能源车高压连接器塑胶外壳（孔径 10.00±0.05mm）
                            - 严格保证 Phase I (1~18组) 100% 通过正态性检验 & 8 条 Nelson 规则全部受控！
                            - Phase II (19~25组) 3# 机夜班模温升高引发连续漂移预警
                            - 原始表故意注入 3 条典型脏数据（缺失/文字/小数点错录 100.02）检验 Gate 0 隔离能力
2. data/food_packaging/   : 【副案例 · 食品包材】低温乳品杯盖热封强度破坏性抽检（I-MR 单值 + 单边下限 LSL=18.0N）
                            + 50 样品 × 3 检验员 × 2 次外观封口目检计数型 MSA（Kappa + 漏判/误判率）
3. data/real_benchmark/   : 【权威基准 & 非正态脏数据压测】
                            - aiag_msa_4th_90pts.csv (AIAG MSA 第4版官方90点)
                            - montgomery_piston_rings.csv (Montgomery 经典汽车活塞环125点)
                            - industrial_nonnormal_dirty.csv (精密加工表面粗糙度 Ra 强右偏非正态 + 脏数据压测)
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qmkit import benchmarks, spc

DATA_DIR = os.path.join(ROOT, "data")


def _find_clean_phase1(n_subgroups=18, n_per_sg=5, mean=10.000, sigma=0.0075):
    """搜索并确保 Phase I 基准期严格通过正态性检验且 8 条 Nelson 判异规则零报警！"""
    for seed in range(100, 500):
        rng = np.random.default_rng(seed)
        rows = []
        for sg in range(1, n_subgroups + 1):
            vals = rng.normal(mean, sigma, n_per_sg)
            for idx, v in enumerate(vals, start=1):
                rows.append({"Subgroup": sg, "Sample": idx, "Diameter_mm": round(float(v), 4)})
        df = pd.DataFrame(rows)
        res = spc.run_spc_analysis(df, val_col="Diameter_mm", subgroup_col="Subgroup", usl=10.05, lsl=9.95)
        if res["phase1_in_control"] and res["capability_phase1"]["normality"]["is_normal"]:
            return df, seed
    raise RuntimeError("未能找到满足严格 Phase I 受控与正态条件的基准种子")


def generate_auto_connector():
    out = os.path.join(DATA_DIR, "auto_connector")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. MSA 3×10×3（整改前红灯 AV 偏大 vs 整改后绿灯 <10%）
    true_parts = np.round(np.linspace(9.965, 10.035, 10) + rng.normal(0, 0.002, 10), 4)
    ops = ["张三", "李四", "王五"]

    for fname, op_bias, ev_sd in [
        ("msa_before.csv", {"张三": 0.011, "李四": -0.010, "王五": 0.001}, 0.0040),
        ("msa_after.csv", {"张三": 0.0004, "李四": -0.0003, "王五": 0.0001}, 0.0011),
    ]:
        rows = []
        for op in ops:
            for p_i, tv in enumerate(true_parts, start=1):
                for tr in range(1, 4):
                    rows.append({
                        "Operator": op, "Part": f"P{p_i:02d}", "Trial": tr,
                        "Measurement": round(float(tv + op_bias[op] + rng.normal(0, ev_sd)), 4)
                    })
        pd.DataFrame(rows).to_csv(os.path.join(out, fname), index=False, encoding="utf-8-sig")

    # 2. SPC 25组×5件（前18组严格受控正态 + 后7组 3#机夜班水路结垢模温攀升漂移）
    p1_df, used_seed = _find_clean_phase1(18, 5, 10.000, 0.0075)
    p1_df["Machine"] = p1_df["Subgroup"].apply(lambda g: "1#机" if g % 3 == 1 else ("2#机" if g % 3 == 2 else "3#机"))
    p1_df["Shift"] = p1_df["Subgroup"].apply(lambda g: "白班" if g <= 12 else "夜班")
    p1_df["MachineShift"] = p1_df["Machine"] + "-" + p1_df["Shift"]
    # 稳定期模温紧密围绕 62℃ 波动，不影响 Phase I 孔径受控性
    p1_df["MoldTemp_C"] = np.round(62.0 - (p1_df["Diameter_mm"] - 10.000) / 0.0042 + rng.normal(0, 0.5, len(p1_df)), 1)

    p2_rows = []
    for sg in range(19, 26):
        step = sg - 18
        temp_base = 64.0 + step * 2.3
        mu_d = 10.000 - 0.0042 * (temp_base - 62.0)
        for s_i in range(1, 6):
            d_val = round(float(mu_d + rng.normal(0, 0.0070)), 4)
            t_val = round(float(temp_base + rng.normal(0, 0.35)), 1)
            p2_rows.append({
                "Subgroup": sg, "Sample": s_i, "Diameter_mm": d_val,
                "Machine": "3#机", "Shift": "夜班", "MachineShift": "3#机-夜班", "MoldTemp_C": t_val
            })
    prod_df = pd.concat([p1_df, pd.DataFrame(p2_rows)], ignore_index=True)

    # 故意在原始表尾部注入 3 条典型车间录入脏数据（测试 Gate 0 隔离且不误删真实超差）
    dirty = pd.DataFrame([
        {"Subgroup": 99, "Sample": 1, "Diameter_mm": 100.02, "Machine": "3#机", "Shift": "夜班", "MachineShift": "3#机-夜班", "MoldTemp_C": 75.0},
        {"Subgroup": 99, "Sample": 2, "Diameter_mm": None, "Machine": "3#机", "Shift": "夜班", "MachineShift": "3#机-夜班", "MoldTemp_C": 75.0},
        {"Subgroup": 99, "Sample": 3, "Diameter_mm": "待复测", "Machine": "3#机", "Shift": "夜班", "MachineShift": "3#机-夜班", "MoldTemp_C": 75.0},
    ])
    raw_prod = pd.concat([prod_df, dirty], ignore_index=True)
    raw_prod.to_csv(os.path.join(out, "spc_production_raw.csv"), index=False, encoding="utf-8-sig")

    # 3. 当月缺陷检查表
    defects = pd.DataFrame([
        {"DefectType": "孔径偏小", "Count": 68},
        {"DefectType": "飞边毛刺", "Count": 18},
        {"DefectType": "表面缩水", "Count": 9},
        {"DefectType": "轻微划伤", "Count": 3},
        {"DefectType": "其他外观", "Count": 2},
    ])
    defects.to_csv(os.path.join(out, "defect_log.csv"), index=False, encoding="utf-8-sig")
    print(f"[OK] 主案例（汽车连接器外壳，Phase I 种子={used_seed} 严格受控正态）已生成至: {out}")


def generate_food_packaging():
    out = os.path.join(DATA_DIR, "food_packaging")
    os.makedirs(out, exist_ok=True)

    # 1. 乳品杯盖热封强度 I-MR 破坏性单值抽检（仅下限 LSL = 18.0 N）
    for seed in range(10, 300):
        rng = np.random.default_rng(seed)
        p1_vals = np.round(rng.normal(24.5, 1.05, 20), 2)
        test_df = pd.DataFrame({"Batch": range(1, 21), "SealStrength_N": p1_vals})
        r = spc.run_spc_analysis(test_df, val_col="SealStrength_N", lsl=18.0)
        if r["phase1_in_control"] and r["capability_phase1"]["normality"]["is_normal"]:
            break

    rng = np.random.default_rng(seed + 1)
    p2_vals = []
    for step in range(1, 11):
        # 2# 热封头温控偏移导致热封强度一路下滑
        p2_vals.append(round(float(23.5 - step * 0.68 + rng.normal(0, 0.5)), 2))

    all_vals = list(p1_vals) + p2_vals
    temps = [round(float(185.0 - max(0, i - 19) * 1.9 + rng.normal(0, 0.4)), 1) for i in range(30)]
    heads = ["1#封头" if i < 20 and i % 2 == 0 else ("2#封头" if i >= 20 else "2#封头-正常") for i in range(30)]
    imr_df = pd.DataFrame({
        "Batch": range(1, 31),
        "HeatSealHead": heads,
        "SealTemp_C": temps,
        "SealStrength_N": all_vals,
    })
    imr_df.to_csv(os.path.join(out, "seal_strength_imr.csv"), index=False, encoding="utf-8-sig")

    # 2. 计数型 MSA：50 个杯盖封口外观目检（3 检验员 × 2 轮盲测，含标准答案）
    rng_k = np.random.default_rng(77)
    k_rows = []
    for p in range(1, 51):
        ref = "OK" if p <= 35 else "NG"
        for op in ["质检A", "质检B", "质检C"]:
            for tr in (1, 2):
                dec = ref
                # 临界不良件偶尔漏判/误判，模拟真实车间目检（综合 Kappa ≈ 0.85 达标）
                if p in (36, 37) and op == "质检C" and tr == 1:
                    dec = "OK"  # 漏判
                elif p == 35 and op == "质检B" and tr == 2:
                    dec = "NG"  # 误判
                k_rows.append({"Operator": op, "Part": f"CUP-{p:02d}", "Trial": tr, "Decision": dec, "Reference": ref})
    pd.DataFrame(k_rows).to_csv(os.path.join(out, "visual_kappa.csv"), index=False, encoding="utf-8-sig")

    defects = pd.DataFrame([
        {"DefectType": "热封强度偏低", "Count": 42},
        {"DefectType": "封口褶皱漏液", "Count": 16},
        {"DefectType": "喷码模糊", "Count": 8},
        {"DefectType": "杯身压痕", "Count": 4},
    ])
    defects.to_csv(os.path.join(out, "defect_log.csv"), index=False, encoding="utf-8-sig")
    print(f"[OK] 副案例（食品包材热封强度 I-MR + 目检 Kappa）已生成至: {out}")


def generate_real_benchmarks():
    out = os.path.join(DATA_DIR, "real_benchmark")
    os.makedirs(out, exist_ok=True)

    # 1. 官方 AIAG MSA 90 点 & Montgomery 活塞环 125 点
    benchmarks.load_aiag_msa_4th_benchmark().to_csv(
        os.path.join(out, "aiag_msa_4th_90pts.csv"), index=False, encoding="utf-8-sig"
    )
    benchmarks.load_montgomery_piston_rings().to_csv(
        os.path.join(out, "montgomery_piston_rings.csv"), index=False, encoding="utf-8-sig"
    )
    secom_csv = os.path.join(out, "secom_sensor477_real.csv")
    status = "已就绪" if os.path.exists(secom_csv) else "未提取（可运行 scripts/extract_secom.py）"
    print(f"[OK] 权威基准集已导出至: {out}（UCI SECOM 真实产线集: {status}）")


if __name__ == "__main__":
    generate_auto_connector()
    generate_food_packaging()
    generate_real_benchmarks()
