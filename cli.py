"""
cli.py
qmkit v2.0 通用质量工程命令行工具：

用法 1（一键跑完内置双案例 + 非正态脏数据压测）：
    python cli.py --demo all
    python cli.py --demo auto        # 仅跑汽车高压连接器外壳主案例
    python cli.py --demo food        # 仅跑食品包材热封强度 I-MR + Kappa 副案例
    python cli.py --demo nonnormal   # 仅跑非正态右偏工业脏数据压测

用法 2（通用模式：分析任意外部 CSV / Excel 文件）：
    python cli.py --csv data/real_benchmark/montgomery_piston_rings.csv --val Diameter_mm --subgroup Subgroup --usl 74.05 --lsl 73.95 --out outputs/custom
"""

import argparse
import os
import json
import pandas as pd

from qmkit import data_gate, msa, spc, qc7, fmea_ppap, aql, qms_db, secom_case, report

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")


def run_demo_auto():
    """主案例：汽车新能源高压连接器塑胶外壳（全 5 道门控闭环）。"""
    src = os.path.join(DATA_DIR, "auto_connector")
    out = os.path.join(OUT_DIR, "auto_connector")
    os.makedirs(out, exist_ok=True)

    # Gate 0: 清洗原始生产数据（拦截 3 条脏数据，保留全部真实超差）
    raw_prod = data_gate.load_tabular_file(os.path.join(src, "spc_production_raw.csv"))
    g0 = data_gate.run_data_gate(raw_prod, value_col="Diameter_mm", usl=10.05, lsl=9.95, order_col="Subgroup")

    # Gate 1: MSA 双引擎整改前 vs 整改后
    msa_b_df = data_gate.load_tabular_file(os.path.join(src, "msa_before.csv"))
    msa_a_df = data_gate.load_tabular_file(os.path.join(src, "msa_after.csv"))
    msa_before = msa.run_msa_gate(msa_b_df, tolerance=0.10)
    msa_after = msa.run_msa_gate(msa_a_df, tolerance=0.10)
    report.plot_msa_comparison(msa_before, msa_after, os.path.join(out, "01_msa_anova.png"), title_prefix="【汽车主案例】")

    # Gate 2: SPC Xbar-R（前 18 组 Phase I 严格受控正态，后 7 组 Phase II 实时报警）
    spc_res = spc.run_spc_analysis(
        g0.clean_df, val_col="Diameter_mm", subgroup_col="Subgroup",
        usl=10.05, lsl=9.95, phase1_end=18
    )
    report.plot_spc_control_chart(spc_res, os.path.join(out, "02_spc_xbar_r.png"), unit="mm", title_prefix="【汽车主案例】")

    # Gate 3: QC7 统计归因 + D5 模温报警阈值反推
    defect_df = data_gate.load_tabular_file(os.path.join(src, "defect_log.csv"))
    p_res = qc7.pareto_analysis(defect_df, defect_col="DefectType", count_col="Count")
    s_res = qc7.stratification_analysis(g0.clean_df, val_col="Diameter_mm", group_col="MachineShift", usl=10.05, lsl=9.95)
    c_res = qc7.correlation_threshold_analysis(
        g0.clean_df, x_col="MoldTemp_C", y_col="Diameter_mm",
        lsl=9.95, sigma_within=spc_res["capability_phase1"]["sigma_within"], safety_margin_sigma=3.0
    )
    report.plot_qc7_dashboard(
        p_res, g0.clean_df, s_res, "Diameter_mm", "MachineShift", g0.clean_df, c_res,
        os.path.join(out, "03_qc7_rca.png"), usl=10.05, lsl=9.95, title_prefix="【汽车主案例】"
    )

    # Gate 4: 8D-D7 回写 PFMEA（AP 防错校验） + PPAP 等级 3 准入评审
    f_before = fmea_ppap.FMEAItem(
        "PF-01", "注塑成型", "关键孔径 < 9.95mm", "客户产线装配卡滞/压裂", "水路结垢致模温升高",
        s=8, o=6, d=7, prevention_control="无定期除垢计划", detection_control="4小时卡尺抽检1件"
    )
    alert_t = c_res["threshold_recommendation"].get("lsl_safe_alert_x", 69.0)
    f_after = fmea_ppap.FMEAItem(
        "PF-01", "注塑成型", "关键孔径 < 9.95mm", "客户产线装配卡滞/压裂", "水路结垢致模温升高",
        s=8, o=2, d=3, prevention_control=f"每5万模次除垢 + 模温≥{alert_t}℃自动停机防错", detection_control="定制通止规100%全检"
    )
    fmea_rev = fmea_ppap.validate_fmea_revision(f_before, f_after, change_type="process_prevention")
    ppap_res = fmea_ppap.evaluate_ppap_gate(msa_after, spc_res, [f_after], submission_level=3)

    html_path = report.generate_closed_loop_html(
        case_title="【汽车主案例】高压连接器塑胶外壳 · 质量工程全闭环分析报告",
        case_subtitle="CTQ 关键装配孔径 10.00 ± 0.05 mm ｜ Gate 0 清洗 → MSA(ANOVA) → SPC(Xbar-R) → QC7 归因 → PFMEA(AP) → PPAP 等级3",
        gate0_summary=g0.to_summary_dict(),
        msa_before_gate=msa_before, msa_after_gate=msa_after, attr_msa=None,
        spc_res=spc_res, qc7_pareto=p_res, qc7_strat=s_res, qc7_corr=c_res,
        fmea_rev=fmea_rev, ppap_res=ppap_res,
        charts={"msa": "01_msa_anova.png", "spc": "02_spc_xbar_r.png", "qc7": "03_qc7_rca.png"},
        out_path=os.path.join(out, "Auto_Closed_Loop_Report.html"),
    )
    print(f"[AUTO DONE] Phase I 受控={spc_res['phase1_in_control']}, Cpk={spc_res['capability_phase1']['Cpk']}, "
          f"Ppk={spc_res['capability_phase1']['Ppk']}, 反推模温警戒线={alert_t}℃, PPAP={ppap_res['decision_code']}")
    print(f"            报告路径: {html_path}")
    return {"msa_after": msa_after, "spc_res": spc_res, "ppap_res": ppap_res}


def run_demo_food():
    """副案例：食品包材乳品杯盖热封强度（I-MR 单边下限 + 计数型外观 Kappa）。"""
    src = os.path.join(DATA_DIR, "food_packaging")
    out = os.path.join(OUT_DIR, "food_packaging")
    os.makedirs(out, exist_ok=True)

    raw_df = data_gate.load_tabular_file(os.path.join(src, "seal_strength_imr.csv"))
    g0 = data_gate.run_data_gate(raw_df, value_col="SealStrength_N", physical_bounds=(0.0, 80.0), order_col="Batch")

    kappa_df = data_gate.load_tabular_file(os.path.join(src, "visual_kappa.csv"))
    attr_msa = msa.msa_attribute_kappa(kappa_df)

    spc_res = spc.run_spc_analysis(g0.clean_df, val_col="SealStrength_N", lsl=18.0, phase1_end=20)
    report.plot_spc_control_chart(spc_res, os.path.join(out, "01_spc_imr.png"), unit="N", title_prefix="【食品包材副案例】")

    defect_df = data_gate.load_tabular_file(os.path.join(src, "defect_log.csv"))
    p_res = qc7.pareto_analysis(defect_df, defect_col="DefectType", count_col="Count")
    s_res = qc7.stratification_analysis(g0.clean_df, val_col="SealStrength_N", group_col="HeatSealHead", lsl=18.0)
    c_res = qc7.correlation_threshold_analysis(
        g0.clean_df, x_col="SealTemp_C", y_col="SealStrength_N",
        lsl=18.0, sigma_within=spc_res["capability_phase1"]["sigma_within"], safety_margin_sigma=3.0
    )
    report.plot_qc7_dashboard(
        p_res, g0.clean_df, s_res, "SealStrength_N", "HeatSealHead", g0.clean_df, c_res,
        os.path.join(out, "02_qc7_food.png"), lsl=18.0, title_prefix="【食品包材副案例】"
    )

    f_before = fmea_ppap.FMEAItem("PF-F01", "热封封口", "热封强度<18N", "冷链运输漏液涨袋", "热封头温控漂移偏低", s=8, o=5, d=7)
    f_after = fmea_ppap.FMEAItem("PF-F01", "热封封口", "热封强度<18N", "冷链运输漏液涨袋", "热封头温控漂移偏低", s=8, o=2, d=3)
    fmea_rev = fmea_ppap.validate_fmea_revision(f_before, f_after, change_type="process_prevention")
    ppap_res = fmea_ppap.evaluate_ppap_gate(attr_msa, spc_res, [f_after], submission_level=3)

    html_path = report.generate_closed_loop_html(
        case_title="【食品包材副案例】低温乳品杯盖热封强度 · I-MR 与计数型 Kappa 闭环报告",
        case_subtitle="破坏性单值抽检（仅下限 LSL=18.0 N） ｜ 计数型目检 Kappa + I-MR 监控 + 温控警戒阈值反推",
        gate0_summary=g0.to_summary_dict(),
        msa_before_gate=None, msa_after_gate=None, attr_msa=attr_msa,
        spc_res=spc_res, qc7_pareto=p_res, qc7_strat=s_res, qc7_corr=c_res,
        fmea_rev=fmea_rev, ppap_res=ppap_res,
        charts={"spc": "01_spc_imr.png", "qc7": "02_qc7_food.png"},
        out_path=os.path.join(out, "Food_Closed_Loop_Report.html"),
    )
    print(f"[FOOD DONE] Kappa={attr_msa['overall_kappa_vs_standard']}, 漏判率={attr_msa['overall_miss_rate_pct']}%, "
          f"I-MR Cpk(Cpl)={spc_res['capability_phase1']['Cpk']}, PPAP={ppap_res['decision_code']}")
    print(f"            报告路径: {html_path}")
    return {"msa_after": None, "spc_res": spc_res, "ppap_res": ppap_res}


def run_demo_secom():
    """真实公开工业数据集压测：UCI SECOM 半导体晶圆制造产线（1,567 批次 · Sensor_477）。"""
    src = os.path.join(DATA_DIR, "real_benchmark", "secom_sensor477_real.csv")
    out = os.path.join(OUT_DIR, "uci_secom_real")
    os.makedirs(out, exist_ok=True)

    raw_df = data_gate.load_tabular_file(src)
    # 物理边界 (0, 100) 自动隔离 6 条真实缺失 NaN + 4 条 >100 的传感器极端采集毛刺，保留全部真实工艺漂移批次
    g0 = data_gate.run_data_gate(
        raw_df, value_col="Sensor_477", usl=12.0, lsl=1.5, physical_bounds=(0.0, 100.0), order_col="RunID"
    )
    # 1) 全量 1,557 批次 Pass vs Fail 层别显著性检验 + 传感器关联分析
    s_res = qc7.stratification_analysis(g0.clean_df, val_col="Sensor_477", group_col="YieldStatus", usl=12.0)
    c_res = qc7.correlation_threshold_analysis(g0.clean_df, x_col="Sensor_205", y_col="Sensor_477", usl=12.0)

    # 2) 前 150 批次做 I-MR 实时控制图 + 非正态双兜底能力评估（前 80 批 Phase I 建限，后 70 批 Phase II 监控）
    spc_res = spc.run_spc_analysis(
        g0.clean_df.iloc[:150], val_col="Sensor_477", usl=12.0, lsl=1.5, phase1_end=80
    )
    report.plot_spc_control_chart(spc_res, os.path.join(out, "01_secom_imr.png"), unit="raw", title_prefix="【UCI SECOM 真实产线】")

    # 3) 良率柏拉图 + Pass/Fail 层别箱线 + Sensor_205/477 散布图 + 右偏直方图
    p_res = qc7.pareto_analysis(g0.clean_df, defect_col="YieldStatus")
    report.plot_qc7_dashboard(
        p_res, g0.clean_df, s_res, "Sensor_477", "YieldStatus", g0.clean_df, c_res,
        os.path.join(out, "02_secom_qc7.png"), usl=12.0, lsl=1.5, title_prefix="【UCI SECOM 真实产线】"
    )

    cap = spc_res["capability_phase1"]
    html_path = report.generate_closed_loop_html(
        case_title="【真实公开数据集】UCI SECOM 半导体晶圆制造产线 · Sensor_477 质量分析报告",
        case_subtitle="来源：UCI Machine Learning Repository (1,567 真实晶圆批次 × 590 传感器) ｜ Gate 0 清洗 → 非正态 Clements/Box-Cox 兜底 → I-MR 判异 → Pass/Fail 层别显著性",
        gate0_summary=g0.to_summary_dict(),
        msa_before_gate=None, msa_after_gate=None, attr_msa=None,
        spc_res=spc_res, qc7_pareto=p_res, qc7_strat=s_res, qc7_corr=c_res,
        fmea_rev=None, ppap_res=None,
        charts={"spc": "01_secom_imr.png", "qc7": "02_secom_qc7.png"},
        out_path=os.path.join(out, "UCI_SECOM_Real_Report.html"),
    )
    bc = cap.get("nonnormal_boxcox") or {}
    clm = cap.get("nonnormal_clements") or {}
    print(f"[UCI SECOM DONE] 1567行 -> Gate0清洗隔离={g0.quarantined_rows}条(6缺失+4极端毛刺), "
          f"Pass/Fail Kruskal p={s_res['kruskal_p']:.2e}, 原正态={cap['normality']['is_normal']}, "
          f"传统Ppk={cap['Ppk']} vs Clements Ppk={clm.get('Ppk_nonnormal')} vs Box-Cox(λ={bc.get('lambda')}, 恢复正态={bc.get('transformed_is_normal')}) Ppk={bc.get('Ppk_boxcox')}")
    print(f"                 报告路径: {html_path}")


def run_demo_qms(live_results=None):
    """QMS & IQC 实战：SQLite 供应商质量台账（4 表 SQL 分析）+ GB/T 2828.1 AQL 抽样与转移审计。"""
    out = os.path.join(OUT_DIR, "qms_iqc")
    os.makedirs(out, exist_ok=True)
    db_path = os.path.join(out, "qms_ledger.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    db = qms_db.QMSDatabase(db_path)
    try:
        qms_db.seed_demo_qms_data(db)
        # 若上游汽车/食品闭环案例已运行，直接把真实算出的 MSA/SPC/PPAP 结论实时入库覆盖对应记录
        if live_results:
            if "auto" in live_results and live_results["auto"]:
                a = live_results["auto"]
                db.ingest_closed_loop_result(
                    ppap_id="PPAP-01-LIVE", supplier_id="SUP-01", part_no="HV-CON-10",
                    submission_date="2026-04-29",
                    msa_gate=a["msa_after"], spc_res=a["spc_res"], ppap_res=a["ppap_res"],
                    lot_id="L2604-AUTO-LIVE", lot_size=1000, defectives=0, aql_val=0.65,
                )
            if "food" in live_results and live_results["food"]:
                f = live_results["food"]
                db.ingest_closed_loop_result(
                    ppap_id="PPAP-03-LIVE", supplier_id="SUP-03", part_no="PKG-LID-18",
                    submission_date="2026-04-29",
                    msa_gate=None, spc_res=f["spc_res"], ppap_res=f["ppap_res"],
                    lot_id="L2604-FOOD-LIVE", lot_size=800, defectives=0, aql_val=1.0,
                )

        scorecard = db.query_supplier_scorecard()
        cpk_alerts = db.query_cpk_degradation_alerts(cpk_threshold=1.33)
        aql_audit = db.query_aql_switching_audit()
        risk_board = db.query_overdue_8d_and_ppap_risk(as_of_date="2026-04-30")

        chart_path = os.path.join(out, "01_qms_aql_dashboard.png")
        qms_db.plot_qms_aql_dashboard(db, chart_path)
        html_path = qms_db.generate_qms_html_report(
            db, chart_rel_path="01_qms_aql_dashboard.png",
            out_path=os.path.join(out, "QMS_IQC_SQL_Report.html"),
            as_of_date="2026-04-30",
        )
        top_risk = risk_board.iloc[0]
        print(
            f"[QMS & AQL DONE] 供应商={len(scorecard)}家, 总批次={int(scorecard['total_lots'].sum())}批, "
            f"SQL Cpk退化预警={len(cpk_alerts)}条, AQL加严触发={len(aql_audit)}条, "
            f"最高风险={top_risk['supplier_name']}(PPM={top_risk['overall_ppm']}, 8D超期={top_risk['overdue_days']}天)"
        )
        print(f"                 数据库: {db_path}")
        print(f"                 报告路径: {html_path}")
    finally:
        db.close()


def run_demo_secom_8d():
    """IATF 16949 实战案例：UCI SECOM 590 维传感器良率异常诊断 + 8D / PFMEA / 控制计划 / SIP 交付包。"""
    out = os.path.join(OUT_DIR, "secom_8d_case")
    os.makedirs(out, exist_ok=True)

    res = secom_case.analyze_secom_case(DATA_DIR)
    chart_path = os.path.join(out, "01_secom_8d_dashboard.png")
    secom_case.plot_secom_diagnostic_dashboard(res, chart_path)
    html_path = secom_case.generate_secom_8d_html_report(
        res,
        chart_rel_path="01_secom_8d_dashboard.png",
        out_path=os.path.join(out, "SECOM_8D_PFMEA_CP_CaseReport.html"),
    )
    a = res["audit"]
    hl = res["deliverables"]["highlights"]
    print(
        f"[SECOM 8D CASE DONE] 数据源={res['load_mode']}, 590->{a['valid_tested_sensors']}有效->{a['fdr_significant_sensors_lt005']}显著(FDR<0.05)->5独立KPC, "
        f"双联锁P85拦截={hl['dual_p85']['flagged_pct']}%捕获={hl['dual_p85']['capture_rate_pct']}%(漏放行PPM-{hl['dual_p85']['ppm_reduction_pct']}%), "
        f"PFMEA={len(res['deliverables']['pfmea'])}项全过防错校验"
    )
    print(f"                     报告路径: {html_path}")
    return res


def run_custom_csv(args):
    """通用模式：接收任意外部 CSV / Excel 文件一键运行 Gate 0 + SPC 并导出 HTML 报告。"""
    out = args.out or os.path.join(OUT_DIR, "custom_run")
    os.makedirs(out, exist_ok=True)
    raw = data_gate.load_tabular_file(args.csv)
    g0 = data_gate.run_data_gate(raw, value_col=args.val, usl=args.usl, lsl=args.lsl, order_col=args.subgroup)
    spc_res = spc.run_spc_analysis(
        g0.clean_df, val_col=args.val, subgroup_col=args.subgroup,
        usl=args.usl, lsl=args.lsl, phase1_end=args.phase1
    )
    report.plot_spc_control_chart(spc_res, os.path.join(out, "custom_spc.png"), unit=args.unit)
    html_path = report.generate_closed_loop_html(
        case_title=f"自定义质量数据集分析报告 · {os.path.basename(args.csv)}",
        case_subtitle=f"CTQ 列={args.val} ｜ USL={args.usl} / LSL={args.lsl}",
        gate0_summary=g0.to_summary_dict(),
        msa_before_gate=None, msa_after_gate=None, attr_msa=None,
        spc_res=spc_res, qc7_pareto=None, qc7_strat=None, qc7_corr=None,
        fmea_rev=None, ppap_res=None,
        charts={"spc": "custom_spc.png"},
        out_path=os.path.join(out, "Custom_SPC_Report.html"),
    )
    print(json.dumps({"gate0": g0.to_summary_dict(), "capability": spc_res["capability_phase1"]}, ensure_ascii=False, indent=2))
    print(f"[CUSTOM DONE] 报告已输出: {html_path}")


def main():
    parser = argparse.ArgumentParser(description="qmkit v2.2 质量工程闭环、QMS/AQL 与 8D/PFMEA 实战命令行工具")
    parser.add_argument("--demo", choices=["all", "auto", "food", "secom", "qms", "secom_8d"], help="运行内置演示案例")
    parser.add_argument("--csv", help="通用模式：外部 CSV 或 Excel (.xlsx) 文件路径")
    parser.add_argument("--val", help="通用模式：CTQ 数值列名")
    parser.add_argument("--subgroup", default=None, help="通用模式：可选子组列名（不填则自动 I-MR）")
    parser.add_argument("--usl", type=float, default=None, help="规格上限 USL")
    parser.add_argument("--lsl", type=float, default=None, help="规格下限 LSL")
    parser.add_argument("--phase1", type=int, default=None, help="Phase I 基准组数")
    parser.add_argument("--unit", default="mm", help="测量单位")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--aql-lot", type=int, default=None, help="GB/T 2828.1 快捷查表：交验批量 N")
    parser.add_argument("--aql", type=float, default=0.65, help="GB/T 2828.1 接收质量限 AQL（默认 0.65）")
    parser.add_argument("--level", default="II", help="检验水平（S-1~S-4, I, II, III，默认 II）")
    parser.add_argument("--severity", default="normal", choices=["normal", "tightened", "reduced"], help="严格度")
    parser.add_argument("--defectives", type=int, default=None, help="可选：输入抽检不合格品数输出判定结论")
    args = parser.parse_args()

    if args.demo:
        live_results = {}
        if args.demo in ("all", "auto"):
            live_results["auto"] = run_demo_auto()
        if args.demo in ("all", "food"):
            live_results["food"] = run_demo_food()
        if args.demo in ("all", "secom"):
            run_demo_secom()
        if args.demo in ("all", "qms"):
            run_demo_qms(live_results=live_results if live_results else None)
        if args.demo in ("all", "secom_8d"):
            run_demo_secom_8d()
    elif args.aql_lot is not None:
        if args.defectives is not None:
            res = aql.evaluate_lot(args.aql_lot, args.defectives, aql=args.aql, level=args.level, severity=args.severity)
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        else:
            plan = aql.get_sampling_plan(args.aql_lot, aql=args.aql, level=args.level, severity=args.severity)
            print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    elif args.csv and args.val:
        run_custom_csv(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
