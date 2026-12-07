"""
qmkit/fmea_ppap.py
Gate 4 · AIAG-VDA 新版 FMEA 行动优先级（AP）引擎 + 防错校验 + PPAP 等级 3 准入自动门控：

1. calc_action_priority(s, o, d):  完整实现 AIAG-VDA 第 1 版（2019）官方 AP 查表逻辑（H / M / L）
2. validate_fmea_revision():       8D-D7 回写 PFMEA 专业防错校验：
                                   - 铁律①：未改产品设计（DFMEA）严禁降低严重度 S！
                                   - 铁律②：仅增加检验/全检（detection_only）只能降 D，严禁借此降 O！
3. evaluate_ppap_gate():           模拟 SQE 审核 PPAP 等级 3（黄金 6 件套），自动判定：
                                   完全批准（Full Approval）/ 临时批准（Interim Approval）/ 拒收（Rejected）
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from . import constants


@dataclass
class FMEAItem:
    item_id: str
    process_step: str
    failure_mode: str
    failure_effect: str
    failure_cause: str
    s: int
    o: int
    d: int
    prevention_control: str = ""
    detection_control: str = ""

    @property
    def rpn(self) -> int:
        return self.s * self.o * self.d

    @property
    def ap(self) -> str:
        return calc_action_priority(self.s, self.o, self.d)

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "process_step": self.process_step,
            "failure_mode": self.failure_mode,
            "failure_effect": self.failure_effect,
            "failure_cause": self.failure_cause,
            "S": self.s,
            "O": self.o,
            "D": self.d,
            "RPN_legacy": self.rpn,
            "AP_AIAG_VDA": self.ap,
            "prevention_control": self.prevention_control,
            "detection_control": self.detection_control,
        }


def calc_action_priority(s: int, o: int, d: int) -> str:
    """
    AIAG-VDA FMEA 第 1 版官方行动优先级（Action Priority）查表逻辑：
    输入 S, O, D ∈ [1, 10] 整数，返回 "H"（高）、"M"（中）或 "L"（低）。
    核心原则：严重度 S 权重最高，其次发生度 O，最后探测度 D，彻底消除旧版 RPN 乘积漏洞。
    """
    for name, v in (("S", s), ("O", o), ("D", d)):
        if not isinstance(v, int) or not (1 <= v <= 10):
            raise ValueError(f"FMEA 评分 {name} 必须为 1~10 的整数，当前值={v}")

    if s >= 9:
        if o >= 6:
            return "H"
        if o >= 4:
            return "M" if d == 1 else "H"
        if o >= 2:
            if d >= 7:
                return "H"
            return "L" if d == 1 else "M"
        return "L"

    if s >= 7:
        if o >= 8:
            return "H"
        if o >= 6:
            return "M" if d == 1 else "H"
        if o >= 4:
            return "H" if d >= 7 else "M"
        if o >= 2:
            return "M" if d >= 5 else "L"
        return "L"

    if s >= 4:
        if o >= 8:
            return "H" if d >= 5 else "M"
        if o >= 6:
            return "L" if d == 1 else "M"
        if o >= 4:
            return "M" if d >= 7 else "L"
        return "L"

    if s >= 2:
        if o >= 8:
            return "M" if d >= 5 else "L"
        return "L"

    return "L"


def validate_fmea_revision(
    before: FMEAItem,
    after: FMEAItem,
    change_type: str = "process_prevention",
) -> dict:
    """
    8D-D7 回写更新 PFMEA 时的专业合规防错校验：
    change_type:
      - "process_prevention": 工艺防错/保养改进（可降 O，若同时加检可降 D，但严禁降 S！）
      - "detection_only":     仅加检验/100%全检（仅允许降 D，严禁降 S 或降 O！）
      - "design_change":      更改产品设计（DFMEA，允许降 S）
    """
    valid_types = ("process_prevention", "detection_only", "design_change")
    if change_type not in valid_types:
        raise ValueError(f"change_type 必须为 {valid_types} 之一，当前='{change_type}'")

    violations: List[str] = []
    if change_type != "design_change" and after.s < before.s:
        violations.append(
            f"【红线拦截】严禁在未更改产品设计（DFMEA）的情况下将严重度 S 从 {before.s} 降至 {after.s}！"
            "车间加全检或改工艺无法改变零件失效后的严重后果。"
        )
    if change_type == "detection_only" and after.o < before.o:
        violations.append(
            f"【防错拦截】仅增加检验/全检（detection_only）只能降低探测度 D，"
            f"无法将发生度 O 从 {before.o} 降至 {after.o}！"
        )

    passed = len(violations) == 0
    return {
        "valid": passed,
        "change_type": change_type,
        "before": before.to_dict(),
        "after": after.to_dict(),
        "ap_transition": f"{before.ap} -> {after.ap}",
        "rpn_transition": f"{before.rpn} -> {after.rpn}",
        "violations": violations,
        "summary": (
            f"FMEA 回写校验通过：AP 由 {before.ap} 降至 {after.ap}（S={after.s} 保持合规，O: {before.o}->{after.o}，D: {before.d}->{after.d}）。"
            if passed
            else "；".join(violations)
        ),
    }


def evaluate_ppap_gate(
    msa_gate: dict,
    spc_result: dict,
    fmea_items: List[FMEAItem],
    submission_level: int = 3,
    full_dim_passed: bool = True,
    material_perf_passed: bool = True,
    psw_signed: bool = True,
) -> dict:
    """
    模拟 SQE 审核供应商 PPAP 资料包（默认等级 3：PSW + 样品 + 18 项支持数据），
    汇总 MSA / SPC / PFMEA / 全尺寸与试验 / PSW 黄金 6 件套，自动输出评审结论：
      - 完全批准 (Full Approval)
      - 临时批准 (Interim Approval)
      - 拒收 (Rejected)
    """
    checks: List[dict] = []
    has_reject = False
    has_interim = False

    # 1. MSA 门控检查（兼容大写 GRR 与小写 grr，且缺失指标不得盲放绿灯）
    msa_ok = bool(msa_gate.get("gate_passed", False))
    anova_info = msa_gate.get("primary_anova") or {}
    msa_grr = anova_info.get("pct_study_var_GRR")
    if msa_grr is None:
        msa_grr = anova_info.get("pct_study_var_grr")
    msa_ndc = anova_info.get("ndc")

    if msa_ok and msa_grr is not None and msa_grr < constants.MSA_PASS_THRESHOLD:
        checks.append({"item": "1. MSA 测量系统报告", "status": "PASS", "detail": f"%GR&R={msa_grr}%, ndc={msa_ndc}（绿灯达标）"})
    elif msa_ok and msa_grr is not None:
        has_interim = True
        checks.append({"item": "1. MSA 测量系统报告", "status": "CONDITIONAL", "detail": f"%GR&R={msa_grr}% 处于 10%~30% 黄灯区，需补充改善计划"})
    elif msa_ok and msa_grr is None:
        # 计数型 MSA（Kappa 绿灯）或未提供连续 GRR 百分比
        checks.append({"item": "1. MSA 测量系统报告", "status": "PASS", "detail": f"{msa_gate.get('verdict', '属性一致性合格（绿灯）')}"})
    else:
        has_reject = True
        checks.append({"item": "1. MSA 测量系统报告", "status": "REJECT", "detail": f"%GR&R={msa_grr}% 未通过 MSA 门控，测量数据不可信，一票否决！"})

    # 2. SPC 初始过程能力检查（重点看 Phase I 受控性 + Ppk >= 1.67）
    p1_in_ctrl = bool(spc_result.get("phase1_in_control", False))
    cap1 = spc_result.get("capability_phase1") or {}
    ppk = cap1.get("Ppk")
    # 若非正态则优先参考 Clements Ppk
    if cap1.get("nonnormal_clements") and cap1["nonnormal_clements"].get("Ppk_nonnormal") is not None:
        ppk_eval = cap1["nonnormal_clements"]["Ppk_nonnormal"]
        ppk_src = "Clements 非正态 Ppk"
    else:
        ppk_eval = ppk
        ppk_src = "初始能力 Ppk"

    if p1_in_ctrl and ppk_eval is not None and ppk_eval >= constants.SPC_PPK_TARGET:
        checks.append({"item": "2. SPC 初始过程能力研究", "status": "PASS", "detail": f"Phase I 受控且 {ppk_src}={ppk_eval} ≥ {constants.SPC_PPK_TARGET}"})
    elif p1_in_ctrl and ppk_eval is not None and ppk_eval >= constants.SPC_CPK_TARGET:
        has_interim = True
        checks.append({"item": "2. SPC 初始过程能力研究", "status": "CONDITIONAL", "detail": f"{ppk_src}={ppk_eval} 介于 1.33~1.67，需加严 100% 全检方可临时放行"})
    else:
        has_reject = True
        checks.append({"item": "2. SPC 初始过程能力研究", "status": "REJECT", "detail": f"Phase I 受控={p1_in_ctrl}，{ppk_src}={ppk_eval} 不满足量产准入要求！"})

    # 3. PFMEA & 控制计划一致性（不得残留未关闭的高风险 AP=H 项）
    high_items = [it.item_id for it in fmea_items if it.ap == "H"]
    med_items = [it.item_id for it in fmea_items if it.ap == "M"]
    if high_items:
        has_reject = True
        checks.append({"item": "3. PFMEA & 控制计划风险门控", "status": "REJECT", "detail": f"存在未关闭的 AP=H 高风险项: {high_items}，必须先落实防错！"})
    elif med_items:
        has_interim = True
        checks.append({"item": "3. PFMEA & 控制计划风险门控", "status": "CONDITIONAL", "detail": f"无 AP=H 项，存在 AP=M 中风险项 {med_items} 需记录评审依据"})
    else:
        checks.append({"item": "3. PFMEA & 控制计划风险门控", "status": "PASS", "detail": f"全部 {len(fmea_items)} 项风险均已降至 AP=L 受控"})

    # 4. 全尺寸测量报告
    if full_dim_passed:
        checks.append({"item": "4. 全尺寸测量报告（CMM）", "status": "PASS", "detail": "图纸全部尺寸及 CTQ 实测 100% 合格"})
    else:
        has_reject = True
        checks.append({"item": "4. 全尺寸测量报告（CMM）", "status": "REJECT", "detail": "存在尺寸超差项，禁止放行！"})

    # 5. 材料与性能试验报告
    if material_perf_passed:
        checks.append({"item": "5. 材料与性能试验报告（PV）", "status": "PASS", "detail": "材质证明 COA 及装配/耐久性能试验合格"})
    else:
        has_interim = True
        checks.append({"item": "5. 材料与性能试验报告（PV）", "status": "CONDITIONAL", "detail": "部分长期耐久试验尚在进行中，可申请限定时间/数量临时批准"})

    # 6. PSW 零件提交保证书
    if psw_signed:
        checks.append({"item": "6. PSW 零件提交保证书", "status": "PASS", "detail": f"已按默认等级 {submission_level} 备齐 18 项支持资料并签署 PSW"})
    else:
        has_interim = True
        checks.append({"item": "6. PSW 零件提交保证书", "status": "CONDITIONAL", "detail": "待客户 SQE 终审签发 PSW"})

    if has_reject:
        decision = "拒收（Rejected · 严禁量产发货）"
        code = "REJECTED"
    elif has_interim:
        decision = "临时批准（Interim Approval · 限定时间/数量供货并限期关闭遗留项）"
        code = "INTERIM"
    else:
        decision = "完全批准（Full Approval · 签发 PSW 准予正式批量供货）"
        code = "FULL_APPROVAL"

    return {
        "submission_level": submission_level,
        "decision_code": code,
        "decision": decision,
        "checks": checks,
    }
