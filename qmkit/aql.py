"""
qmkit/aql.py
GB/T 2828.1-2012 (idt ISO 2859-1:1999) 计数调整型一次抽样检验与转移规则引擎

实现内容：
1. 表 1：批量 N 与检验水平（S-1~S-4, I, II, III）检索样本量字码（A~R）
2. 表 2-A（正常）、表 2-B（加严）、表 2-C（放宽）一次抽样方案查表与箭头规则自动追踪
3. GB/T 2828.1 第 11.1 条：样本量 >= 批量时自动切换 100% 全检
4. 第 9.3 / 9.4 条转移规则状态机：正常 <-> 加严 <-> 暂停检验（触发 8D）、正常 <-> 放宽
5. 精确二项分布 OC 抽检特性曲线、生产方风险 α(AQL) 与使用方风险点 LQ(Pa=10%)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats, optimize


# GB/T 2828.1-2012 表 1：批量范围与样本量字码
# 每项: (min_lot, max_lot, {"S-1": ..., "S-2": ..., "S-3": ..., "S-4": ..., "I": ..., "II": ..., "III": ...})
LOT_SIZE_TABLE: List[Tuple[int, Optional[int], Dict[str, str]]] = [
    (2, 8, {"S-1": "A", "S-2": "A", "S-3": "A", "S-4": "A", "I": "A", "II": "A", "III": "B"}),
    (9, 15, {"S-1": "A", "S-2": "A", "S-3": "A", "S-4": "A", "I": "A", "II": "B", "III": "C"}),
    (16, 25, {"S-1": "A", "S-2": "A", "S-3": "B", "S-4": "B", "I": "B", "II": "C", "III": "D"}),
    (26, 50, {"S-1": "A", "S-2": "B", "S-3": "B", "S-4": "C", "I": "C", "II": "D", "III": "E"}),
    (51, 90, {"S-1": "B", "S-2": "B", "S-3": "C", "S-4": "C", "I": "C", "II": "E", "III": "F"}),
    (91, 150, {"S-1": "B", "S-2": "B", "S-3": "C", "S-4": "D", "I": "D", "II": "F", "III": "G"}),
    (151, 280, {"S-1": "B", "S-2": "C", "S-3": "D", "S-4": "E", "I": "E", "II": "G", "III": "H"}),
    (281, 500, {"S-1": "B", "S-2": "C", "S-3": "D", "S-4": "E", "I": "F", "II": "H", "III": "J"}),
    (501, 1200, {"S-1": "C", "S-2": "C", "S-3": "E", "S-4": "F", "I": "G", "II": "J", "III": "K"}),
    (1201, 3200, {"S-1": "C", "S-2": "D", "S-3": "E", "S-4": "G", "I": "H", "II": "K", "III": "L"}),
    (3201, 10000, {"S-1": "C", "S-2": "D", "S-3": "F", "S-4": "G", "I": "J", "II": "L", "III": "M"}),
    (10001, 35000, {"S-1": "C", "S-2": "D", "S-3": "F", "S-4": "H", "I": "K", "II": "M", "III": "N"}),
    (35001, 150000, {"S-1": "D", "S-2": "E", "S-3": "G", "S-4": "J", "I": "L", "II": "N", "III": "P"}),
    (150001, 500000, {"S-1": "D", "S-2": "E", "S-3": "G", "S-4": "J", "I": "M", "II": "P", "III": "Q"}),
    (500001, None, {"S-1": "D", "S-2": "E", "S-3": "H", "S-4": "K", "I": "N", "II": "Q", "III": "R"}),
]

CODE_LETTERS: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R"
]

SAMPLE_SIZES_NORMAL: Dict[str, int] = {
    "A": 2, "B": 3, "C": 5, "D": 8, "E": 13, "F": 20, "G": 32, "H": 50,
    "J": 80, "K": 125, "L": 200, "M": 315, "N": 500, "P": 800, "Q": 1250, "R": 2000,
}

# GB/T 2828.1-2012 表 2-C 放宽检验样本量（降 2 档，约正常样本量的 40%）
SAMPLE_SIZES_REDUCED: Dict[str, int] = {
    "A": 2, "B": 2, "C": 2, "D": 3, "E": 5, "F": 8, "G": 13, "H": 20,
    "J": 32, "K": 50, "L": 80, "M": 125, "N": 200, "P": 315, "Q": 500, "R": 800,
}

# 标准 AQL 优先数系列 (R5)
STANDARD_AQLS: List[float] = [
    0.010, 0.015, 0.025, 0.040, 0.065, 0.10, 0.15, 0.25,
    0.40, 0.65, 1.0, 1.5, 2.5, 4.0, 6.5, 10.0,
]

# GB/T 2828.1-2012 / ISO 2859-1:1999 主表对角线不变量 d = row_idx + col_idx
# 值: (Ac, Re) 或箭头方向 "DOWN" / "UP"
_NORMAL_DIAGONAL: Dict[int, object] = {
    14: (0, 1),
    15: "UP",
    16: "DOWN",
    17: (1, 2),
    18: (2, 3),
    19: (3, 4),
    20: (5, 6),
    21: (7, 8),
    22: (10, 11),
    23: (14, 15),
    24: (21, 22),
}

_TIGHTENED_DIAGONAL: Dict[int, object] = {
    15: (0, 1),
    16: "UP",
    17: "DOWN",
    18: (1, 2),
    19: (2, 3),
    20: (3, 4),
    21: (5, 6),
    22: (8, 9),
    23: (12, 13),
    24: (18, 19),
}

# ISO 2859-1:1999 / GB/T 2828.1-2012 表 2-C 放宽检验（统一 Re = Ac + 1）
_REDUCED_DIAGONAL: Dict[int, object] = {
    14: (0, 1),
    15: "UP",
    16: "DOWN",
    17: (1, 2),
    18: (1, 2),
    19: (2, 3),
    20: (3, 4),
    21: (5, 6),
    22: (6, 7),
    23: (8, 9),
    24: (10, 11),
}


# GB/T 2828.1-2012 第 9.3.3.2 条：正常检验 Ac >= 2 时，AQL 收严一档对应的参考接收数
# （来自表 2-A 相邻左列 d-1，用于判定是否 +3 分或归零）
_NEXT_STRICTER_AC_FOR_SCORE: Dict[int, int] = {
    2: 1,
    3: 2,
    5: 3,
    7: 5,
    10: 7,
    14: 10,
    21: 14,
}


@dataclass
class AQLSamplingPlan:
    lot_size: int
    inspection_level: str
    severity: str
    aql: float
    initial_code_letter: str
    effective_code_letter: str
    sample_size: int
    ac: int
    re: int
    is_100pct_inspection: bool
    arrow_followed: str
    producer_risk_alpha_pct: float
    lq_10pct_defect_rate_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


# GB/T 2828.1-2012 第 9.3.3.2 条：正常检验 Ac >= 2 时，AQL 收严一档对应的参考接收数
# （来自表 2-A 相邻左列 d-1，用于判定是否 +3 分或归零）
_NEXT_STRICTER_AC_FOR_SCORE: Dict[int, int] = {
    2: 1,
    3: 2,
    5: 3,
    7: 5,
    10: 7,
    14: 10,
    21: 14,
}


@dataclass
class AQLLotDecision:
    plan: AQLSamplingPlan
    defectives: int
    decision: str          # "ACCEPT" / "REJECT"
    observed_defect_rate_pct: float
    observed_ppm: float
    note: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["plan"] = self.plan.to_dict()
        return d


def get_sample_code_letter(lot_size: int, level: str = "II") -> str:
    """按 GB/T 2828.1-2012 表 1 检索样本量字码。"""
    if lot_size < 2:
        raise ValueError(f"批量 lot_size 必须 >= 2（收到 {lot_size}）。")
    lv = level.strip().upper()
    valid_levels = {"S-1", "S-2", "S-3", "S-4", "I", "II", "III"}
    if lv not in valid_levels:
        raise ValueError(f"无效检验水平 '{level}'，支持: {sorted(valid_levels)}")
    for lo, hi, mapping in LOT_SIZE_TABLE:
        if lot_size >= lo and (hi is None or lot_size <= hi):
            return mapping[lv]
    return "R"


def _resolve_aql_index(aql: float) -> Tuple[int, float]:
    """校验并返回标准 AQL 序列索引。"""
    for idx, val in enumerate(STANDARD_AQLS):
        if abs(aql - val) / val < 1e-6:
            return idx, val
    raise ValueError(f"AQL={aql} 不在 GB/T 2828.1 标准优先数系列中，支持: {STANDARD_AQLS}")


def calc_lq_10pct(sample_size: int, ac: int) -> float:
    """计算使用方风险质量 LQ (Pa = 10% 时的批不合格品率, 百分比)。"""
    if sample_size <= 0:
        return 0.0
    if ac >= sample_size:
        return 100.0

    def obj(p: float) -> float:
        return float(stats.binom.cdf(ac, sample_size, p) - 0.10)

    if obj(1e-9) < 0:
        return 0.0
    if obj(1.0 - 1e-9) > 0:
        return 100.0
    root = optimize.brentq(obj, 1e-9, 1.0 - 1e-9, xtol=1e-9)
    return round(float(root) * 100.0, 4)


def get_sampling_plan(
    lot_size: int,
    aql: float = 0.65,
    level: str = "II",
    severity: str = "normal",
) -> AQLSamplingPlan:
    """
    检索 GB/T 2828.1-2012 一次抽样方案（自动处理上下箭头及 n >= N 全检截断）。

    参数
    ----
    lot_size : int
        交验批量 N（>= 2）
    aql : float
        接收质量限（如 0.25, 0.40, 0.65, 1.0, 1.5, 2.5, 4.0）
    level : str
        检验水平（默认 "II"，可选 S-1~S-4, I, II, III）
    severity : str
        检验严格度："normal"（正常） / "tightened"（加严） / "reduced"（放宽）
    """
    sev = severity.strip().lower()
    if sev not in ("normal", "tightened", "reduced"):
        raise ValueError("severity 必须为 'normal', 'tightened' 或 'reduced'")

    init_code = get_sample_code_letter(lot_size, level)
    r = CODE_LETTERS.index(init_code)
    c, std_aql = _resolve_aql_index(aql)

    if sev == "normal":
        diag_map = _NORMAL_DIAGONAL
        min_d, max_d = 14, 24
        size_table = SAMPLE_SIZES_NORMAL
    elif sev == "tightened":
        diag_map = _TIGHTENED_DIAGONAL
        min_d, max_d = 15, 24
        size_table = SAMPLE_SIZES_NORMAL
    else:
        diag_map = _REDUCED_DIAGONAL
        min_d, max_d = 14, 24
        size_table = SAMPLE_SIZES_REDUCED

    arrow = "NONE"
    d = r + c
    eff_r = r
    max_r = len(CODE_LETTERS) - 1

    if d < min_d:
        eff_r = min(max_r, min_d - c)
        arrow = "DOWN"
    elif d > max_d:
        eff_r = max(0, max_d - c)
        arrow = "UP"

    # 若落在箭头格（UP/DOWN），沿箭头追踪至首个有效 (Ac, Re)；若触及表顶/表底则反向就近取首个有效方案
    while True:
        eff_d = eff_r + c
        if eff_d < min_d:
            ac, re_num = diag_map[min_d]  # type: ignore[misc]
            break
        if eff_d > max_d:
            ac, re_num = diag_map[max_d]  # type: ignore[misc]
            break
        val = diag_map[eff_d]
        if isinstance(val, tuple):
            ac, re_num = val
            break
        if val == "UP":
            if eff_r > 0:
                eff_r -= 1
                arrow = "UP"
            else:
                # 已在表顶字码 A 无法继续上移，按标准表向下追踪至首个有效方案（如 A@AQL10.0 -> C: 1/2）
                while eff_r < max_r and not isinstance(diag_map.get(eff_r + c), tuple):
                    eff_r += 1
                arrow = "DOWN"
                ac, re_num = diag_map[min(max_d, eff_r + c)]  # type: ignore[misc]
                break
        else:  # "DOWN"
            if eff_r < max_r:
                eff_r += 1
                arrow = "DOWN"
            else:
                while eff_r > 0 and not isinstance(diag_map.get(eff_r + c), tuple):
                    eff_r -= 1
                arrow = "UP"
                ac, re_num = diag_map[max(min_d, eff_r + c)]  # type: ignore[misc]
                break

    eff_code = CODE_LETTERS[eff_r]
    raw_n = size_table[eff_code]

    # GB/T 2828.1 第 11.1 条：若样本量 >= 批量，实施 100% 检验
    is_100pct = raw_n >= lot_size
    final_n = lot_size if is_100pct else raw_n
    # 防御性保护：极端小批量配超大 AQL 时，确保 Ac < final_n 且 Re = Ac + 1
    if ac >= final_n:
        ac = max(0, final_n - 1)
        re_num = ac + 1

    p_aql = std_aql / 100.0
    pa_at_aql = float(stats.binom.cdf(ac, final_n, p_aql))
    alpha_pct = round((1.0 - pa_at_aql) * 100.0, 2)
    lq_pct = calc_lq_10pct(final_n, ac)

    return AQLSamplingPlan(
        lot_size=int(lot_size),
        inspection_level=level.strip().upper(),
        severity=sev,
        aql=std_aql,
        initial_code_letter=init_code,
        effective_code_letter=eff_code,
        sample_size=int(final_n),
        ac=int(ac),
        re=int(re_num),
        is_100pct_inspection=bool(is_100pct),
        arrow_followed=arrow,
        producer_risk_alpha_pct=alpha_pct,
        lq_10pct_defect_rate_pct=lq_pct,
    )


def evaluate_lot(
    lot_size: int,
    defectives: int,
    aql: float = 0.65,
    level: str = "II",
    severity: str = "normal",
) -> AQLLotDecision:
    """对单批交验来料执行 AQL 抽样接收/拒收判定。"""
    if defectives < 0:
        raise ValueError("defectives 不能为负数")
    plan = get_sampling_plan(lot_size=lot_size, aql=aql, level=level, severity=severity)
    if defectives > plan.sample_size:
        raise ValueError(f"不合格品数 ({defectives}) 不能大于样本量 ({plan.sample_size})")

    decision = "ACCEPT" if defectives <= plan.ac else "REJECT"
    obs_rate = defectives / plan.sample_size
    obs_ppm = round(obs_rate * 1e6, 1)
    note = (
        f"字码 {plan.initial_code_letter}->{plan.effective_code_letter}, "
        f"抽检 n={plan.sample_size} (Ac={plan.ac}, Re={plan.re}), "
        f"检出 d={defectives} -> {'接收' if decision == 'ACCEPT' else '拒收(退货/挑选并开立8D)'}"
    )
    return AQLLotDecision(
        plan=plan,
        defectives=int(defectives),
        decision=decision,
        observed_defect_rate_pct=round(obs_rate * 100.0, 3),
        observed_ppm=obs_ppm,
        note=note,
    )


def evaluate_switching_rules(
    lot_accepted_history: List[bool],
    initial_severity: str = "normal",
    reduced_threshold: int = 10,
) -> Dict:
    """
    GB/T 2828.1-2012 第 9.3 & 9.4 条转移规则状态机：
    - 正常 -> 加严：连续 <= 5 批中有 2 批不接收
    - 加严 -> 正常：连续 5 批获接收
    - 加严 -> 暂停检验（STOP_SHIPMENT）：在加严检验下累计 5 批不接收（第 9.4 条）
    - 正常 -> 放宽：连续 10 批获接收（简化稳定判据）
    - 放宽 -> 正常：任 1 批不接收即刻恢复正常检验
    """
    sev = initial_severity.strip().lower()
    if sev not in ("normal", "tightened", "reduced"):
        raise ValueError("initial_severity 必须为 'normal', 'tightened' 或 'reduced'")

    history_log = []
    normal_window: List[bool] = []
    consec_accept = 0
    tightened_reject_cum = 0
    discontinued = False

    for idx, accepted in enumerate(lot_accepted_history, start=1):
        prev_sev = sev
        event = "保持"

        if discontinued:
            event = "已暂停检验（需供应商完成8D整改并重审后恢复）"
            history_log.append({
                "lot_index": idx, "accepted": bool(accepted),
                "severity_before": prev_sev, "severity_after": "discontinued", "event": event,
            })
            continue

        if sev == "normal":
            normal_window.append(bool(accepted))
            if len(normal_window) > 5:
                normal_window.pop(0)
            consec_accept = consec_accept + 1 if accepted else 0

            # 正常 -> 加严：连续 <= 5 批中 2 批拒收
            if sum(1 for ok in normal_window if not ok) >= 2:
                sev = "tightened"
                normal_window.clear()
                consec_accept = 0
                tightened_reject_cum = 0
                event = "正常 -> 加严（连续<=5批内2批拒收）"
            elif consec_accept >= reduced_threshold:
                sev = "reduced"
                normal_window.clear()
                consec_accept = 0
                event = f"正常 -> 放宽（连续{reduced_threshold}批获接收）"

        elif sev == "tightened":
            if accepted:
                consec_accept += 1
                if consec_accept >= 5:
                    sev = "normal"
                    consec_accept = 0
                    tightened_reject_cum = 0
                    normal_window.clear()
                    event = "加严 -> 正常（连续5批获接收）"
            else:
                consec_accept = 0
                tightened_reject_cum += 1
                if tightened_reject_cum >= 5:
                    discontinued = True
                    sev = "discontinued"
                    event = "加严 -> 暂停检验 STOP_SHIPMENT（加严下累计5批拒收，触发8D）"

        elif sev == "reduced":
            if not accepted:
                sev = "normal"
                consec_accept = 0
                normal_window = [False]
                event = "放宽 -> 正常（出现拒收批，立即恢复正常检验）"

        history_log.append({
            "lot_index": idx,
            "accepted": bool(accepted),
            "severity_before": prev_sev,
            "severity_after": sev,
            "event": event,
        })

    return {
        "initial_severity": initial_severity,
        "final_severity": sev,
        "discontinued": discontinued,
        "total_lots": len(lot_accepted_history),
        "accepted_lots": sum(1 for x in lot_accepted_history if x),
        "rejected_lots": sum(1 for x in lot_accepted_history if not x),
        "transitions": [h for h in history_log if h["event"] != "保持"],
        "trace": history_log,
    }


def update_switching_score(current_score: int, ac: int, defectives: int) -> Tuple[int, str]:
    """
    GB/T 2828.1-2012 (ISO 2859-1:1999) 第 9.3.3.2 条：一次抽样转移得分计算。

    规则：
    - 当 Ac >= 2：若把 AQL 收严一档仍可接收（d <= stricter_ac），得分 +3；否则归零。
    - 当 Ac = 0 或 1：若该批接收（d <= Ac），得分 +2；否则归零。
    - 累计得分 >= 30（且生产稳定、负责部门批准）时，可由正常检验转入放宽检验。
    """
    if ac >= 2:
        stricter_ac = _NEXT_STRICTER_AC_FOR_SCORE.get(ac, max(0, ac - 1))
        if defectives <= stricter_ac:
            return current_score + 3, f"+3（Ac={ac}>=2 且 d={defectives}<=加严一档Ac={stricter_ac}）"
        return 0, f"归零（Ac={ac}>=2 但 d={defectives}>加严一档Ac={stricter_ac}）"
    else:
        if defectives <= ac:
            return current_score + 2, f"+2（Ac={ac}<=1 且接收 d={defectives}）"
        return 0, f"归零（Ac={ac}<=1 且拒收 d={defectives}）"


def simulate_aql_inspection(
    lots: List[Dict],
    aql: float = 0.65,
    level: str = "II",
    initial_severity: str = "normal",
    allow_reduced: bool = True,
) -> Dict:
    """
    GB/T 2828.1-2012 完整动态逐批抽检与转移状态机（含正统转移得分 >= 30 规则）。

    参数
    ----
    lots : list of dict
        每批包含 {"lot_size": int, "defectives": int, 可选 "lot_id": str}
        （若某批在动态严格度下样本量变化，请保证 defectives <= 当前样本量）
    aql : float
        接收质量限 AQL
    level : str
        检验水平（默认 "II"）
    initial_severity : str
        初始严格度（默认 "normal"）
    allow_reduced : bool
        是否允许满足转移得分 >= 30 时自动转入放宽检验（默认 True）
    """
    sev = initial_severity.strip().lower()
    if sev not in ("normal", "tightened", "reduced"):
        raise ValueError("initial_severity 必须为 'normal', 'tightened' 或 'reduced'")

    switching_score = 0
    normal_window: List[bool] = []
    tightened_consec_accept = 0
    tightened_reject_cum = 0
    discontinued = False

    trace = []
    for idx, item in enumerate(lots, start=1):
        lot_id = item.get("lot_id", f"LOT-{idx:03d}")
        lot_size = int(item["lot_size"])
        defectives = int(item["defectives"])
        prev_sev = sev

        if discontinued:
            trace.append({
                "lot_index": idx, "lot_id": lot_id, "lot_size": lot_size,
                "severity_used": "discontinued", "sample_size": 0, "ac": 0, "re": 0,
                "defectives": defectives, "decision": "STOPPED",
                "switching_score": 0, "score_note": "已暂停检验",
                "severity_after": "discontinued", "event": "暂停检验中（需完成8D整改重审）",
            })
            continue

        dec = evaluate_lot(lot_size=lot_size, defectives=defectives, aql=aql, level=level, severity=sev)
        accepted = dec.decision == "ACCEPT"
        event = "保持"
        score_note = "-"

        if sev == "normal":
            normal_window.append(accepted)
            if len(normal_window) > 5:
                normal_window.pop(0)
            switching_score, score_note = update_switching_score(switching_score, dec.plan.ac, defectives)

            if sum(1 for ok in normal_window if not ok) >= 2:
                sev = "tightened"
                normal_window.clear()
                switching_score = 0
                tightened_consec_accept = 0
                tightened_reject_cum = 0
                event = "正常 -> 加严（连续<=5批内2批拒收）"
            elif allow_reduced and switching_score >= 30:
                sev = "reduced"
                normal_window.clear()
                event = f"正常 -> 放宽（转移得分={switching_score} >= 30）"

        elif sev == "tightened":
            switching_score = 0
            if accepted:
                tightened_consec_accept += 1
                if tightened_consec_accept >= 5:
                    sev = "normal"
                    tightened_consec_accept = 0
                    tightened_reject_cum = 0
                    normal_window.clear()
                    event = "加严 -> 正常（连续5批获接收）"
            else:
                tightened_consec_accept = 0
                tightened_reject_cum += 1
                if tightened_reject_cum >= 5:
                    discontinued = True
                    sev = "discontinued"
                    event = "加严 -> 暂停检验 STOP_SHIPMENT（加严下累计5批拒收，第9.4条）"

        elif sev == "reduced":
            if not accepted:
                sev = "normal"
                switching_score = 0
                normal_window = [False]
                event = "放宽 -> 正常（出现拒收批，立即恢复正常检验）"

        trace.append({
            "lot_index": idx,
            "lot_id": lot_id,
            "lot_size": lot_size,
            "severity_used": prev_sev,
            "sample_size": dec.plan.sample_size,
            "ac": dec.plan.ac,
            "re": dec.plan.re,
            "defectives": defectives,
            "decision": dec.decision,
            "switching_score": switching_score,
            "score_note": score_note,
            "severity_after": sev,
            "event": event,
        })

    return {
        "aql": aql,
        "level": level,
        "initial_severity": initial_severity,
        "final_severity": sev,
        "final_switching_score": switching_score,
        "discontinued": discontinued,
        "total_lots": len(lots),
        "accepted_lots": sum(1 for r in trace if r["decision"] == "ACCEPT"),
        "rejected_lots": sum(1 for r in trace if r["decision"] == "REJECT"),
        "transitions": [r for r in trace if r["event"] != "保持"],
        "trace": trace,
    }


def calc_oc_curve(
    plan: AQLSamplingPlan,
    p_max: Optional[float] = None,
    n_points: int = 120,
) -> Dict[str, List[float]]:
    """计算精确二项分布 OC 曲线（批不合格品率 p% vs 接收概率 Pa%）。"""
    if p_max is None:
        p_max = max(plan.lq_10pct_defect_rate_pct * 1.4 / 100.0, plan.aql * 4.0 / 100.0)
        p_max = min(max(p_max, 0.05), 0.50)
    p_grid = np.linspace(0.0, p_max, n_points)
    pa_grid = stats.binom.cdf(plan.ac, plan.sample_size, p_grid)
    return {
        "defect_rate_pct": [round(float(p * 100.0), 4) for p in p_grid],
        "acceptance_prob_pct": [round(float(pa * 100.0), 3) for pa in pa_grid],
    }
