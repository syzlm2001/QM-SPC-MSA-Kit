"""
qmkit/data_gate.py
Gate 0 · 工业原始数据清洗与合规审计门控。

核心工程原则（区别于普通通用数据清洗）：
1. 严禁用统计学 3σ/IQR 盲目删除“离群点”——因为真实制程超差点正是 SPC 要报警抓出来的异常！
2. 仅基于“工程物理合理边界”（默认公差带外扩 5 倍，或显式指定的物理上下限）隔离明显的录入错录（如小数点错位 10.00 -> 100.0、负数尺寸），
   并将其放入 quarantine_df + 记录完整行号审计日志，确保真实不良品 100% 保留给下游 SPC 报警！
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple
import os
import numpy as np
import pandas as pd


@dataclass
class GateAuditItem:
    level: str        # INFO / WARN / BLOCK
    category: str     # 缺失值 / 类型异常 / 重复记录 / 极端错录 / 时间乱序
    count: int
    message: str
    row_indices: List[Any] = field(default_factory=list)


@dataclass
class DataGateResult:
    passed: bool
    raw_rows: int
    clean_rows: int
    quarantined_rows: int
    clean_df: pd.DataFrame
    quarantine_df: pd.DataFrame
    audit_log: List[GateAuditItem] = field(default_factory=list)

    def to_summary_dict(self) -> dict:
        return {
            "passed": self.passed,
            "raw_rows": self.raw_rows,
            "clean_rows": self.clean_rows,
            "quarantined_rows": self.quarantined_rows,
            "retention_rate_pct": round(self.clean_rows / self.raw_rows * 100, 2) if self.raw_rows > 0 else 0.0,
            "audit_items": [
                {
                    "level": item.level,
                    "category": item.category,
                    "count": item.count,
                    "message": item.message,
                }
                for item in self.audit_log
            ],
        }


def load_tabular_file(file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    """通用读取 CSV（自动兼容 utf-8-sig / utf-8 / gbk）或 Excel (.xlsx/.xls)。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(file_path, sheet_name=sheet_name or 0)
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(file_path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解码文件 {file_path}，请确认编码格式。")


def run_data_gate(
    df: pd.DataFrame,
    value_col: str,
    required_cols: Optional[List[str]] = None,
    usl: Optional[float] = None,
    lsl: Optional[float] = None,
    physical_bounds: Optional[Tuple[float, float]] = None,
    tol_expand_factor: float = 5.0,
    order_col: Optional[str] = None,
    drop_exact_duplicates: bool = True,
    max_quarantine_ratio: float = 0.20,
) -> DataGateResult:
    """
    执行 Gate 0 工业数据清洗与合规门控。

    参数:
        df: 原始 DataFrame
        value_col: 关键质量特性（CTQ）数值列名
        required_cols: 额外必须存在的列名列表
        usl, lsl: 图纸规格上下限（用于推算工程物理合理区间，防止误删真实超差品）
        physical_bounds: 显式指定物理上下限 (min_ok, max_ok)，优先级高于 tol_expand_factor
        tol_expand_factor: 当提供 USL/LSL 时，物理错录判定边界 = [LSL - k*Tol, USL + k*Tol]（默认 k=5）
        order_col: 时间戳或子组顺序列名（检测乱序并按序规范化）
        drop_exact_duplicates: 是否剔除完全重复的冗余行
        max_quarantine_ratio: 隔离脏数据占比超过此阈值时判定 Gate 0 拦截 (passed=False)
    """
    audit_log: List[GateAuditItem] = []
    work = df.copy()
    raw_rows = len(work)

    # 1. 必选列存在性检查
    check_cols = [value_col] + (required_cols or [])
    missing_cols = [c for c in check_cols if c not in work.columns]
    if missing_cols:
        raise KeyError(f"缺少必要数据列: {missing_cols}，当前列为: {list(work.columns)}")

    quarantine_parts: List[pd.DataFrame] = []

    def _quarantine(mask: pd.Series, category: str, level: str, msg_tpl: str):
        nonlocal work
        cnt = int(mask.sum())
        if cnt > 0:
            bad = work[mask].copy()
            bad["_quarantine_reason"] = category
            quarantine_parts.append(bad)
            idxs = [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in bad.index.tolist()[:20]]
            audit_log.append(GateAuditItem(level=level, category=category, count=cnt,
                                           message=msg_tpl.format(cnt=cnt), row_indices=idxs))
            work = work[~mask].copy()

    # 2. 完全重复行检查（仅在包含多列标识/上下文信息时执行，防止单列纯测量值误删相同读数）
    if drop_exact_duplicates and len(work.columns) > 1:
        dup_mask = work.duplicated(keep="first")
        _quarantine(dup_mask, "完全重复记录", "WARN", "检测到 {cnt} 条完全重复录入行，已去重隔离保留首条。")

    # 3. 数值类型清洗（先去前后空白，再尝试转浮点，识别无法解析的脏字符串如 "待测" / "ERR"）
    raw_series = work[value_col]
    raw_na_mask = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
    _quarantine(raw_na_mask, "关键指标缺失", "WARN", "关键特性列存在 {cnt} 条空值/缺失记录，已隔离。")

    numeric_series = pd.to_numeric(work[value_col], errors="coerce")
    bad_type_mask = numeric_series.isna()
    _quarantine(bad_type_mask, "非数值脏字符", "WARN", "检测到 {cnt} 条无法解析为数值的非法字符记录（如误填文字/单位），已隔离。")
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")

    # 4. 工程物理合理区间检查（仅拦截极端错录，严禁误删真实超差异常！）
    lo_phys, hi_phys = None, None
    if physical_bounds is not None:
        lo_phys, hi_phys = physical_bounds
    elif usl is not None and lsl is not None and usl > lsl:
        tol = usl - lsl
        lo_phys = lsl - tol_expand_factor * tol
        hi_phys = usl + tol_expand_factor * tol

    if lo_phys is not None and hi_phys is not None:
        typo_mask = (work[value_col] < lo_phys) | (work[value_col] > hi_phys)
        _quarantine(
            typo_mask,
            "极端录入错录",
            "WARN",
            f"检测到 {{cnt}} 条超出工程物理合理范围 [{lo_phys:.4f}, {hi_phys:.4f}] 的极端错录（如小数点错位），已隔离；真实制程超差件已全部保留。"
        )

        # 统计并明确记录被保留的真实超差件数（体现专业质量审计意识）
        if usl is not None and lsl is not None:
            real_ooc = int(((work[value_col] < lsl) | (work[value_col] > usl)).sum())
            if real_ooc > 0:
                audit_log.append(GateAuditItem(
                    level="INFO",
                    category="真实超差保留",
                    count=real_ooc,
                    message=f"保留 {real_ooc} 条超出图纸规格 [{lsl}, {usl}] 的真实制程异常点，交由下游 SPC 判异与 8D 归因。"
                ))

    # 5. 时间/子组顺序单调性检查
    if order_col is not None and order_col in work.columns and len(work) > 1:
        is_monotonic = work[order_col].is_monotonic_increasing
        if not is_monotonic:
            work = work.sort_values(by=order_col, kind="mergesort")
            audit_log.append(GateAuditItem(
                level="WARN",
                category="顺序乱序校正",
                count=len(work),
                message=f"检测到顺序基准列 '{order_col}' 存在乱序，已按稳定排序重排以保障 SPC 时间序列准确性。"
            ))

    quarantine_df = pd.concat(quarantine_parts, ignore_index=False) if quarantine_parts else pd.DataFrame()
    clean_df = work.reset_index(drop=True)
    q_rows = len(quarantine_df)
    ratio = q_rows / raw_rows if raw_rows > 0 else 1.0

    passed = (len(clean_df) > 0) and (ratio <= max_quarantine_ratio)
    if not passed:
        audit_log.append(GateAuditItem(
            level="BLOCK",
            category="门控拦截",
            count=q_rows,
            message=f"脏数据隔离占比达 {ratio*100:.1f}%（超过上限 {max_quarantine_ratio*100:.0f}%），建议核查原始采集系统后再分析！"
        ))
    elif not audit_log:
        audit_log.append(GateAuditItem(
            level="INFO",
            category="数据体检通过",
            count=len(clean_df),
            message=f"全部 {len(clean_df)} 条记录完整、格式合规、无极端错录，Gate 0 绿灯放行。"
        ))

    return DataGateResult(
        passed=passed,
        raw_rows=raw_rows,
        clean_rows=len(clean_df),
        quarantined_rows=q_rows,
        clean_df=clean_df,
        quarantine_df=quarantine_df,
        audit_log=audit_log,
    )
