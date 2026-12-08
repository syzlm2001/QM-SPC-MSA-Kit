"""
qmkit - 工业质量工程自动化分析核心包 (v2.2)

遵循标准：
- AIAG MSA 第 4 版（均值-极差法、双因素 ANOVA 方差分析法、计数型 Kappa）
- AIAG SPC 第 2 版（Xbar-R / Xbar-S / I-MR、8 条 Nelson 判异规则、Cp/Cpk/Pp/Ppk、ISO 22514-2 非正态 Clements 法）
- AIAG-VDA FMEA 第 1 版（行动优先级 AP 自动查表与防错校验）
- GB/T 2828.1-2012 / ISO 2859-1（计数调整型一次抽样、正常/加严/放宽转移规则、OC 曲线）
- SQLite QMS 供应商质量台账与分析型 SQL 引擎（PPM / LAR% / Cpk 滑动窗口监控 / 8D 超期联查）
- IATF 16949 实战案例引擎（UCI SECOM 590 维传感器筛查 + 8D + AIAG-VDA PFMEA + 控制计划 CP + SIP）
"""

__version__ = "2.2.0"

from . import constants, data_gate, benchmarks, msa, spc, qc7, fmea_ppap, aql, qms_db, secom_case, report

__all__ = [
    "__version__",
    "constants",
    "data_gate",
    "benchmarks",
    "msa",
    "spc",
    "qc7",
    "fmea_ppap",
    "aql",
    "qms_db",
    "secom_case",
    "report",
]
