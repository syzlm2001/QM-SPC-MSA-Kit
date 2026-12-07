"""
qmkit - 工业质量工程自动化分析核心包 (v2.0)

遵循标准：
- AIAG MSA 第 4 版（均值-极差法、双因素 ANOVA 方差分析法、计数型 Kappa）
- AIAG SPC 第 2 版（Xbar-R / Xbar-S / I-MR、8 条 Nelson 判异规则、Cp/Cpk/Pp/Ppk、ISO 22514-2 非正态 Clements 法）
- AIAG-VDA FMEA 第 1 版（行动优先级 AP 自动查表与防错校验）
"""

__version__ = "2.0.0"

from . import constants, data_gate, benchmarks, msa, spc, qc7, fmea_ppap, report

__all__ = [
    "__version__",
    "constants",
    "data_gate",
    "benchmarks",
    "msa",
    "spc",
    "qc7",
    "fmea_ppap",
    "report",
]
