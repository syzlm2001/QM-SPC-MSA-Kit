# QM-SPC-MSA-Kit (`qmkit v2.0`) · 工业质量工程全闭环分析系统

> 严格遵循 **AIAG MSA 第 4 版**、**AIAG SPC 第 2 版**、**ISO 22514-2** 与 **AIAG-VDA FMEA 第 1 版** 标准的 Python 工程化质量分析包，打通 **Gate 0 脏数据清洗 → Gate 1 MSA 双引擎 → Gate 2 SPC 多图型与正态门控 → Gate 3 QC7 统计归因 → Gate 4 8D-D7 回写 PFMEA(AP) 与 PPAP 等级 3 准入评审** 端到端闭环。

---

## 1. 系统闭环架构（Gate 0 → Gate 4）

```text
原始工厂 CSV / Excel（含缺失/错录/乱序）
  │
  ▼ [Gate 0 · data_gate.py] 物理边界隔离极端错录，100% 保留真实制程超差，输出审计日志
  │
  ▼ [Gate 1 · msa.py] 计量型 ANOVA(对标Minitab) + 均值极差法 + 计数型 Kappa(漏判/误判率)
  │                   └─ 红灯(%GR&R>30%)直接拦截，禁止下游盲算 Cpk / PPAP！
  ▼ [Gate 2 · spc.py] 前置 Anderson-Darling/Shapiro-Wilk 正态检验（非正态自动切 Clements + Box-Cox）
  │                   Phase I 建限受控校验 → Phase II 实时监控（Xbar-R / Xbar-S / I-MR · 8条 Nelson 规则）
  ▼ [Gate 3 · qc7.py] 柏拉图(80%关键少数) + 层别法(ANOVA/Kruskal-Wallis p值) + 散布图反推 D5 警戒阈值
  │
  ▼ [Gate 4 · fmea_ppap.py] AIAG-VDA 新版 AP 自动查表（严禁未改设计降 S 防错校验） + PPAP 等级 3 准入评审
  │
  ▼ [report.py / cli.py / webapp.py] 一键输出高清图表、闭环 HTML 报告与本地交互式 Web 工作台
```

---

## 2. 权威精度对标（`pytest` 20/20 全绿、零警告）

| 权威标准数据集 | 验证算法 | 核心指标精确对标 |
| :--- | :--- | :--- |
| **AIAG MSA 第 4 版官方 90 点算例** | 均值-极差法 | `EV=0.20186`, `AV=0.22967`, `%GR&R=26.68%`, `ndc=5` |
| **AIAG MSA 第 4 版官方 90 点算例** | 双因素 ANOVA（Minitab 规则） | `SS_Part=88.3619`, 交互项 `p=0.9741` 自动合并, `%GR&R=27.86%`, `%Contrib=7.76%`, `ndc=4` |
| **Montgomery 汽车活塞环 125 点算例** | `Xbar-R` + 过程能力 | `CL_X=74.00118`, `UCL_X=74.0146`, `LCL_X=73.9878`, `Cp=1.668`, `Cpk=1.629` |
| **UCI SECOM 半导体公开产线（1,567 批）** | Gate 0 + 非正态双兜底 + 层别显著性 | 真实隔离 10 条脏数据（6缺失+4毛刺）；Pass/Fail `p=5.4e-5`；Box-Cox 恢复正态 |
| **AIAG-VDA FMEA AP & PPAP 门控** | AP 查表 + 真实集成校验 | 消除 RPN 乘积悖论；拦截全检降 S；真实黄灯 MSA (`27.86%`) 精准命中 `INTERIM` |

---

## 3. 内置三大实战场景

1. **主案例 · 汽车精密制造**（`outputs/auto_connector/Auto_Closed_Loop_Report.html`）：新能源车高压连接器塑胶外壳（CTQ 孔径 `10.00 ± 0.05 mm`），覆盖 Gate 0 脏数据隔离 → MSA 整改闭环 → Phase I 严格受控正态 `Xbar-R` → Phase II 3# 机夜班漂移预警 → 散布图反推模温停机阈值 → 8D-D7 回写 PFMEA(AP: `H→L`) → PPAP 等级 3 准入评审。
2. **副案例 · 食品/包材破坏性抽检**（`outputs/food_packaging/Food_Closed_Loop_Report.html`）：低温乳品杯盖热封强度（单值 `I-MR` + 单边下限 `LSL = 18.0 N`）+ 50 样品 × 3 人 × 2 轮封口外观目检计数型 `Kappa` 与漏判率分析。
3. **真实公开工业集 · UCI SECOM 半导体产线**（`outputs/uci_secom_real/UCI_SECOM_Real_Report.html`）：直接从 UCI 官方仓库拉取 **1,567 批次 × 590 维真实晶圆传感器数据**，筛选关键传感器 `Sensor_477`，完整验证真实脏数据清洗 + A-D 非正态门控 + ISO 22514-2 Clements 与 Box-Cox 恢复正态 + Pass/Fail 良率显著性归因。

---

## 4. 实测分析图表预览

| 汽车精密件 · Phase I/II `Xbar-R` 与能力分析 | 汽车精密件 · QC7 柏拉图 / 层别 / 回归警戒线 |
| :---: | :---: |
| ![Auto SPC](outputs/auto_connector/02_spc_xbar_r.png) | ![Auto QC7](outputs/auto_connector/03_qc7_rca.png) |

| UCI SECOM 公开半导体产线（1,567 批）· 非正态 `I-MR` 监控 | 食品包材破坏性抽检 · 单边 `I-MR` 监控 |
| :---: | :---: |
| ![SECOM SPC](outputs/uci_secom_real/01_secom_imr.png) | ![Food SPC](outputs/food_packaging/01_spc_imr.png) |

---

## 5. 快速运行

```bash
# 1. 运行权威对标单元测试（20 项全绿）
python -m pytest

# 2. 一键生成三大场景数据、高清图表与闭环 HTML 报告
python run_all.py

# 3. 通用 CLI：分析任意外部 CSV 或 Excel (.xlsx) 文件
python cli.py --csv data/real_benchmark/montgomery_piston_rings.csv --val Diameter_mm --subgroup Subgroup --usl 74.05 --lsl 73.95 --out outputs/custom

# 4. 启动零依赖本地交互式 Web 工作台（浏览器打开 http://127.0.0.1:8765）
python webapp.py
```

---

## 6. 目录结构

```text
QM-SPC-MSA-Kit/
├── qmkit/                      # 核心质量工程包
│   ├── constants.py            # AIAG MSA/SPC 常数表 + 对数 Gamma 精确 c4
│   ├── data_gate.py            # Gate 0 脏数据隔离与工程审计日志
│   ├── benchmarks.py           # AIAG MSA 90点 + Montgomery 活塞环 125点
│   ├── msa.py                  # Gate 1 均值极差法 + ANOVA + 计数型 Kappa
│   ├── spc.py                  # Gate 2 正态门控 + Clements/Box-Cox + Xbar-R/S/I-MR + 8条Nelson
│   ├── qc7.py                  # Gate 3 柏拉图 + 层别法显著性 + 回归警戒线反推
│   ├── fmea_ppap.py            # Gate 4 AIAG-VDA AP 防错校验 + PPAP 准入评审
│   └── report.py               # 统一图表与闭环 HTML 报告生成器
├── tests/                      # pytest 权威对标回归测试（20 tests）
├── scripts/
│   ├── generate_scenarios.py   # 汽车精密件 / 食品包材仿真数据生成
│   └── extract_secom.py        # UCI SECOM 公开半导体数据集提取脚本
├── cli.py                      # 通用命令行入口
├── webapp.py                   # 零依赖本地交互式 Web 工作台
├── run_all.py                  # 一键全流程入口
└── pyproject.toml
```
