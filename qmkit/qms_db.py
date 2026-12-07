"""
qmkit/qms_db.py
零外部依赖 SQLite QMS 供应商质量台账与分析型 SQL 引擎

核心设计：
1. 规范化 4 表关系模型（外键约束 + 复合索引）：
   - suppliers（供应商主档）
   - iqc_lots（来料 AQL 抽检与 Cpk/Ppk 批次台账，联动 qmkit.aql 自动查表判定）
   - capa_8d（8D 整改跟踪单）
   - ppap_records（PPAP 准入评审记录）
2. 4 组工业级分析型 SQL（CTE + 窗口函数 LAG / ROLLING AVG / RANK / 多表 LEFT JOIN）：
   - 供应商月度与累计 PPM / 批合格率 LAR% 排名
   - 连续批次 Cpk 退化与红线预警（< 1.33）
   - GB/T 2828.1 滑动 5 批拒收窗口（正常 -> 加严预警审计）
   - 超期 8D 整改 + PPAP 临时/拒收高风险供应商联查
3. 可视化看板（OC 曲线对比 + SQL 供应商 PPM 排行 + Cpk 退化追踪）与独立 HTML 报告
"""

from __future__ import annotations

import html
import os
import sqlite3
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import aql, data_gate

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


DDL_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id   TEXT PRIMARY KEY,
    supplier_name TEXT NOT NULL,
    category      TEXT NOT NULL,
    tier          TEXT NOT NULL CHECK (tier IN ('A', 'B', 'C')),
    status        TEXT NOT NULL DEFAULT 'ACTIVE'
);

CREATE TABLE IF NOT EXISTS iqc_lots (
    lot_id        TEXT PRIMARY KEY,
    supplier_id   TEXT NOT NULL,
    part_no       TEXT NOT NULL,
    inspect_date  TEXT NOT NULL,
    lot_size      INTEGER NOT NULL CHECK (lot_size >= 2),
    sample_size   INTEGER NOT NULL CHECK (sample_size >= 1),
    defectives    INTEGER NOT NULL CHECK (defectives >= 0),
    aql           REAL NOT NULL,
    severity      TEXT NOT NULL CHECK (severity IN ('normal', 'tightened', 'reduced')),
    ac            INTEGER NOT NULL,
    re            INTEGER NOT NULL,
    decision      TEXT NOT NULL CHECK (decision IN ('ACCEPT', 'REJECT')),
    cpk           REAL,
    ppk           REAL,
    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
);

CREATE TABLE IF NOT EXISTS capa_8d (
    capa_id        TEXT PRIMARY KEY,
    supplier_id    TEXT NOT NULL,
    lot_id         TEXT,
    issue_desc     TEXT NOT NULL,
    open_date      TEXT NOT NULL,
    due_date       TEXT NOT NULL,
    close_date     TEXT,
    status         TEXT NOT NULL CHECK (status IN ('OPEN', 'VERIFYING', 'CLOSED')),
    root_cause_cat TEXT NOT NULL,
    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id),
    FOREIGN KEY (lot_id) REFERENCES iqc_lots(lot_id)
);

CREATE TABLE IF NOT EXISTS ppap_records (
    ppap_id         TEXT PRIMARY KEY,
    supplier_id     TEXT NOT NULL,
    part_no         TEXT NOT NULL,
    level           INTEGER NOT NULL DEFAULT 3,
    submission_date TEXT NOT NULL,
    decision        TEXT NOT NULL CHECK (decision IN ('FULL_APPROVAL', 'INTERIM', 'REJECTED')),
    grr_pct         REAL,
    initial_ppk     REAL,
    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
);

CREATE INDEX IF NOT EXISTS idx_iqc_sup_date ON iqc_lots(supplier_id, inspect_date);
CREATE INDEX IF NOT EXISTS idx_iqc_part_date ON iqc_lots(supplier_id, part_no, inspect_date);
CREATE INDEX IF NOT EXISTS idx_capa_sup_status ON capa_8d(supplier_id, status);
"""


# ---------------------------------------------------------------------------
# 4 组分析型 SQL 查询（可直接用于面试展示与复用）
# ---------------------------------------------------------------------------

SQL_SUPPLIER_MONTHLY_PPM = """
WITH monthly_agg AS (
    SELECT
        s.supplier_id,
        s.supplier_name,
        s.category,
        substr(l.inspect_date, 1, 7) AS ym,
        COUNT(*) AS total_lots,
        SUM(CASE WHEN l.decision = 'ACCEPT' THEN 1 ELSE 0 END) AS accepted_lots,
        SUM(CASE WHEN l.decision = 'REJECT' THEN 1 ELSE 0 END) AS rejected_lots,
        SUM(l.sample_size) AS total_sampled,
        SUM(l.defectives) AS total_defectives,
        ROUND(AVG(l.cpk), 3) AS avg_cpk
    FROM iqc_lots l
    JOIN suppliers s ON l.supplier_id = s.supplier_id
    GROUP BY s.supplier_id, s.supplier_name, s.category, substr(l.inspect_date, 1, 7)
)
SELECT
    supplier_id,
    supplier_name,
    category,
    ym,
    total_lots,
    accepted_lots,
    rejected_lots,
    ROUND(100.0 * accepted_lots / total_lots, 2) AS lar_pct,
    total_sampled,
    total_defectives,
    ROUND(1000000.0 * total_defectives / total_sampled, 1) AS ppm,
    avg_cpk,
    RANK() OVER (
        PARTITION BY ym
        ORDER BY (1.0 * total_defectives / total_sampled) DESC
    ) AS monthly_ppm_risk_rank
FROM monthly_agg
ORDER BY ym ASC, ppm DESC;
"""

SQL_SUPPLIER_OVERALL_SCORECARD = """
SELECT
    s.supplier_id,
    s.supplier_name,
    s.category,
    s.tier,
    COUNT(l.lot_id) AS total_lots,
    SUM(CASE WHEN l.decision = 'ACCEPT' THEN 1 ELSE 0 END) AS accepted_lots,
    SUM(CASE WHEN l.decision = 'REJECT' THEN 1 ELSE 0 END) AS rejected_lots,
    ROUND(100.0 * SUM(CASE WHEN l.decision = 'ACCEPT' THEN 1 ELSE 0 END) / COUNT(l.lot_id), 2) AS lar_pct,
    SUM(l.sample_size) AS total_sampled,
    SUM(l.defectives) AS total_defectives,
    ROUND(1000000.0 * SUM(l.defectives) / SUM(l.sample_size), 1) AS overall_ppm,
    ROUND(AVG(l.cpk), 3) AS avg_cpk,
    ROUND(MIN(l.cpk), 3) AS min_cpk,
    RANK() OVER (
        ORDER BY (1.0 * SUM(l.defectives) / SUM(l.sample_size)) DESC
    ) AS ppm_risk_rank
FROM suppliers s
JOIN iqc_lots l ON s.supplier_id = l.supplier_id
GROUP BY s.supplier_id, s.supplier_name, s.category, s.tier
ORDER BY overall_ppm DESC;
"""

SQL_CPK_DEGRADATION_ALERTS = """
WITH cpk_window AS (
    SELECT
        l.lot_id,
        l.supplier_id,
        s.supplier_name,
        l.part_no,
        l.inspect_date,
        l.cpk,
        LAG(l.cpk, 1) OVER (
            PARTITION BY l.supplier_id, l.part_no
            ORDER BY l.inspect_date, l.lot_id
        ) AS prev1_cpk,
        LAG(l.cpk, 2) OVER (
            PARTITION BY l.supplier_id, l.part_no
            ORDER BY l.inspect_date, l.lot_id
        ) AS prev2_cpk,
        ROUND(AVG(l.cpk) OVER (
            PARTITION BY l.supplier_id, l.part_no
            ORDER BY l.inspect_date, l.lot_id
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ), 3) AS rolling_3lot_cpk
    FROM iqc_lots l
    JOIN suppliers s ON l.supplier_id = s.supplier_id
    WHERE l.cpk IS NOT NULL
)
SELECT
    lot_id,
    supplier_id,
    supplier_name,
    part_no,
    inspect_date,
    cpk,
    prev1_cpk,
    prev2_cpk,
    rolling_3lot_cpk,
    CASE
        WHEN cpk < ? AND prev1_cpk IS NOT NULL AND cpk < prev1_cpk
            THEN 'CRITICAL_BELOW_TARGET_AND_DROPPING'
        WHEN cpk < ?
            THEN 'BELOW_TARGET_CPK'
        WHEN prev1_cpk IS NOT NULL AND prev2_cpk IS NOT NULL
             AND cpk < prev1_cpk AND prev1_cpk < prev2_cpk
            THEN 'CONSECUTIVE_3LOT_DEGRADATION'
        ELSE 'OK'
    END AS alert_type
FROM cpk_window
WHERE cpk < ?
   OR (prev1_cpk IS NOT NULL AND prev2_cpk IS NOT NULL AND cpk < prev1_cpk AND prev1_cpk < prev2_cpk)
ORDER BY inspect_date ASC, cpk ASC;
"""

SQL_AQL_SWITCHING_AUDIT = """
WITH window_audit AS (
    SELECT
        l.lot_id,
        l.supplier_id,
        s.supplier_name,
        l.part_no,
        l.inspect_date,
        l.severity,
        l.decision,
        l.defectives,
        l.ac,
        l.re,
        CASE
            WHEN l.severity = 'normal' THEN SUM(CASE WHEN l.decision = 'REJECT' THEN 1 ELSE 0 END) OVER (
                PARTITION BY l.supplier_id, l.severity
                ORDER BY l.inspect_date, l.lot_id
                ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
            )
            ELSE 0
        END AS normal_rejects_in_last_5,
        CASE
            WHEN l.severity = 'tightened' THEN SUM(CASE WHEN l.decision = 'REJECT' THEN 1 ELSE 0 END) OVER (
                PARTITION BY l.supplier_id, l.severity
                ORDER BY l.inspect_date, l.lot_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
            ELSE 0
        END AS tightened_cum_rejects
    FROM iqc_lots l
    JOIN suppliers s ON l.supplier_id = s.supplier_id
)
SELECT
    lot_id,
    supplier_id,
    supplier_name,
    part_no,
    inspect_date,
    severity,
    decision,
    defectives,
    ac,
    re,
    normal_rejects_in_last_5,
    tightened_cum_rejects,
    CASE
        WHEN severity = 'tightened' AND tightened_cum_rejects >= 5
            THEN 'STOP_SHIPMENT_CLAUSE_9_4'
        WHEN severity = 'tightened' AND decision = 'REJECT'
            THEN 'TIGHTENED_REJECT_WARNING'
        WHEN severity = 'normal' AND normal_rejects_in_last_5 >= 2
            THEN 'TRIGGER_TIGHTENED_INSPECTION'
        ELSE 'NORMAL_MONITOR'
    END AS switching_action
FROM window_audit
WHERE (severity = 'normal' AND normal_rejects_in_last_5 >= 2)
   OR (severity = 'tightened' AND decision = 'REJECT')
ORDER BY inspect_date ASC, supplier_id ASC;
"""

SQL_OVERDUE_8D_AND_PPAP_RISK = """
WITH sup_ppm AS (
    SELECT
        supplier_id,
        COUNT(*) AS total_lots,
        SUM(CASE WHEN decision = 'REJECT' THEN 1 ELSE 0 END) AS rejected_lots,
        ROUND(1000000.0 * SUM(defectives) / SUM(sample_size), 1) AS overall_ppm
    FROM iqc_lots
    GROUP BY supplier_id
),
open_capa_agg AS (
    SELECT
        supplier_id,
        COUNT(*) AS open_capa_count,
        GROUP_CONCAT(capa_id, ', ') AS open_capa_ids,
        MIN(due_date) AS earliest_due_date,
        MAX(
            CASE
                WHEN julianday(?) > julianday(due_date)
                    THEN CAST(julianday(?) - julianday(due_date) AS INTEGER)
                ELSE 0
            END
        ) AS overdue_days
    FROM capa_8d
    WHERE status != 'CLOSED'
    GROUP BY supplier_id
),
latest_ppap AS (
    SELECT
        supplier_id,
        part_no,
        decision AS ppap_decision,
        grr_pct,
        initial_ppk
    FROM (
        SELECT
            p.*,
            ROW_NUMBER() OVER (
                PARTITION BY p.supplier_id
                ORDER BY p.submission_date DESC, p.ppap_id DESC
            ) AS rn
        FROM ppap_records p
    )
    WHERE rn = 1
)
SELECT
    s.supplier_id,
    s.supplier_name,
    s.tier,
    COALESCE(sp.overall_ppm, 0.0) AS overall_ppm,
    COALESCE(sp.rejected_lots, 0) AS rejected_lots,
    COALESCE(oc.open_capa_count, 0) AS open_capa_count,
    COALESCE(oc.open_capa_ids, '-') AS open_capa_ids,
    oc.earliest_due_date,
    COALESCE(oc.overdue_days, 0) AS overdue_days,
    COALESCE(lp.ppap_decision, 'NONE') AS latest_ppap_decision,
    lp.grr_pct,
    lp.initial_ppk,
    CASE
        WHEN COALESCE(oc.overdue_days, 0) > 0
             OR COALESCE(lp.ppap_decision, '') = 'REJECTED'
             OR COALESCE(sp.overall_ppm, 0) >= 15000
            THEN 'HIGH'
        WHEN COALESCE(lp.ppap_decision, '') = 'INTERIM'
             OR COALESCE(sp.overall_ppm, 0) >= 5000
            THEN 'MEDIUM'
        ELSE 'LOW'
    END AS composite_risk
FROM suppliers s
LEFT JOIN sup_ppm sp ON s.supplier_id = sp.supplier_id
LEFT JOIN open_capa_agg oc ON s.supplier_id = oc.supplier_id
LEFT JOIN latest_ppap lp ON s.supplier_id = lp.supplier_id
ORDER BY
    CASE composite_risk WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END,
    overdue_days DESC,
    overall_ppm DESC;
"""


class QMSDatabase:
    """轻量 SQLite QMS 供应商质量台账与 SQL 分析引擎。"""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(DDL_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def add_supplier(
        self, supplier_id: str, supplier_name: str, category: str, tier: str = "B", status: str = "ACTIVE"
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO suppliers (supplier_id, supplier_name, category, tier, status) "
            "VALUES (?, ?, ?, ?, ?)",
            (supplier_id, supplier_name, category, tier, status),
        )
        self.conn.commit()

    def log_iqc_lot(
        self,
        lot_id: str,
        supplier_id: str,
        part_no: str,
        inspect_date: str,
        lot_size: int,
        defectives: int,
        aql_val: float = 0.65,
        level: str = "II",
        severity: str = "normal",
        cpk: Optional[float] = None,
        ppk: Optional[float] = None,
    ) -> aql.AQLLotDecision:
        """调用 GB/T 2828.1 抽样引擎判定后写入 iqc_lots 台账。"""
        dec = aql.evaluate_lot(
            lot_size=lot_size, defectives=defectives, aql=aql_val, level=level, severity=severity
        )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO iqc_lots (
                lot_id, supplier_id, part_no, inspect_date, lot_size,
                sample_size, defectives, aql, severity, ac, re, decision, cpk, ppk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lot_id, supplier_id, part_no, inspect_date, int(lot_size),
                dec.plan.sample_size, int(defectives), dec.plan.aql, dec.plan.severity,
                dec.plan.ac, dec.plan.re, dec.decision, cpk, ppk,
            ),
        )
        self.conn.commit()
        return dec

    def add_capa_8d(
        self,
        capa_id: str,
        supplier_id: str,
        lot_id: Optional[str],
        issue_desc: str,
        open_date: str,
        due_date: str,
        close_date: Optional[str],
        status: str,
        root_cause_cat: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO capa_8d (
                capa_id, supplier_id, lot_id, issue_desc, open_date,
                due_date, close_date, status, root_cause_cat
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (capa_id, supplier_id, lot_id, issue_desc, open_date, due_date, close_date, status, root_cause_cat),
        )
        self.conn.commit()

    def add_ppap_record(
        self,
        ppap_id: str,
        supplier_id: str,
        part_no: str,
        level: int,
        submission_date: str,
        decision: str,
        grr_pct: Optional[float] = None,
        initial_ppk: Optional[float] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO ppap_records (
                ppap_id, supplier_id, part_no, level, submission_date, decision, grr_pct, initial_ppk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ppap_id, supplier_id, part_no, int(level), submission_date, decision, grr_pct, initial_ppk),
        )
        self.conn.commit()

    def import_iqc_csv(self, file_path: str) -> int:
        """
        从外部 CSV / Excel 批量导入来料检验记录至 SQLite，自动注册供应商并执行 GB/T 2828.1 判定。
        必备列：lot_id, supplier_id, part_no, inspect_date, lot_size, defectives
        可选列：supplier_name, category, tier, aql, level, severity, cpk, ppk
        """
        df = data_gate.load_tabular_file(file_path)
        required = {"lot_id", "supplier_id", "part_no", "inspect_date", "lot_size", "defectives"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"导入文件缺少必备列: {sorted(missing)}")

        count = 0
        for _, row in df.iterrows():
            sup_id = str(row["supplier_id"]).strip()
            sup_name = str(row["supplier_name"]).strip() if "supplier_name" in df.columns and pd.notna(row["supplier_name"]) else sup_id
            cat = str(row["category"]).strip() if "category" in df.columns and pd.notna(row["category"]) else "通用物料"
            tier = str(row["tier"]).strip() if "tier" in df.columns and pd.notna(row["tier"]) else "B"
            self.add_supplier(sup_id, sup_name, cat, tier=tier)

            aql_v = float(row["aql"]) if "aql" in df.columns and pd.notna(row["aql"]) else 0.65
            lv = str(row["level"]).strip() if "level" in df.columns and pd.notna(row["level"]) else "II"
            sev = str(row["severity"]).strip() if "severity" in df.columns and pd.notna(row["severity"]) else "normal"
            cpk = float(row["cpk"]) if "cpk" in df.columns and pd.notna(row["cpk"]) else None
            ppk = float(row["ppk"]) if "ppk" in df.columns and pd.notna(row["ppk"]) else None

            self.log_iqc_lot(
                lot_id=str(row["lot_id"]).strip(),
                supplier_id=sup_id,
                part_no=str(row["part_no"]).strip(),
                inspect_date=str(row["inspect_date"]).strip(),
                lot_size=int(row["lot_size"]),
                defectives=int(row["defectives"]),
                aql_val=aql_v,
                level=lv,
                severity=sev,
                cpk=cpk,
                ppk=ppk,
            )
            count += 1
        return count

    def ingest_closed_loop_result(
        self,
        ppap_id: str,
        supplier_id: str,
        part_no: str,
        submission_date: str,
        msa_gate: Optional[Dict],
        spc_res: Dict,
        ppap_res: Dict,
        lot_id: Optional[str] = None,
        lot_size: int = 1000,
        defectives: int = 0,
        aql_val: float = 0.65,
    ) -> None:
        """将 Gate 1~4 闭环真实算出的 MSA %GR&R、SPC Cpk/Ppk 与 PPAP 评审结论直接入库 SQLite。"""
        grr_pct = None
        if msa_gate and "primary_anova" in msa_gate:
            grr_pct = msa_gate["primary_anova"].get("pct_study_var_GRR")
        cap = spc_res.get("capability_phase1", {})
        cpk_val = cap.get("Cpk")
        ppk_val = cap.get("Ppk")

        self.add_ppap_record(
            ppap_id=ppap_id,
            supplier_id=supplier_id,
            part_no=part_no,
            level=int(ppap_res.get("submission_level", 3)),
            submission_date=submission_date,
            decision=str(ppap_res.get("decision_code", "INTERIM")),
            grr_pct=round(float(grr_pct), 2) if grr_pct is not None else None,
            initial_ppk=round(float(ppk_val), 3) if ppk_val is not None else None,
        )
        if lot_id:
            self.log_iqc_lot(
                lot_id=lot_id,
                supplier_id=supplier_id,
                part_no=part_no,
                inspect_date=submission_date,
                lot_size=lot_size,
                defectives=defectives,
                aql_val=aql_val,
                level="II",
                severity="normal",
                cpk=round(float(cpk_val), 3) if cpk_val is not None else None,
                ppk=round(float(ppk_val), 3) if ppk_val is not None else None,
            )

    # ---- 分析型 SQL 接口 ----

    def query_supplier_monthly_ppm(self) -> pd.DataFrame:
        return pd.read_sql_query(SQL_SUPPLIER_MONTHLY_PPM, self.conn)

    def query_supplier_scorecard(self) -> pd.DataFrame:
        return pd.read_sql_query(SQL_SUPPLIER_OVERALL_SCORECARD, self.conn)

    def query_cpk_degradation_alerts(self, cpk_threshold: float = 1.33) -> pd.DataFrame:
        return pd.read_sql_query(
            SQL_CPK_DEGRADATION_ALERTS,
            self.conn,
            params=(cpk_threshold, cpk_threshold, cpk_threshold),
        )

    def query_aql_switching_audit(self) -> pd.DataFrame:
        return pd.read_sql_query(SQL_AQL_SWITCHING_AUDIT, self.conn)

    def query_overdue_8d_and_ppap_risk(self, as_of_date: str = "2026-04-30") -> pd.DataFrame:
        return pd.read_sql_query(
            SQL_OVERDUE_8D_AND_PPAP_RISK,
            self.conn,
            params=(as_of_date, as_of_date),
        )

    def query_all_lots(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM iqc_lots ORDER BY inspect_date, lot_id", self.conn)


def seed_demo_qms_data(db: QMSDatabase) -> None:
    """灌入 4 家供应商 × 28 批来料 AQL/Cpk/8D/PPAP 演示台账（覆盖正常/加严/退化/超期8D全场景）。"""
    suppliers = [
        ("SUP-01", "华精精密注塑", "高压连接器外壳", "A", "ACTIVE"),
        ("SUP-02", "恒通铜业端子", "高压铜排端子", "A", "ACTIVE"),
        ("SUP-03", "润丰冷链包材", "乳品杯盖热封膜", "B", "ACTIVE"),
        ("SUP-04", "新科橡塑密封", "防水密封圈", "C", "PROBATION"),
    ]
    for s in suppliers:
        db.add_supplier(*s)

    # 28 批跨 3 个月来料数据（AQL=0.65，批量 1000 -> 字码 J，正常 n=80 Ac=1/Re=2，加严 n=80 Ac=0/Re=1）
    lots = [
        # SUP-01 华精精密注塑：整体优秀稳定
        ("L2602-01", "SUP-01", "HV-CON-10", "2026-02-05", 1000, 0, 0.65, "normal", 1.85, 1.82),
        ("L2602-02", "SUP-01", "HV-CON-10", "2026-02-18", 1000, 0, 0.65, "normal", 1.88, 1.85),
        ("L2603-01", "SUP-01", "HV-CON-10", "2026-03-04", 1200, 1, 0.65, "normal", 1.79, 1.76),
        ("L2603-02", "SUP-01", "HV-CON-10", "2026-03-19", 1000, 0, 0.65, "normal", 1.92, 1.90),
        ("L2604-01", "SUP-01", "HV-CON-10", "2026-04-06", 1000, 0, 0.65, "normal", 1.95, 1.91),
        ("L2604-02", "SUP-01", "HV-CON-10", "2026-04-20", 1200, 0, 0.65, "normal", 2.01, 1.98),
        # SUP-02 恒通铜业端子：前期良好，4月出现连续 3 批 Cpk 退化（1.72 -> 1.54 -> 1.38 -> 1.24）
        ("L2602-03", "SUP-02", "CU-BUS-05", "2026-02-08", 1500, 0, 0.65, "normal", 1.78, 1.75),
        ("L2602-04", "SUP-02", "CU-BUS-05", "2026-02-22", 1500, 1, 0.65, "normal", 1.74, 1.70),
        ("L2603-03", "SUP-02", "CU-BUS-05", "2026-03-07", 1500, 0, 0.65, "normal", 1.72, 1.69),
        ("L2603-04", "SUP-02", "CU-BUS-05", "2026-03-21", 1500, 1, 0.65, "normal", 1.54, 1.50),
        ("L2604-03", "SUP-02", "CU-BUS-05", "2026-04-08", 1500, 1, 0.65, "normal", 1.38, 1.34),
        ("L2604-04", "SUP-02", "CU-BUS-05", "2026-04-22", 1500, 2, 0.65, "normal", 1.24, 1.19),
        # SUP-03 润丰冷链包材：AQL=1.0 稳定接收，仅 3 月偶发 1 批临界波动
        ("L2602-05", "SUP-03", "PKG-LID-18", "2026-02-10", 800, 0, 1.0, "normal", 1.95, 1.90),
        ("L2602-06", "SUP-03", "PKG-LID-18", "2026-02-25", 800, 1, 1.0, "normal", 1.86, 1.81),
        ("L2603-05", "SUP-03", "PKG-LID-18", "2026-03-11", 800, 1, 1.0, "normal", 1.75, 1.72),
        ("L2603-06", "SUP-03", "PKG-LID-18", "2026-03-25", 800, 0, 1.0, "normal", 1.88, 1.84),
        ("L2604-05", "SUP-03", "PKG-LID-18", "2026-04-10", 800, 0, 1.0, "normal", 2.04, 1.99),
        ("L2604-06", "SUP-03", "PKG-LID-18", "2026-04-24", 800, 1, 1.0, "normal", 1.98, 1.94),
        # SUP-04 新科橡塑密封：高风险供应商——连续 5 批内 2 批拒收触发加严检验 + Cpk<1.33 + 8D超期
        ("L2602-07", "SUP-04", "SEAL-O-22", "2026-02-06", 1000, 1, 0.65, "normal", 1.48, 1.42),
        ("L2602-08", "SUP-04", "SEAL-O-22", "2026-02-19", 1000, 2, 0.65, "normal", 1.29, 1.21),
        ("L2603-07", "SUP-04", "SEAL-O-22", "2026-03-05", 1000, 1, 0.65, "normal", 1.35, 1.30),
        ("L2603-08", "SUP-04", "SEAL-O-22", "2026-03-16", 1000, 3, 0.65, "normal", 1.12, 1.05),
        ("L2603-09", "SUP-04", "SEAL-O-22", "2026-03-28", 1000, 1, 0.65, "tightened", 1.18, 1.11),
        ("L2604-07", "SUP-04", "SEAL-O-22", "2026-04-05", 1000, 0, 0.65, "tightened", 1.41, 1.36),
        ("L2604-08", "SUP-04", "SEAL-O-22", "2026-04-12", 1000, 0, 0.65, "tightened", 1.46, 1.42),
        ("L2604-09", "SUP-04", "SEAL-O-22", "2026-04-18", 1000, 2, 0.65, "tightened", 1.08, 1.01),
        ("L2604-10", "SUP-04", "SEAL-O-22", "2026-04-23", 1000, 0, 0.65, "tightened", 1.39, 1.35),
        ("L2604-11", "SUP-04", "SEAL-O-22", "2026-04-28", 1000, 0, 0.65, "tightened", 1.44, 1.40),
    ]
    for lot_id, sup, part, dt, n_lot, d, aql_v, sev, cpk, ppk in lots:
        db.log_iqc_lot(lot_id, sup, part, dt, n_lot, d, aql_val=aql_v, level="II", severity=sev, cpk=cpk, ppk=ppk)

    # PPAP 记录
    db.add_ppap_record("PPAP-01", "SUP-01", "HV-CON-10", 3, "2026-01-15", "FULL_APPROVAL", grr_pct=5.4, initial_ppk=2.12)
    db.add_ppap_record("PPAP-02", "SUP-02", "CU-BUS-05", 3, "2026-01-20", "FULL_APPROVAL", grr_pct=8.2, initial_ppk=1.81)
    db.add_ppap_record("PPAP-03", "SUP-03", "PKG-LID-18", 3, "2026-01-25", "FULL_APPROVAL", grr_pct=6.9, initial_ppk=1.94)
    db.add_ppap_record("PPAP-04", "SUP-04", "SEAL-O-22", 3, "2026-02-01", "INTERIM", grr_pct=24.8, initial_ppk=1.42)

    # 8D 整改单
    db.add_capa_8d(
        "8D-2026-001", "SUP-04", "L2603-08",
        "防水密封圈飞边与尺寸超差（连续5批内2批拒收，触发AQL加严检验）",
        open_date="2026-03-17", due_date="2026-04-10", close_date=None,
        status="OPEN", root_cause_cat="模具磨损与硫化温控漂移",
    )
    db.add_capa_8d(
        "8D-2026-002", "SUP-02", "L2604-04",
        "铜排端子厚度连续3批Cpk退化至1.24（低于1.33红线）",
        open_date="2026-04-23", due_date="2026-05-15", close_date=None,
        status="VERIFYING", root_cause_cat="冲压模具间隙磨损",
    )
    db.add_capa_8d(
        "8D-2026-003", "SUP-03", "L2603-05",
        "热封膜局部厚度偏薄预警",
        open_date="2026-03-12", due_date="2026-03-26", close_date="2026-03-24",
        status="CLOSED", root_cause_cat="牵引张力波动",
    )


def plot_qms_aql_dashboard(db: QMSDatabase, out_path: str) -> str:
    """绘制 2×2 QMS/IQC 综合看板：AQL OC 曲线 + SQL 供应商 PPM 排行 + Cpk 退化趋势 + 转移状态。"""
    scorecard = db.query_supplier_scorecard()
    lots_df = db.query_all_lots()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # 1. 左上：GB/T 2828.1 OC 曲线（正常 vs 加严 vs 放宽，N=1000, Level II, AQL=0.65）
    ax = axes[0, 0]
    p_norm = aql.get_sampling_plan(1000, aql=0.65, level="II", severity="normal")
    p_tight = aql.get_sampling_plan(1000, aql=0.65, level="II", severity="tightened")
    p_red = aql.get_sampling_plan(1000, aql=0.65, level="II", severity="reduced")

    for plan, label, color, ls in [
        (p_norm, f"正常 (n={p_norm.sample_size}, Ac={p_norm.ac}/Re={p_norm.re})", "#1F77B4", "-"),
        (p_tight, f"加严 (n={p_tight.sample_size}, Ac={p_tight.ac}/Re={p_tight.re})", "#D62728", "--"),
        (p_red, f"放宽 (n={p_red.sample_size}, Ac={p_red.ac}/Re={p_red.re})", "#2CA02C", "-."),
    ]:
        oc = aql.calc_oc_curve(plan, p_max=0.10, n_points=150)
        ax.plot(oc["defect_rate_pct"], oc["acceptance_prob_pct"], label=label, color=color, linestyle=ls, lw=2.2)

    ax.axvline(0.65, color="#666666", linestyle=":", lw=1.3, label="AQL = 0.65%")
    ax.axhline(10.0, color="#999999", linestyle=":", lw=1.0)
    ax.set_title("【GB/T 2828.1】OC 抽检特性曲线对比 (N=1000, 水平II, AQL=0.65)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("来料实际不合格品率 p (%)", fontsize=9.5)
    ax.set_ylabel("批接收概率 Pa (%)", fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper right")

    # 2. 右上：SQL 聚合供应商累计 PPM 与批合格率 LAR%
    ax = axes[0, 1]
    names = [f"{r['supplier_name']}\n({r['supplier_id']})" for _, r in scorecard.iterrows()]
    ppms = scorecard["overall_ppm"].tolist()
    lars = scorecard["lar_pct"].tolist()
    colors = ["#D62728" if (p >= 9000 or lar < 90.0) else ("#FF7F0E" if p >= 5000 else "#2CA02C") for p, lar in zip(ppms, lars)]
    bars = ax.bar(names, ppms, color=colors, width=0.52, edgecolor="#333333", alpha=0.88)
    for b, p, lar in zip(bars, ppms, lars):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + max(ppms) * 0.025,
            f"{p:,.0f} PPM\n(LAR {lar:.1f}%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold"
        )
    ax.set_title("【SQL 聚合】供应商来料不良率 PPM 与批合格率 (LAR%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("来料抽检不良率 (PPM)", fontsize=9.5)
    ax.set_ylim(0, max(ppms) * 1.25 if ppms else 1000)
    ax.grid(axis="y", alpha=0.3)

    # 3. 左下：多供应商批次 Cpk 演变与 1.33 红线监控（SQL 窗口退化预警）
    ax = axes[1, 0]
    palette = {"SUP-01": "#2CA02C", "SUP-02": "#FF7F0E", "SUP-03": "#1F77B4", "SUP-04": "#D62728"}
    for sup_id, grp in lots_df.groupby("supplier_id"):
        grp = grp.sort_values("inspect_date")
        ax.plot(
            range(1, len(grp) + 1), grp["cpk"], marker="o", lw=2.0,
            color=palette.get(sup_id, "#555"), label=sup_id
        )
    ax.axhline(1.33, color="#D62728", linestyle="--", lw=1.6, label="Cpk 警戒红线 (1.33)")
    ax.axhline(1.67, color="#2CA02C", linestyle=":", lw=1.2, label="优秀能力线 (1.67)")
    ax.set_title("【SQL 窗口追踪】各供应商连续批次 Cpk 趋势与退化预警", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("供应商来料批次序号", fontsize=9.5)
    ax.set_ylabel("过程能力指数 Cpk", fontsize=9.5)
    ax.set_ylim(0.85, 2.25)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    # 4. 右下：高风险供应商 SUP-04 来料抽检缺陷数与 AQL 转移轨迹
    ax = axes[1, 1]
    from matplotlib.patches import Patch
    sup4 = lots_df[lots_df["supplier_id"] == "SUP-04"].sort_values("inspect_date").reset_index(drop=True)
    x = np.arange(1, len(sup4) + 1)
    bar_c = ["#D62728" if d == "REJECT" else "#2CA02C" for d in sup4["decision"]]
    ax.bar(x, sup4["defectives"], color=bar_c, width=0.55, alpha=0.85)
    ax.step(x, sup4["ac"], where="mid", color="#1F77B4", lw=2.2, linestyle="--", label="接收数 Ac=1 (正常 n=80 -> 加严 n=125)")
    for xi, sev, n_s in zip(x, sup4["severity"], sup4["sample_size"]):
        tag = f"加严\nn={n_s}" if sev == "tightened" else f"正常\nn={n_s}"
        ax.text(xi, -0.30, tag, ha="center", va="top", fontsize=7.2, color="#D62728" if sev == "tightened" else "#444")
    ax.set_title("【AQL 转移实战】高风险供应商 SUP-04 抽检与加严切换轨迹", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("SUP-04 连续来料批次（底部标注严格度与抽样量 n）", fontsize=9.5, labelpad=24)
    ax.set_ylabel("样本不合格品数 d", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_ylim(0, max(sup4["defectives"].max() + 1.2, 4.0))
    ax.grid(axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    handles.extend([Patch(facecolor="#2CA02C", alpha=0.85, label="接收批 (d <= Ac)"),
                    Patch(facecolor="#D62728", alpha=0.85, label="拒收批 (d >= Re)")])
    ax.legend(handles=handles, fontsize=8.0, loc="upper right")

    fig.suptitle("qmkit · SQLite QMS 供应商质量台账与 GB/T 2828.1 AQL 抽检分析看板", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _df_to_html_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='muted'>当前无触发记录。</p>"
    cols = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            val = "" if pd.isna(r[c]) else str(r[c])
            cls = ""
            if val in ("HIGH", "REJECT", "CRITICAL_BELOW_TARGET_AND_DROPPING", "TRIGGER_TIGHTENED_INSPECTION", "STOP_SHIPMENT_CLAUSE_9_4"):
                cls = " class='bad'"
            elif val in ("MEDIUM", "INTERIM", "CONSECUTIVE_3LOT_DEGRADATION", "BELOW_TARGET_CPK", "TIGHTENED_REJECT_WARNING"):
                cls = " class='warn'"
            elif val in ("LOW", "ACCEPT", "FULL_APPROVAL", "CLOSED"):
                cls = " class='ok'"
            tds.append(f"<td{cls}>{html.escape(val)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{cols}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def generate_qms_html_report(
    db: QMSDatabase,
    chart_rel_path: str,
    out_path: str,
    as_of_date: str = "2026-04-30",
) -> str:
    """生成零依赖独立 HTML QMS 供应商质量 SQL 审计与 AQL 分析报告。"""
    scorecard = db.query_supplier_scorecard()
    cpk_alerts = db.query_cpk_degradation_alerts(cpk_threshold=1.33)
    aql_audit = db.query_aql_switching_audit()
    risk_board = db.query_overdue_8d_and_ppap_risk(as_of_date=as_of_date)

    total_lots = int(scorecard["total_lots"].sum())
    avg_lar = round(float(scorecard["accepted_lots"].sum() / max(total_lots, 1) * 100.0), 2)
    high_risk_cnt = int((risk_board["composite_risk"] == "HIGH").sum())

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>SQLite QMS 供应商质量台账与 GB/T 2828.1 AQL 分析报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif; margin: 0; background: #f4f6f8; color: #1f2933; }}
  .wrap {{ max-width: 1120px; margin: 24px auto; background: #fff; padding: 28px 32px; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #0d5c63; }}
  .sub {{ color: #52606d; font-size: 13.5px; margin-bottom: 20px; border-bottom: 2px solid #0d5c63; padding-bottom: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #d9e2ec; border-left: 4px solid #0d5c63; border-radius: 6px; padding: 12px 14px; }}
  .kpi .k {{ font-size: 12px; color: #52606d; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #102a43; margin-top: 4px; }}
  h2 {{ font-size: 16px; color: #0d5c63; border-left: 4px solid #0d5c63; padding-left: 8px; margin: 24px 0 10px 0; }}
  img.chart {{ width: 100%; border: 1px solid #d9e2ec; border-radius: 6px; margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ border: 1px solid #d9e2ec; padding: 7px 9px; text-align: left; }}
  th {{ background: #eaf4f4; color: #0d5c63; font-weight: 600; }}
  tr:nth-child(even) {{ background: #fafcfd; }}
  td.bad {{ color: #b91c1c; font-weight: 700; background: #fef2f2; }}
  td.warn {{ color: #b45309; font-weight: 700; background: #fffbeb; }}
  td.ok {{ color: #047857; font-weight: 700; background: #ecfdf5; }}
  pre.sql {{ background: #102a43; color: #e6fffa; padding: 12px 14px; border-radius: 6px; font-size: 12px; overflow-x: auto; }}
  .muted {{ color: #7b8794; font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>【QMS & IQC 实战】SQLite 供应商质量台账与 GB/T 2828.1 AQL 抽检审计报告</h1>
  <div class="sub">统计截止日期：{html.escape(as_of_date)} ｜ 标准：GB/T 2828.1-2012 (ISO 2859-1) 一次抽样与转移规则 + SQLite CTE/窗口函数分析引擎</div>

  <div class="kpis">
    <div class="kpi"><div class="k">纳管供应商 / 检验批次</div><div class="v">{len(scorecard)} 家 / {total_lots} 批</div></div>
    <div class="kpi"><div class="k">总体来料批合格率 (LAR)</div><div class="v">{avg_lar:.1f}%</div></div>
    <div class="kpi"><div class="k">SQL Cpk 退化/红线预警</div><div class="v">{len(cpk_alerts)} 条</div></div>
    <div class="kpi"><div class="k">高风险供应商（超期8D/高PPM）</div><div class="v">{high_risk_cnt} 家</div></div>
  </div>

  <h2>1. 综合可视化看板（OC 曲线 · PPM 排行 · Cpk 退化 · AQL 加严轨迹）</h2>
  <img class="chart" src="{html.escape(chart_rel_path)}" alt="QMS AQL Dashboard">

  <h2>2. SQL 供应商综合绩效排名（PPM / LAR% / 平均与最低 Cpk）</h2>
  {_df_to_html_table(scorecard)}

  <h2>3. SQL 窗口函数审计：连续批次 Cpk 退化与红线预警（&lt; 1.33）</h2>
  {_df_to_html_table(cpk_alerts)}

  <h2>4. SQL 滑动 5 批窗口审计：GB/T 2828.1 正常 → 加严检验触发记录</h2>
  {_df_to_html_table(aql_audit)}

  <h2>5. 多表联查：超期 8D 整改单与 PPAP 准入综合风险看板</h2>
  {_df_to_html_table(risk_board)}

  <h2>6. 核心分析 SQL 片段（Cpk 滑动窗口退化预警）</h2>
  <pre class="sql">{html.escape(SQL_CPK_DEGRADATION_ALERTS.strip())}</pre>
</div>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path
