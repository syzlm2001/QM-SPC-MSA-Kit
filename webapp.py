"""
webapp.py
qmkit v2.1 零外部框架依赖本地交互式 Web 工作台（基于 Python 标准库 http.server）：
- 无需安装 Streamlit/Flask，直接运行 `python webapp.py` 并在浏览器访问 http://127.0.0.1:8765
- 支持：
  1. 一键预览内置四大质量分析报告（汽车连接器外壳 / 食品包材 I-MR+Kappa / UCI SECOM 真实产线 / SQLite QMS & AQL 审计）
  2. GB/T 2828.1-2012 (ISO 2859-1) AQL 在线查表、抽检判定与生产方/使用方风险实时计算
  3. 直接上传任意 CSV 文件，自定义 CTQ 列名、子组列、USL / LSL，实时运行 Gate 0 + 正态检验 + SPC + 8 条 Nelson 判异并渲染控制图
"""

import base64
import io
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
import pandas as pd

from qmkit import data_gate, spc, aql, report

ROOT = os.path.dirname(os.path.abspath(__file__))

INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>qmkit v2.2 · 质量工程交互式分析工作台</title>
<style>
  body { font-family:"Microsoft YaHei","Noto Sans SC",sans-serif; background:#f4f6f5; color:#1e293b; margin:0; }
  .top { background:#0d5c63; color:#fff; padding:14px 28px; display:flex; justify-content:space-between; align-items:center; }
  .top h1 { margin:0; font-size:18px; }
  .wrap { max-width:1180px; margin:22px auto; padding:0 20px 40px; }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; margin-bottom:18px; box-shadow:0 2px 10px rgba(0,0,0,.04); }
  h2 { color:#0d5c63; font-size:16px; margin:0 0 12px; border-left:4px solid #0d5c63; padding-left:9px; }
  .grid4 { display:grid; grid-template-columns:repeat(2,1fr); gap:12px; }
  .btn { background:#0d5c63; color:#fff; border:none; border-radius:8px; padding:9px 16px; font-weight:600; cursor:pointer; text-decoration:none; display:inline-block; font-size:13.5px; }
  .btn:hover { background:#14747d; }
  .form-row { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin:12px 0; }
  label { display:block; font-size:12px; font-weight:700; color:#475569; margin-bottom:4px; }
  input, select { width:100%; padding:7px 9px; border:1.5px solid #cbd5e1; border-radius:7px; font-size:13px; box-sizing:border-box; background:#fff; }
  .kpi-row { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:14px 0; }
  .kpi { background:#f8fafc; border:1px solid #e2e8f0; border-radius:9px; padding:12px; }
  .kpi .k { font-size:11.5px; color:#64748b; font-weight:600; }
  .kpi .v { font-size:18px; font-weight:800; color:#0d5c63; margin-top:3px; }
  .kpi .v.ok { color:#047857; }
  .kpi .v.bad { color:#b91c1c; }
  pre { background:#f8fafc; padding:12px; border-radius:8px; font-size:12.5px; overflow:auto; border:1px solid #e2e8f0; }
  img { width:100%; border-radius:8px; border:1px solid #e2e8f0; margin-top:10px; }
</style>
</head>
<body>
<div class="top">
  <h1>qmkit v2.2 · 质量工程交互式分析工作台（Gate 0 ~ Gate 4 + QMS/AQL + 8D/PFMEA）</h1>
  <span style="font-size:12.5px;opacity:.9;">AIAG MSA 4th + SPC 2nd + AIAG-VDA FMEA + GB/T 2828.1 + SQLite QMS</span>
</div>
<div class="wrap">
  <div class="card">
    <h2>一、内置五大质量分析与 IATF 16949 实战报告（一键查看）</h2>
    <div class="grid4">
      <div class="kpi" style="grid-column:1 / -1;background:#eef7f7;border-color:#0d5c63;">
        <div class="k">旗舰质量工程作品集 · UCI SECOM 590 维半导体真实数据集</div>
        <div style="font-weight:700;margin:6px 0;">半导体晶圆制程良率异常分析与 8D / AIAG-VDA PFMEA / 控制计划（CP）/ SIP 完整实战报告</div>
        <a class="btn" href="/outputs/secom_8d_case/SECOM_8D_PFMEA_CP_CaseReport.html" target="_blank">打开 8D / PFMEA / CP 实战报告 →</a>
      </div>
      <div class="kpi">
        <div class="k">主案例 · 汽车精密制造</div>
        <div style="font-weight:700;margin:6px 0;">高压连接器外壳（Xbar-R + ANOVA + PFMEA + PPAP）</div>
        <a class="btn" href="/outputs/auto_connector/Auto_Closed_Loop_Report.html" target="_blank">打开闭环报告 →</a>
      </div>
      <div class="kpi">
        <div class="k">副案例 · 食品/包材破坏性抽检</div>
        <div style="font-weight:700;margin:6px 0;">乳品杯盖热封强度（单边 I-MR + 计数型 Kappa）</div>
        <a class="btn" href="/outputs/food_packaging/Food_Closed_Loop_Report.html" target="_blank">打开闭环报告 →</a>
      </div>
      <div class="kpi">
        <div class="k">真实公开工业数据集 · UCI SECOM</div>
        <div style="font-weight:700;margin:6px 0;">半导体晶圆产线 Sensor_477（1,567 批 · 非正态兜底）</div>
        <a class="btn" href="/outputs/uci_secom_real/UCI_SECOM_Real_Report.html" target="_blank">打开真实产线报告 →</a>
      </div>
      <div class="kpi">
        <div class="k">IQC / QMS 供应商质量台账与 SQL 审计</div>
        <div style="font-weight:700;margin:6px 0;">SQLite 4 表分析型 SQL + GB/T 2828.1 OC 曲线看板</div>
        <a class="btn" href="/outputs/qms_iqc/QMS_IQC_SQL_Report.html" target="_blank">打开 QMS SQL 报告 →</a>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>二、GB/T 2828.1-2012 (ISO 2859-1) AQL 一次抽样在线查表与判批</h2>
    <div class="form-row">
      <div><label>交验批量 N *</label><input id="aqlLot" type="number" value="1000" min="2"></div>
      <div>
        <label>接收质量限 AQL</label>
        <select id="aqlVal">
          <option value="0.065">0.065</option><option value="0.10">0.10</option>
          <option value="0.15">0.15</option><option value="0.25">0.25</option>
          <option value="0.40">0.40</option><option value="0.65" selected>0.65</option>
          <option value="1.0">1.0</option><option value="1.5">1.5</option>
          <option value="2.5">2.5</option><option value="4.0">4.0</option>
          <option value="6.5">6.5</option>
        </select>
      </div>
      <div>
        <label>检验水平</label>
        <select id="aqlLevel">
          <option value="S-1">S-1</option><option value="S-2">S-2</option>
          <option value="S-3">S-3</option><option value="S-4">S-4</option>
          <option value="I">一般 I</option><option value="II" selected>一般 II（默认）</option>
          <option value="III">一般 III</option>
        </select>
      </div>
      <div>
        <label>检验严格度</label>
        <select id="aqlSev">
          <option value="normal" selected>正常（表2-A）</option>
          <option value="tightened">加严（表2-B）</option>
          <option value="reduced">放宽（表2-C）</option>
        </select>
      </div>
      <div><label>检出不合格数 d（留空仅查表）</label><input id="aqlDef" type="number" value="2" min="0"></div>
    </div>
    <button class="btn" onclick="runAQL()">查询抽样方案 / 判定来料</button>
    <span id="aqlStatus" style="margin-left:12px;font-size:13px;color:#0d5c63;font-weight:600;"></span>
    <div id="aqlResultArea" style="display:none;margin-top:14px;">
      <div class="kpi-row" id="aqlKpiRow"></div>
      <div id="aqlNote" style="font-size:13px;color:#334155;background:#f8fafc;padding:10px 12px;border-radius:8px;border:1px solid #e2e8f0;"></div>
    </div>
  </div>

  <div class="card">
    <h2>三、自定义 CSV 实时 SPC 分析（上传任意工厂数据，即时计算 Gate 0 + 正态检验 + SPC）</h2>
    <input type="file" id="csvFile" accept=".csv" style="max-width:340px;">
    <div class="form-row">
      <div><label>CTQ 测量列名 *</label><input id="valCol" value="Diameter_mm"></div>
      <div><label>子组列（留空=I-MR）</label><input id="sgCol" value="Subgroup"></div>
      <div><label>规格上限 USL（可选）</label><input id="usl" value="74.05"></div>
      <div><label>规格下限 LSL（可选）</label><input id="lsl" value="73.95"></div>
      <div><label>Phase I 组数（留空=全量）</label><input id="p1" placeholder="如 18"></div>
    </div>
    <button class="btn" onclick="runAnalyze()">立即运行 Gate 0 + SPC 分析</button>
    <span id="status" style="margin-left:12px;font-size:13px;color:#0d5c63;font-weight:600;"></span>
    <div id="resultArea" style="display:none;margin-top:16px;">
      <div class="kpi-row" id="kpiRow"></div>
      <img id="spcImg" alt="实时 SPC 控制图">
      <pre id="jsonOut"></pre>
    </div>
  </div>
</div>

<script>
async function runAQL() {
  const st = document.getElementById('aqlStatus');
  st.textContent = '正在检索 GB/T 2828.1 主表...';
  const defRaw = document.getElementById('aqlDef').value.trim();
  const payload = {
    lot_size: parseInt(document.getElementById('aqlLot').value, 10),
    aql: parseFloat(document.getElementById('aqlVal').value),
    level: document.getElementById('aqlLevel').value,
    severity: document.getElementById('aqlSev').value,
    defectives: defRaw === '' ? null : parseInt(defRaw, 10)
  };
  const resp = await fetch('/api/aql_eval', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (!resp.ok) { st.textContent = '错误: ' + (data.error || resp.statusText); return; }
  st.textContent = '检索完成 ✓';
  document.getElementById('aqlResultArea').style.display = 'block';
  const p = data.plan || data;
  const dec = data.decision || '仅查表';
  const decCls = dec === 'ACCEPT' ? 'ok' : (dec === 'REJECT' ? 'bad' : '');
  document.getElementById('aqlKpiRow').innerHTML = `
    <div class="kpi"><div class="k">样本量字码（箭头追踪）</div><div class="v">${p.initial_code_letter} → ${p.effective_code_letter} (${p.arrow_followed})</div></div>
    <div class="kpi"><div class="k">抽样量 n / 判定准则 Ac / Re</div><div class="v">n=${p.sample_size} · ${p.ac} / ${p.re}</div></div>
    <div class="kpi"><div class="k">批判定结论 / 实测 PPM</div><div class="v ${decCls}">${dec}${data.observed_ppm !== undefined ? ' · ' + data.observed_ppm + ' PPM' : ''}</div></div>
    <div class="kpi"><div class="k">生产方风险 α / 使用方 LQ(10%)</div><div class="v">${p.producer_risk_alpha_pct}% / ${p.lq_10pct_defect_rate_pct}%</div></div>
  `;
  document.getElementById('aqlNote').textContent = data.note || (`方案：N=${p.lot_size}, 水平 ${p.inspection_level}, 严格度 ${p.severity}, 抽检 n=${p.sample_size} (Ac=${p.ac}, Re=${p.re})`);
}

async function runAnalyze() {
  const f = document.getElementById('csvFile').files[0];
  if (!f) { alert('请先选择一个 CSV 文件（例如 data/real_benchmark/montgomery_piston_rings.csv）！'); return; }
  const st = document.getElementById('status');
  st.textContent = '正在运行 Gate 0 + 正态性检验 + SPC 引擎...';
  const csvText = await f.text();
  const payload = {
    csv_text: csvText,
    val_col: document.getElementById('valCol').value.trim(),
    subgroup_col: document.getElementById('sgCol').value.trim() || null,
    usl: document.getElementById('usl').value.trim() ? parseFloat(document.getElementById('usl').value) : null,
    lsl: document.getElementById('lsl').value.trim() ? parseFloat(document.getElementById('lsl').value) : null,
    phase1_end: document.getElementById('p1').value.trim() ? parseInt(document.getElementById('p1').value) : null
  };
  const resp = await fetch('/api/analyze_spc', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (!resp.ok) { st.textContent = '错误: ' + (data.error || resp.statusText); return; }
  st.textContent = '分析完成 ✓';
  document.getElementById('resultArea').style.display = 'block';
  const cap = data.spc.capability_phase1 || {};
  document.getElementById('kpiRow').innerHTML = `
    <div class="kpi"><div class="k">控制图类型 / Phase I 受控</div><div class="v">${data.spc.chart_type.toUpperCase()} · ${data.spc.phase1_in_control ? '受控' : '失控!'}</div></div>
    <div class="kpi"><div class="k">正态性检验 (A-D)</div><div class="v">${cap.normality ? (cap.normality.is_normal ? '正态 ✓' : '非正态!') : '-'}</div></div>
    <div class="kpi"><div class="k">Cp / Cpk / Ppk</div><div class="v">${cap.Cp ?? '-'} / ${cap.Cpk ?? '-'} / ${cap.Ppk ?? '-'}</div></div>
    <div class="kpi"><div class="k">Nelson 判异点数 / 脏数据隔离</div><div class="v">${data.spc.all_alerts.length} 点 / ${data.gate0.quarantined_rows} 条</div></div>
  `;
  document.getElementById('spcImg').src = 'data:image/png;base64,' + data.chart_b64;
  document.getElementById('jsonOut').textContent = JSON.stringify({gate0: data.gate0, capability_phase1: cap}, null, 2);
}
</script>
</body>
</html>
"""


class QMHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # 保持终端清爽，仅在需要时排查
        pass

    def _send(self, status: int, content_type: str, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
            return
        if self.path.startswith("/outputs/"):
            rel = self.path.lstrip("/")
            full = os.path.abspath(os.path.join(ROOT, rel))
            if full.startswith(os.path.abspath(os.path.join(ROOT, "outputs"))) and os.path.isfile(full):
                ctype = "text/html; charset=utf-8" if full.endswith(".html") else "image/png"
                with open(full, "rb") as f:
                    self._send(200, ctype, f.read())
                return
        self._send(404, "text/plain; charset=utf-8", b"Not Found")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/api/aql_eval":
                lot_size = int(payload["lot_size"])
                aql_v = float(payload.get("aql", 0.65))
                lv = str(payload.get("level", "II"))
                sev = str(payload.get("severity", "normal"))
                defectives = payload.get("defectives")
                if defectives is not None:
                    res = aql.evaluate_lot(lot_size, int(defectives), aql=aql_v, level=lv, severity=sev).to_dict()
                else:
                    res = aql.get_sampling_plan(lot_size, aql=aql_v, level=lv, severity=sev).to_dict()
                self._send(200, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8"))
                return

            if self.path == "/api/analyze_spc":
                df = pd.read_csv(io.StringIO(payload["csv_text"]))
                g0 = data_gate.run_data_gate(
                    df, value_col=payload["val_col"],
                    usl=payload.get("usl"), lsl=payload.get("lsl"),
                    order_col=payload.get("subgroup_col"),
                )
                spc_res = spc.run_spc_analysis(
                    g0.clean_df, val_col=payload["val_col"], subgroup_col=payload.get("subgroup_col"),
                    usl=payload.get("usl"), lsl=payload.get("lsl"), phase1_end=payload.get("phase1_end"),
                )
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_png = tf.name
                report.plot_spc_control_chart(spc_res, tmp_png)
                with open(tmp_png, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                os.remove(tmp_png)
                resp = json.dumps({"gate0": g0.to_summary_dict(), "spc": spc_res, "chart_b64": b64}, ensure_ascii=False)
                self._send(200, "application/json; charset=utf-8", resp.encode("utf-8"))
                return

            self._send(404, "application/json", b'{"error":"Not Found"}')
        except Exception as e:
            err = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
            self._send(400, "application/json; charset=utf-8", err)


if __name__ == "__main__":
    host, port = "127.0.0.1", 8765
    print(f"[qmkit v2.1 Web 工作台已启动] 请在浏览器打开: http://{host}:{port}")
    HTTPServer((host, port), QMHandler).serve_forever()
