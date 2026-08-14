"""Live training dashboard for POIDH #323 (stdlib only, no restarts needed).
Reads ml/*.log + ml/runs/runs.csv + nvidia-smi; serves charts at
http://localhost:8460 with 5s auto-refresh. Run: python dashboard.py"""
import csv
import glob
import json
import os
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ML = r"G:/poidh-ai-image-detector/ml"
PORT = 8460

EP_RE = re.compile(r"ep (\d+)/(\d+) batch (\d+)/(\d+) loss=([\d.]+)")
VAL_RE = re.compile(r"ep (\d+) val_bacc_thr=([\d.]+) val_bacc_sel=([\d.]+) "
                    r"webproxy_bacc_thr=([\d.]+) webproxy_bacc_sel=([\d.]+)")


def tail(fname, n=4000):
    try:
        with open(fname, "rb") as f:
            f.seek(0, 2)
            sz = f.tell()
            f.seek(max(0, sz - n))
            return f.read().decode("utf-8", "replace").replace("\r", "")
    except Exception:
        return ""


def log_state():
    states = {}
    for log in sorted(glob.glob(ML + "/*.log")):
        name = os.path.basename(log).replace(".log", "")
        if "probe" in name:
            continue
        t = tail(log)
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        ep = batch = loss = None
        vline = None
        for l in reversed(lines):
            m = EP_RE.search(l)
            if m and ep is None:
                ep, total, batch, total_b, loss = (int(m.group(1)), int(m.group(2)),
                                                   int(m.group(3)), int(m.group(4)),
                                                   float(m.group(5)))
            if "val_bacc_thr" in l and vline is None:
                vline = l
            if ep is not None and vline is not None:
                break
        states[name] = {"epoch": ep, "batch": batch, "loss": loss, "last_val": vline}
    return states


def runs_rows():
    out = []
    try:
        with open(os.path.join(ML, "runs", "runs.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                keep = {k: r.get(k) for k in ("config", "epoch", "train_loss",
                                              "val_bacc_thr", "val_bacc_sel",
                                              "webproxy_bacc_thr", "webproxy_bacc_sel")}
                out.append(keep)
    except Exception:
        pass
    return out


def gpu():
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return p.stdout.strip()
    except Exception:
        return ""


def data_json():
    return json.dumps({"logs": log_state(), "runs": runs_rows(), "gpu": gpu()})


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>POIDH #323 training</title>
<style>
body{background:#0d1117;color:#e6edf3;font:14px/1.5 system-ui,sans-serif;margin:0;padding:20px}
h1{font-size:18px;margin:0 0 4px} .sub{color:#8b949e;font-size:12px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
canvas{width:100%;height:260px;display:block}
.stat{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.stat div{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px 14px}
.stat b{display:block;font-size:18px;color:#58a6ff}
.legend{color:#8b949e;font-size:12px;margin-top:6px}
</style></head><body>
<h1>POIDH #323 — live training dashboard</h1>
<div class="sub">auto-refresh 5s · cross-gen val + web-proxy @ 0.65 threshold · bar = 75%</div>
<div class="stat" id="stat"></div>
<div class="grid">
  <div class="card"><div class="legend">balanced accuracy (literal) per epoch</div><canvas id="bacc"></canvas></div>
  <div class="card"><div class="legend">train loss per epoch</div><canvas id="loss"></canvas></div>
</div>
<script>
const COLS=["#58a6ff","#3fb950","#d29922","#f85149","#bc8cff","#39c5cf"];
function line(ctx,pts,color,w=2){if(!pts.length)return;ctx.strokeStyle=color;ctx.lineWidth=w;
  ctx.beginPath();pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.stroke();}
async function tick(){
  const d=await (await fetch('/data')).json();
  const stat=document.getElementById('stat');
  const parts=[];
  for(const[k,s]of Object.entries(d.logs)){
    parts.push(`<div><b>${s.epoch??'-'}/${s.batch?'20':'-'}</b>${k}<br>
      <span style="color:#8b949e">ep${s.epoch??'?'} b${s.batch??'?'} loss=${s.loss?.toFixed(4)??'-'}</span></div>`);
  }
  parts.push(`<div><b>${d.gpu||'-'}</b>GPU</div>`);
  stat.innerHTML=parts.join('');
  const runs=d.runs.filter(r=>r.val_bacc_thr);
  const byCfg={};
  for(const r of runs)(byCfg[r.config]=byCfg[r.config]||[]).push(r);
  for(const[id,key]of [['bacc','val_bacc_thr'],['bacc','webproxy_bacc_thr'],['loss','train_loss']]){
    const cv=document.getElementById(id);const cx=cv.getContext('2d');
    const W=cv.width=cv.clientWidth*2,H=cv.height=cv.clientHeight*2;cx.clearRect(0,0,W,H);
    cx.strokeStyle='#30363d';cx.beginPath();cx.moveTo(0,H-20);cx.lineTo(W,H-20);cx.stroke();
    let i=0;
    for(const[cfg,rs]of Object.entries(byCfg)){
      const color=COLS[i++%COLS.length];
      const vmin=key==='loss'?0:0.5,vmax=key==='loss'?Math.max(...rs.map(r=>+r.train_loss||0),1):1;
      const pts=rs.map(r=>[40+(+r.epoch-1)*(W-50)/19,H-20-(Math.max(0,Math.min(1,(+r[key]-vmin)/(vmax-vmin)))*(H-30))]);
      line(cx,pts,color,key==='loss'?1.5:2.5);
    }
    if(id==='bacc'){ // 75% bar
      const y=H-20-0.25*(H-30);cx.strokeStyle='#f85149';cx.setLineDash([6,4]);
      cx.beginPath();cx.moveTo(40,y);cx.lineTo(W-10,y);cx.stroke();cx.setLineDash([]);
      cx.fillStyle='#f85149';cx.fillText('75% bar',W-80,y-6);
    }
  }
  setTimeout(tick,5000);
}
tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/data":
            body = data_json().encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
        else:
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"dashboard on http://localhost:{PORT}")
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
