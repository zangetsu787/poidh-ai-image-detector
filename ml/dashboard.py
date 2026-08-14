"""Live training dashboard for POIDH #323 (stdlib only, no restarts needed).
Reads ml/*.log + ml/runs/runs.csv + nvidia-smi; serves charts at
http://localhost:8460 with 5s auto-refresh. Run: python dashboard.py"""
import csv
import glob
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

ML = r"G:/poidh-ai-image-detector/ml"
PORT = 8460
GPU_HISTORY = []  # ring buffer: [ts, util, mem, temp]


def tail(fname, n=8192):
    try:
        with open(fname, "rb") as f:
            f.seek(0, 2)
            sz = f.tell()
            f.seek(max(0, sz - n))
            return f.read().decode("utf-8", "replace").replace("\r", "")
    except Exception:
        return ""


STEP_RE = re.compile(r"ep (\d+)/(\d+) batch (\d+)/(\d+) loss=([\d.]+)")
VAL_RE = re.compile(r"ep (\d+) val_bacc_thr=([\d.]+) val_bacc_sel=([\d.]+) "
                    r"webproxy_bacc_thr=([\d.]+) webproxy_bacc_sel=([\d.]+)")


def log_state():
    states = {}
    for log in sorted(glob.glob(ML + "/*.log")):
        name = os.path.basename(log).replace(".log", "")
        if "probe" in name:
            continue
        t = tail(log)
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        ep = batch = loss = None
        loss_series = []
        for l in lines:
            m = STEP_RE.search(l)
            if m:
                g = (int(m.group(1)) - 1) * int(m.group(4)) + int(m.group(3))
                loss_series.append([g, round(float(m.group(5)), 5)])
        vline = next((l for l in reversed(lines) if "val_bacc_thr" in l), None)
        for l in reversed(lines):
            m = STEP_RE.search(l)
            if m:
                ep, batch, loss = int(m.group(1)), int(m.group(3)), float(m.group(5))
                break
        states[name] = {"epoch": ep, "batch": batch, "loss": loss,
                        "last_val": vline, "loss_series": loss_series[-240:]}
    return states


def runs_rows():
    out = []
    try:
        with open(os.path.join(ML, "runs", "runs.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.append({k: r.get(k) for k in (
                    "config", "epoch", "train_loss", "val_bacc_thr",
                    "val_bacc_sel", "webproxy_bacc_thr", "webproxy_bacc_sel")})
    except Exception:
        pass
    return out


def gpu():
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu "
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return p.stdout.strip()
    except Exception:
        return ""


def data_json():
    g = gpu()
    if g:
        parts = [x.strip() for x in g.split(",")]
        if len(parts) == 3:
            GPU_HISTORY.append([int(time.time()), int(parts[0]), int(parts[1]), int(parts[2])])
            GPU_HISTORY[:] = GPU_HISTORY[-240:]
    return json.dumps({"logs": log_state(), "runs": runs_rows(),
                       "gpu": g, "gpu_history": GPU_HISTORY})


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>POIDH #323 training</title>
<style>
body{background:#0d1117;color:#e6edf3;font:14px/1.5 system-ui,sans-serif;margin:0;padding:20px}
h1{font-size:18px;margin:0 0 4px} .sub{color:#8b949e;font-size:12px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
canvas{width:100%;height:240px;display:block}
.stat{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.stat div{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px 14px}
.stat b{display:block;font-size:18px;color:#58a6ff}
.legend{color:#8b949e;font-size:12px;margin-top:6px}
</style></head><body>
<h1>POIDH #323 — live training dashboard</h1>
<div class="sub">auto-refresh 5s · cross-gen val + web-proxy @ 0.65 threshold · red dashed = 75% bar</div>
<div class="stat" id="stat"></div>
<div class="grid">
  <div class="card"><div class="legend">balanced accuracy (literal) per epoch — solid=crossgen, thin=webproxy</div><canvas id="bacc"></canvas></div>
  <div class="card"><div class="legend">train loss per epoch</div><canvas id="loss"></canvas></div>
  <div class="card"><div class="legend">live batch loss (EMA-smoothed, last 240 batches)</div><canvas id="live"></canvas></div>
  <div class="card"><div class="legend">GPU util % (20 min history)</div><canvas id="gpu"></canvas></div>
</div>
<script>
const COLS=["#58a6ff","#3fb950","#d29922","#f85149","#bc8cff","#39c5cf"];
function draw(cv,series,opts={}){
  const cx=cv.getContext('2d');const W=cv.width=cv.clientWidth*2,H=cv.height=cv.clientHeight*2;
  cx.clearRect(0,0,W,H);
  cx.strokeStyle='#30363d';cx.lineWidth=1;cx.beginPath();cx.moveTo(0,H-18);cx.lineTo(W,H-18);cx.stroke();
  let colorIx=0;
  for(const[lab,pts]of series){
    if(!pts||!pts.length)continue;
    const color=opts.color||COLS[colorIx++%COLS.length];
    const ys=pts.map(p=>p[1]),xs=pts.map(p=>p[0]);
    const vmin=opts.vmin!=null?opts.vmin:Math.min(...ys);
    const vmax=opts.vmax!=null?opts.vmax:Math.max(...ys);
    const xmin=Math.min(...xs),xmax=Math.max(...xs);
    const X=p=>40+(p[0]-xmin)*(W-50)/((xmax-xmin)||1);
    const Y=v=>H-18-Math.max(0,Math.min(1,(v-vmin)/((vmax-vmin)||1)))*(H-26);
    cx.strokeStyle=color;cx.lineWidth=opts.w||2;cx.beginPath();
    pts.forEach((p,i)=>i?cx.lineTo(X(p),Y(p[1])):cx.moveTo(X(p),Y(p[1])));cx.stroke();
    if(lab){cx.fillStyle=color;cx.font='12px system-ui';cx.fillText(lab,48+colorIx*0,18+(colorIx-1)*0||18);}
  }
  return cv;
}
async function tick(){
  const d=await (await fetch('/data')).json();
  const stat=document.getElementById('stat');
  const parts=[];
  for(const[k,s]of Object.entries(d.logs)){
    parts.push(`<div><b>${s.epoch??'-'}</b>${k}<br>
      <span style="color:#8b949e">b${s.batch??'?'} loss=${s.loss?.toFixed(4)??'-'}</span></div>`);
  }
  parts.push(`<div><b>${d.gpu||'-'}</b>GPU util/memMB/tempC</div>`);
  stat.innerHTML=parts.join('');
  const runs=d.runs.filter(r=>r.val_bacc_thr);
  const byCfg={};for(const r of runs)(byCfg[r.config]=byCfg[r.config]||[]).push(r);
  let i=0;const baccSeries=[],lossSeries=[];
  for(const[cfg,rs]of Object.entries(byCfg)){
    baccSeries.push([cfg,rs.map(r=>[+r.epoch,+r.val_bacc_thr])]);
    baccSeries.push([cfg+' web',rs.map(r=>[+r.epoch,+r.webproxy_bacc_thr])]);
    lossSeries.push([cfg,rs.map(r=>[+r.epoch,+r.train_loss||0])]);
  }
  draw(document.getElementById('bacc'),baccSeries,{vmin:0.45,vmax:1});
  draw(document.getElementById('loss'),lossSeries,{vmin:0});
  // 75% bar on bacc
  const bc=document.getElementById('bacc').getContext('2d');
  const H2=document.getElementById('bacc').height;
  bc.strokeStyle='#f85149';bc.setLineDash([6,4]);bc.beginPath();
  bc.moveTo(40,H2-18-0.25*(H2-26));bc.lineTo(document.getElementById('bacc').width-10,H2-18-0.25*(H2-26));
  bc.stroke();bc.setLineDash([]);bc.fillStyle='#f85149';bc.font='12px system-ui';
  bc.fillText('75% bar',document.getElementById('bacc').width-80,H2-18-0.25*(H2-26)-6);
  // live EMA loss
  const liveSeries=[];
  for(const[k,s]of Object.entries(d.logs)){
    if(!s.loss_series||!s.loss_series.length)continue;
    let ema=null;const pts=[];
    for(const[g,v]of s.loss_series){
      ema=ema==null?v:ema*0.9+v*0.1;pts.push([g,ema]);
    }
    liveSeries.push([k,pts]);
  }
  draw(document.getElementById('live'),liveSeries,{vmin:0});
  // gpu history
  const gh=d.gpu_history||[];
  if(gh.length>2){
    draw(document.getElementById('gpu'),[['util%',gh.map(h=>[h[0],h[1]])]],{vmin:0,vmax:100});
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
