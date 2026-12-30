"""T022 InsertKey 关键点人工点选 / 审阅网页工具（2026-11-12，win/claude/1fb48433）。只用 Python 标准库。

    python3 ik_click.py --dir <工作目录> [--port 8092] [--host 127.0.0.1]
    然后浏览器打开 http://127.0.0.1:8092

<工作目录>/manifest.json：{"items": [{"id", "episode", "frame", "image"(相对路径), "mode": "click"|"review",
                                       "points": [[u, v] | null] * 8（review 时的自动标签）, "note"}]}
结果追加写到 <工作目录>/results.jsonl（每完成一张一行；同一 id 以最后一行为准），刷新页面会从上次停下的地方继续。

click  ：按顺序点 8 个点（钥匙 5 + 锁 3）。看不见的点按"看不见"（键盘 v）。z / Backspace 撤销上一个点。
         8 个点都处理完自动保存并进入下一张。鼠标附近有 4 倍放大镜。
review ：画面上叠着自动标签，y = 对（各点都在实物对应位置 2-3 像素内）/ n = 不对 / s = 看不清、不确定。
←/→ 翻页（已完成的也可以回去重做）。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAMES = ["钥匙尖", "齿1外缘(近尖)", "齿2外缘", "刀身根部", "钥匙柄中心", "锁:圆孔中心", "锁:键槽末端", "锁:圆孔远端"]

PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>InsertKey 关键点点选</title>
<style>
body{margin:0;font:14px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;background:#1d1f23;color:#e6e6e6;display:flex;gap:14px;padding:12px}
#left{position:relative}#cv{cursor:crosshair;background:#000;display:block}
#lens{position:absolute;pointer-events:none;width:180px;height:180px;border-radius:50%;border:2px solid #ffd54a;display:none;overflow:hidden}
#side{width:330px}h2{font-size:16px;margin:4px 0 8px}
.pt{padding:3px 8px;border-radius:4px;margin:2px 0;display:flex;justify-content:space-between}
.cur{background:#3b4a6b;outline:1px solid #8fb3ff}.done{color:#8fd18f}.inv{color:#999}
button{background:#3a3f48;color:#eee;border:1px solid #555;border-radius:4px;padding:6px 10px;margin:3px 3px 3px 0;cursor:pointer;font-size:14px}
button:hover{background:#4a515c}.ok{background:#2e6b3a}.bad{background:#7a2e2e}
#msg{min-height:20px;color:#ffd54a}small{color:#aaa}
</style></head><body>
<div id="left"><canvas id="cv" width="960" height="720"></canvas><div id="lens"><canvas id="lc" width="180" height="180"></canvas></div></div>
<div id="side">
 <h2 id="title">…</h2><div id="prog"></div><div id="msg"></div>
 <div id="clickui">
  <div id="plist"></div>
  <button onclick="invisible()">看不见 (v)</button><button onclick="undo()">撤销 (z)</button>
  <button onclick="resetItem()">本张重点</button>
 </div>
 <div id="reviewui" style="display:none">
  <p>自动标签对吗？（每个点是否落在实物对应位置 2-3 像素内）</p>
  <button class="ok" onclick="review('y')">对 (y)</button><button class="bad" onclick="review('n')">不对 (n)</button>
  <button onclick="review('s')">看不清 (s)</button>
 </div>
 <div><button onclick="go(-1)">← 上一张</button><button onclick="go(1)">下一张 →</button></div>
 <h2>关键点在哪</h2>
 <p>仿真标好的示范图（新标签页打开，红 = 钥匙 1-5，蓝 = 锁 6-8）：
  <a href="/img/demo/t022_demo_0.jpg" target="_blank" style="color:#8fb3ff">示范 1</a>
  <a href="/img/demo/t022_demo_1.jpg" target="_blank" style="color:#8fb3ff">示范 2</a>
  <a href="/img/demo/t022_demo_2.jpg" target="_blank" style="color:#8fb3ff">示范 3</a>
  <a href="/img/demo/t022_demo_3.jpg" target="_blank" style="color:#8fb3ff">示范 4</a></p>
 <p style="color:#ffd54a"><b>只点能明确认出来的点，拿不准的一律按 v。</b>一般能认出：4 刀身根部、5 钥匙柄中心、6 圆孔中心、7 键槽末端；
 1 钥匙尖能看到刀身末端时点；2、3（齿）和 8（孔边）经常和别的点重叠或被刀身挡住，看不清就 v。</p>
 <svg width="320" height="250" viewBox="0 0 320 250">
  <g stroke="#ccc" fill="none" stroke-width="2">
   <rect x="40" y="10" width="40" height="40" rx="8"/><rect x="54" y="50" width="12" height="160"/>
   <polyline points="66,90 92,100 66,112"/><polyline points="66,125 92,135 66,147"/>
   <circle cx="225" cy="130" r="80"/><circle cx="215" cy="130" r="18"/><rect x="215" y="121" width="60" height="18"/>
  </g>
  <g font-size="12" fill="#ffd54a">
   <circle cx="60" cy="212" r="4"/><text x="72" y="216">1 钥匙尖（刀身最下端）</text>
   <circle cx="92" cy="135" r="4"/><text x="98" y="150">2 齿1外缘（离尖近的齿）</text>
   <circle cx="92" cy="100" r="4"/><text x="98" y="96">3 齿2外缘</text>
   <circle cx="60" cy="58" r="4"/><text x="72" y="70">4 刀身根部</text>
   <circle cx="60" cy="30" r="4"/><text x="88" y="30">5 钥匙柄中心</text>
   <circle cx="215" cy="130" r="4"/><text x="150" y="182">6 圆孔中心</text>
   <circle cx="275" cy="130" r="4"/><text x="250" y="112">7 键槽末端</text>
   <circle cx="197" cy="130" r="4"/><text x="150" y="200">8 圆孔远端（背离键槽那侧的孔边）</text>
  </g>
  <text x="10" y="240" font-size="11" fill="#aaa">左：钥匙侧视（齿在一侧）；右：锁顶俯视。点的都是在画面里看到的位置。</text>
 </svg>
 <p><small>右腕画面里：两指之间的灰色方块是钥匙柄（点 5 在它中心，点 4 在它和刀身相接处），刀身是从它往画面上方伸出的细灰条，
 最上端是钥匙尖（点 1），齿在刀身一侧的小台阶上（点 2 离尖近，点 3 离尖远）。浅青色圆盘是锁顶（画面偏青是相机白平衡），
 上面的黑色"圆孔 + 键槽"：圆孔中心点 6，键槽末端点 7，圆孔背离键槽那侧的边点 8。被挡住或出了画面的点按"看不见"。</small></p>
 <small>键盘：v 看不见，z 撤销，y/n/s 审阅，← → 翻页。每张完成自动保存。</small>
</div>
<script>
const NAMES = __NAMES__;
let items = [], done = {}, idx = 0, pts = [], img = new Image(), mouse = null;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), S = 1.5;
const lens = document.getElementById('lens'), lc = document.getElementById('lc').getContext('2d');
async function load(){
  const r = await fetch('/api/state'); const j = await r.json(); items = j.items; done = j.done;
  idx = items.findIndex(it => !(it.id in done)); if (idx < 0) idx = 0; show();
}
function cur(){ return items[idx]; }
function show(){
  const it = cur(); if (!it) return;
  const d = done[it.id];
  pts = (it.mode === 'click' && d && d.points) ? d.points.slice() : [];
  document.getElementById('clickui').style.display = it.mode === 'click' ? '' : 'none';
  document.getElementById('reviewui').style.display = it.mode === 'review' ? '' : 'none';
  document.getElementById('title').textContent = `${it.mode === 'click' ? '点选' : '审阅'}：第 ${it.episode} 条 / 帧 ${it.frame}`;
  const nd = items.filter(x => x.id in done).length;
  document.getElementById('prog').textContent = `第 ${idx + 1} / ${items.length} 张，已完成 ${nd} 张` + (d ? '（这张已完成，可重做）' : '') + (it.note ? ' | ' + it.note : '');
  img = new Image(); img.onload = draw; img.src = '/img/' + encodeURIComponent(it.image) + '?t=' + it.id;
  msg('');
}
function msg(t){ document.getElementById('msg').textContent = t; }
function draw(){
  ctx.drawImage(img, 0, 0, 640 * S, 480 * S);
  const it = cur();
  const P = it.mode === 'review' ? (it.points || []) : pts;
  P.forEach((p, i) => { if (!p) return; mark(p[0] * S, p[1] * S, i); });
  if (it.mode === 'click') {
    const html = NAMES.map((n, i) => {
      const s = i < pts.length ? (pts[i] ? 'done' : 'inv') : (i === pts.length ? 'cur' : '');
      const v = i < pts.length ? (pts[i] ? `(${pts[i][0].toFixed(1)}, ${pts[i][1].toFixed(1)})` : '看不见') : '';
      return `<div class="pt ${s}"><span>${i + 1} ${n}</span><span>${v}</span></div>`; }).join('');
    document.getElementById('plist').innerHTML = html;
  }
  if (mouse) drawLens();
}
function mark(x, y, i){
  ctx.strokeStyle = i < 5 ? '#ff5a5a' : '#4ad0ff'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x + 7, y); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7); ctx.stroke();
  ctx.fillStyle = '#fff'; ctx.font = '13px sans-serif'; ctx.fillText(String(i + 1), x + 6, y - 6);
}
function drawLens(){
  const Z = 4, R = 90, sx = mouse.x / S, sy = mouse.y / S;
  lc.imageSmoothingEnabled = false; lc.fillStyle = '#000'; lc.fillRect(0, 0, 180, 180);
  lc.drawImage(img, sx - R / Z, sy - R / Z, 2 * R / Z, 2 * R / Z, 0, 0, 180, 180);
  lc.strokeStyle = '#ffd54a'; lc.beginPath(); lc.moveTo(90, 70); lc.lineTo(90, 110); lc.moveTo(70, 90); lc.lineTo(110, 90); lc.stroke();
  lens.style.left = (mouse.x + 20) + 'px'; lens.style.top = (mouse.y - 200 < 0 ? mouse.y + 20 : mouse.y - 200) + 'px'; lens.style.display = 'block';
}
cv.addEventListener('mousemove', e => { const b = cv.getBoundingClientRect(); mouse = {x: e.clientX - b.left, y: e.clientY - b.top}; draw(); });
cv.addEventListener('mouseleave', () => { mouse = null; lens.style.display = 'none'; draw(); });
cv.addEventListener('click', e => {
  const it = cur(); if (it.mode !== 'click' || pts.length >= 8) return;
  const b = cv.getBoundingClientRect(); pts.push([(e.clientX - b.left) / S, (e.clientY - b.top) / S]); after();
});
function invisible(){ if (cur().mode === 'click' && pts.length < 8) { pts.push(null); after(); } }
function undo(){ if (pts.length) { pts.pop(); draw(); } }
function resetItem(){ pts = []; draw(); }
async function after(){ draw(); if (pts.length === 8) { await save({points: pts}); go(1, true); } }
async function review(k){ if (cur().mode !== 'review') return; await save({verdict: k}); go(1, true); }
async function save(extra){
  const it = cur(); const rec = Object.assign({id: it.id, episode: it.episode, frame: it.frame, mode: it.mode, t: Date.now() / 1000}, extra);
  const r = await fetch('/api/save', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(rec)});
  if (!r.ok) { msg('保存失败！请不要关页面，告诉 Claude'); throw new Error('save'); }
  done[it.id] = rec; msg('已保存');
}
function go(d, auto){
  let n = idx + d;
  if (auto) { const k = items.findIndex((it, i) => i > idx && !(it.id in done)); n = k >= 0 ? k : idx + 1; }
  if (n >= items.length) { msg('全部完成，谢谢！可以关掉页面了。'); return; }
  if (n < 0) return; idx = n; show();
}
document.addEventListener('keydown', e => {
  if (e.key === 'v') invisible(); else if (e.key === 'z' || e.key === 'Backspace') { e.preventDefault(); undo(); }
  else if (e.key === 'y' || e.key === 'n' || e.key === 's') review(e.key);
  else if (e.key === 'ArrowLeft') go(-1); else if (e.key === 'ArrowRight') go(1);
});
load();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    items = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["items"]
    res_path = root / "results.jsonl"
    lock = threading.Lock()
    page = PAGE.replace("__NAMES__", json.dumps(NAMES, ensure_ascii=False)).encode("utf-8")

    def done():
        out = {}
        if res_path.is_file():
            for line in res_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line); out[r["id"]] = r
        return out

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            from urllib.parse import unquote, urlparse
            p = urlparse(self.path).path
            if p == "/":
                return self.send(200, page, "text/html; charset=utf-8")
            if p == "/api/state":
                with lock:
                    return self.send(200, json.dumps(dict(items=items, done=done()), ensure_ascii=False).encode("utf-8"))
            if p.startswith("/img/"):
                f = (root / unquote(p[5:])).resolve()
                if root not in f.parents or not f.is_file():
                    return self.send(404, b"{}")
                return self.send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "image/jpeg")
            self.send(404, b"{}")

        def do_POST(self):
            if self.path != "/api/save":
                return self.send(404, b"{}")
            try:
                rec = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                assert isinstance(rec.get("id"), str)
                rec["saved_at"] = time.strftime("%F %T")
                with lock, open(res_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.send(200, b'{"ok": true}')
            except Exception as e:  # noqa: BLE001
                self.send(400, json.dumps({"error": repr(e)}).encode())

    srv = ThreadingHTTPServer((a.host, a.port), H)
    n_click = sum(1 for it in items if it["mode"] == "click"); n_rev = len(items) - n_click
    print(f"InsertKey 点选工具: http://{a.host}:{a.port}  （点选 {n_click} 张，审阅 {n_rev} 张；结果 {res_path}）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
