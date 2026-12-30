/* T036 摆放页公共脚本（win/claude/c9edb982，2026-11-14）
 * 只读：头部画面来自 cam_view.py 的 MJPEG 流（:8090/stream/cam_high），本页只在上面叠加 SVG，不连机械臂。
 * 工位系：x 向前、y 向左、原点在两基座中点、基座高度（m）。投影用标定 v3.1 cam_high（OpenCV 模型，k1 k2 p1 p2 k3）。
 */
(function () {
  "use strict";
  const D = window.LAYOUT_DATA;
  const DEG = Math.PI / 180;
  const $ = (s, r) => (r || document).querySelector(s);
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const fmt = (v, n) => (v >= 0 ? "+" : "") + v.toFixed(n === undefined ? 1 : n);
  const cm = (m) => (m * 100).toFixed(1);

  // ---------------------------------------------------------------- camera model
  const CAM = (() => {
    const T = D.cam_high.T_station_cam, K = D.cam_high.K, d = D.cam_high.dist;
    const R = [[T[0][0], T[0][1], T[0][2]], [T[1][0], T[1][1], T[1][2]], [T[2][0], T[2][1], T[2][2]]];
    const t = [T[0][3], T[1][3], T[2][3]];
    return {
      project(P) { // station point -> [u, v] or null (behind the camera)
        const q = [P[0] - t[0], P[1] - t[1], P[2] - t[2]];
        const X = R[0][0] * q[0] + R[1][0] * q[1] + R[2][0] * q[2];
        const Y = R[0][1] * q[0] + R[1][1] * q[1] + R[2][1] * q[2];
        const Z = R[0][2] * q[0] + R[1][2] * q[1] + R[2][2] * q[2];
        if (Z < 0.02) return null;
        const x = X / Z, y = Y / Z, r2 = x * x + y * y;
        const rad = 1 + d[0] * r2 + d[1] * r2 * r2 + (d[4] || 0) * r2 * r2 * r2;
        const xd = x * rad + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x);
        const yd = y * rad + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y;
        return [K[0][0] * xd + K[0][2], K[1][1] * yd + K[1][2]];
      },
    };
  })();

  // ---------------------------------------------------------------- geometry (station, metres)
  const rot = (x, y, h) => [x * Math.cos(h) - y * Math.sin(h), x * Math.sin(h) + y * Math.cos(h)];
  // local frame of an object: origin (ox, oy, oz), local x axis heading hx (deg, CCW from +x station)
  function frame(ox, oy, oz, hx) {
    const h = hx * DEG;
    return (lx, ly, lz) => { const r = rot(lx, ly, h); return [ox + r[0], oy + r[1], oz + lz]; };
  }
  function boxEdges(F, sx, sy, z0, z1) {
    const c = [[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]];
    const lines = [];
    for (const z of [z0, z1]) lines.push(c.concat([c[0]]).map((p) => F(p[0], p[1], z)));
    for (const p of c) lines.push([F(p[0], p[1], z0), F(p[0], p[1], z1)]);
    return lines;
  }
  function circle(F, r, z, n) {
    const pts = [];
    for (let i = 0; i <= n; i++) pts.push(F(r * Math.cos(2 * Math.PI * i / n), r * Math.sin(2 * Math.PI * i / n), z));
    return pts;
  }
  // object models: each returns {lines: [[P..]], marks: [{P, cls}], foot: [[x,y]..] (top-view footprint), label}
  const MODELS = {
    key(p, tz) { // p = [x, y, yaw]: yaw = heading of the long axis root -> head (bow)
      const F = frame(p[0], p[1], tz, p[2]);
      return { lines: boxEdges(F, 0.063, 0.0228, 0, 0.010), marks: [{ P: F(0.0315, 0, 0.010), cls: "head" }],
        foot: [[-0.0315, -0.0114], [0.0315, -0.0114], [0.0315, 0.0114], [-0.0315, 0.0114]].map((q) => F(q[0], q[1], 0)),
        arrow: [F(-0.02, 0, 0), F(0.03, 0, 0)], label: "钥匙" };
    },
    lock(p, tz) { // origin = bottom centre; yaw = heading of local x (keyhole -> slot end)
      const F = frame(p[0], p[1], tz, p[2]);
      const lines = [circle(F, 0.05, 0, 36), circle(F, 0.05, 0.055, 36)];
      for (let i = 0; i < 8; i++) { const a = i * Math.PI / 4; lines.push([F(0.05 * Math.cos(a), 0.05 * Math.sin(a), 0), F(0.05 * Math.cos(a), 0.05 * Math.sin(a), 0.055)]); }
      lines.push([F(-0.006, 0, 0.055), F(0.018, 0, 0.055)]);
      const foot = []; for (let i = 0; i < 36; i++) foot.push(F(0.05 * Math.cos(i * Math.PI / 18), 0.05 * Math.sin(i * Math.PI / 18), 0));
      return { lines, marks: [{ P: F(0, 0, 0.055), cls: "hole" }], foot, arrow: [F(0, 0, 0), F(0.045, 0, 0)], label: "锁" };
    },
    charger(p, tz) { // rotation rel. default; local x heading = rot - 90; bbox centre origin; prongs at local -y
      const F = frame(p[0], p[1], tz + 0.0135, p[2] - 90);
      const lines = boxEdges(F, 0.042, 0.063, -0.0135, 0.0135);
      lines.push([F(-0.012, -0.0315, 0), F(0.012, -0.0315, 0)]);
      const foot = [[-0.021, -0.0315], [0.021, -0.0315], [0.021, 0.0315], [-0.021, 0.0315]].map((q) => F(q[0], q[1], -0.0135));
      return { lines, marks: [{ P: F(0, -0.0315, 0), cls: "prong" }], foot, arrow: [F(0, 0.02, -0.0135), F(0, -0.03, -0.0135)], label: "充电器" };
    },
    socket(p, tz, target) { // rotation rel. default; local x heading = rot - 90; origin bottom centre; outlets on top
      const F = frame(p[0], p[1], tz, p[2] - 90);
      const lines = boxEdges(F, 0.1587, 0.0367, 0, 0.021);
      const ox = [-0.0295, 0.007, 0.0435];
      const marks = ox.map((x, i) => ({ P: F(x, 0.0065, 0.021), cls: i === (target === undefined || target === null ? 2 : target) ? "target" : "outlet" }));
      const foot = [[-0.0794, -0.0184], [0.0794, -0.0184], [0.0794, 0.0184], [-0.0794, 0.0184]].map((q) => F(q[0], q[1], 0));
      return { lines, marks, foot, arrow: [F(-0.06, 0, 0), F(0.07, 0, 0)], label: "插排" };
    },
  };

  // ---------------------------------------------------------------- top view (station x up, y left)
  const TV = { x0: -0.08, x1: 0.62, y0: -0.56, y1: 0.56, W: 760 };
  TV.H = TV.W * (TV.x1 - TV.x0) / (TV.y1 - TV.y0);
  const tv = (x, y) => [TV.W * (TV.y1 - y) / (TV.y1 - TV.y0), TV.H * (TV.x1 - x) / (TV.x1 - TV.x0)];
  function rectXY(svg, x0, x1, y0, y1, cls, label) {
    const a = tv(x1, Math.max(y0, y1)), b = tv(x0, Math.min(y0, y1));
    el("rect", { x: a[0], y: a[1], width: b[0] - a[0], height: b[1] - a[1], class: cls }, svg);
    if (label) { const t = el("text", { x: a[0] + 4, y: a[1] + 14, class: "rlabel " + cls }, svg); t.textContent = label; }
  }
  function drawTop(svg, st) {
    svg.innerHTML = "";
    svg.setAttribute("viewBox", `0 0 ${TV.W} ${TV.H}`);
    // grid every 5 cm
    for (let x = 0; x <= 0.601; x += 0.05) {
      const a = tv(x, TV.y1), b = tv(x, TV.y0);
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: Math.abs(x * 100 % 10) < 1e-6 ? "grid major" : "grid" }, svg);
      if (Math.abs(x * 100 % 10) < 1e-6) { const t = el("text", { x: 4, y: a[1] - 3, class: "tick" }, svg); t.textContent = `x ${Math.round(x * 100)}`; }
    }
    for (let y = -0.55; y <= 0.551; y += 0.05) {
      const a = tv(TV.x1, y), b = tv(TV.x0, y);
      const major = Math.abs(Math.round(y * 100) % 10) === 0;
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: major ? "grid major" : "grid" }, svg);
      if (major) { const t = el("text", { x: a[0] + 2, y: TV.H - 4, class: "tick" }, svg); t.textContent = `y ${Math.round(y * 100)}`; }
    }
    const m0 = tv(TV.x1, 0), m1 = tv(TV.x0, 0);
    el("line", { x1: m0[0], y1: m0[1], x2: m1[0], y2: m1[1], class: "midline" }, svg);
    for (const s of [1, -1]) { const b = tv(0, 0.299 * s); el("circle", { cx: b[0], cy: b[1], r: 13, class: "base" }, svg);
      const t = el("text", { x: b[0], y: b[1] + 4, class: "baselabel" }, svg); t.textContent = s > 0 ? "左臂" : "右臂"; }
    const lbl = el("text", { x: TV.W / 2, y: TV.H - 18, class: "robotlabel" }, svg); lbl.textContent = "↑ 前方（x+）  ·  机器人在下方  ·  单位 cm";
    // regions
    for (const R of st.regions) {
      if (R.kind === "spawn") rectXY(svg, R.x[0], R.x[1], R.y[0], R.y[1], "spawn " + R.obj, R.label);
      if (R.kind === "core") rectXY(svg, R.x[0], R.x[1], R.y[0], R.y[1], "core " + R.obj, R.label);
      if (R.kind === "real") rectXY(svg, R.x[0], R.x[1], R.y[0], R.y[1], "realnow", R.label);
    }
    // all layouts (dots) + demos
    for (const d of st.demoPts) { const a = tv(d[0], d[1]); el("circle", { cx: a[0], cy: a[1], r: 2.2, class: "demo " + d[2] }, svg); }
    for (const L of st.layouts) {
      for (const [obj, p] of L.objs) {
        const a = tv(p[0], p[1]);
        const c = el("circle", { cx: a[0], cy: a[1], r: L === st.sel ? 0 : 3.6, class: `pt ${obj} ${L.ok === false ? "fail" : L.ok ? "ok" : "unk"}` }, svg);
        c.addEventListener("click", () => st.onPick(L));
        const tt = el("title", {}, c); tt.textContent = `${L.id} ${obj} (${cm(p[0])}, ${cm(p[1])}) cm ${L.ok === false ? "仿真失败" : L.ok ? "仿真成功" : ""}`;
      }
    }
    // selected target footprints
    if (st.target) for (const o of st.target) {
      el("polygon", { points: o.m.foot.map((P) => tv(P[0], P[1]).join(",")).join(" "), class: "foot " + o.obj }, svg);
      const a = tv(o.m.arrow[0][0], o.m.arrow[0][1]), b = tv(o.m.arrow[1][0], o.m.arrow[1][1]);
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "arrow", "marker-end": "url(#ah)" }, svg);
    }
    const defs = el("defs", {}, svg);
    const mk = el("marker", { id: "ah", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "ahead" }, mk);
  }

  // ---------------------------------------------------------------- camera overlay
  function polyline2d(P3, step) {
    const out = [];
    for (let i = 0; i + 1 < P3.length; i++) {
      const a = P3[i], b = P3[i + 1];
      const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / step));
      for (let k = 0; k <= n; k++) { if (k === 0 && i > 0) continue; const s = k / n;
        out.push(CAM.project([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])])); }
    }
    const segs = []; let cur = [];
    for (const q of out) { if (q) cur.push(q); else { if (cur.length > 1) segs.push(cur); cur = []; } }
    if (cur.length > 1) segs.push(cur);
    return segs;
  }
  function drawCam(svg, st) {
    svg.innerHTML = "";
    const tz = st.tableZ;
    for (const R of st.regions) {
      if (R.kind !== "core" && R.kind !== "spawn") continue;
      const P = [[R.x[0], R.y[0]], [R.x[1], R.y[0]], [R.x[1], R.y[1]], [R.x[0], R.y[1]], [R.x[0], R.y[0]]].map((q) => [q[0], q[1], tz]);
      for (const s of polyline2d(P, 0.005)) el("polyline", { points: s.map((q) => q.join(",")).join(" "), class: "camregion " + R.kind + " " + R.obj }, svg);
    }
    for (const s of [1, -1]) { const q = CAM.project([0, 0.299 * s, 0]); if (q) { el("path", { d: `M${q[0] - 8},${q[1]} h16 M${q[0]},${q[1] - 8} v16`, class: "basecross" }, svg); } }
    if (st.target) for (const o of st.target) {
      for (const L of o.m.lines) for (const s of polyline2d(L, 0.004)) el("polyline", { points: s.map((q) => q.join(",")).join(" "), class: "camobj " + o.obj }, svg);
      for (const mk of o.m.marks) { const q = CAM.project(mk.P); if (q) el("circle", { cx: q[0], cy: q[1], r: mk.cls === "target" ? 5 : 3.5, class: "cammark " + mk.cls }, svg); }
    }
  }

  // ---------------------------------------------------------------- page controller
  window.PlacementPage = function (cfg) {
    const st = { tableZ: D.meta.table_z_real, regions: [], layouts: [], demoPts: [], target: null, sel: null, filter: cfg.defaultFilter };
    const top = $("#topview"), cam = $("#camsvg"), img = $("#camimg");
    const host = location.hostname || "127.0.0.1";
    // ?cam=http://127.0.0.1:18090 when the viewer is reached through a tunnel (e.g. from the Windows machine)
    const camBase = new URLSearchParams(location.search).get("cam") || `http://${host}:8090`;
    img.src = `${camBase}/stream/cam_high`;
    img.addEventListener("error", () => { $("#camstatus").textContent = `连不上 ${camBase} —— 在 franka 上开头部画面：~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py --host 0.0.0.0（只读，不动臂）`; $("#camstatus").className = "status bad"; });
    img.addEventListener("load", () => { $("#camstatus").textContent = `头部画面：${camBase}/stream/cam_high`; $("#camstatus").className = "status ok"; });

    function setTarget(objs, id, info) {
      st.target = objs.map(([obj, p, extra]) => ({ obj, p, m: MODELS[obj](p, st.tableZ, extra) }));
      $("#targetid").textContent = id;
      $("#targetinfo").innerHTML = objs.map(([obj, p]) => `<div class="tline"><span class="sw ${obj}"></span><b>${MODELS[obj](p, 0).label}</b> x ${cm(p[0])} cm · y ${fmt(p[1] * 100)} cm · ${cfg.yawName[obj]} ${fmt(p[2], 0)}°</div>`).join("") + (info || "");
      for (const [obj, p] of objs) { const f = $(`#in_${obj}`); if (f) { f.querySelector(".ix").value = cm(p[0]); f.querySelector(".iy").value = (p[1] * 100).toFixed(1); f.querySelector(".iyaw").value = p[2].toFixed(0); } }
      redraw();
    }
    st.onPick = (L) => { st.sel = L; setTarget(L.objs, L.id, L.info); };
    function rebuild() {
      const f = st.filter;
      st.regions = cfg.regions(f);
      st.layouts = cfg.layouts(f);
      st.demoPts = cfg.demoPts(f);
      const sel = $("#layoutsel");
      sel.innerHTML = st.layouts.map((L, i) => `<option value="${i}">${L.id}${L.ok === true ? " ✓" : L.ok === false ? " ✗" : ""}</option>`).join("");
      $("#counts").textContent = cfg.counts(f, st.layouts);
      $("#ranges").innerHTML = cfg.rangesHtml(f);
      if (st.layouts.length) st.onPick(st.layouts[0]); else redraw();
    }
    function redraw() { drawTop(top, st); drawCam(cam, st); }
    $("#layoutsel").addEventListener("change", (e) => st.onPick(st.layouts[+e.target.value]));
    $("#rand").addEventListener("click", () => { const ok = st.layouts.filter((L) => L.ok !== false); const L = ok[Math.floor(Math.random() * ok.length)]; $("#layoutsel").value = st.layouts.indexOf(L); st.onPick(L); });
    $("#manual").addEventListener("click", () => {
      const objs = cfg.objs.map((obj) => { const f = $(`#in_${obj}`); return [obj, [+f.querySelector(".ix").value / 100, +f.querySelector(".iy").value / 100, +f.querySelector(".iyaw").value]]; });
      st.sel = null; setTarget(objs, "手动输入");
    });
    $("#shim").addEventListener("change", (e) => { st.tableZ = e.target.checked ? D.meta.table_z_sim : D.meta.table_z_real; if (st.target) setTarget(st.target.map((o) => [o.obj, o.p]), $("#targetid").textContent); });
    for (const r of document.querySelectorAll("input[name=filter]")) r.addEventListener("change", (e) => { st.filter = e.target.value; rebuild(); });
    $("#showregions").addEventListener("change", (e) => { cam.classList.toggle("noregions", !e.target.checked); });
    rebuild();
  };
  window.PlacementUtil = { cm, fmt, D };
})();
