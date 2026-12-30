/* T049 三任务摆放引导（win/claude/17ebf621，2026-11-21）。只读：头部画面来自 cam_view.py，本页只叠加 SVG。
 * 数据：placement/layout_data.js（cam_high 标定 v3.1）、plug_t1/plug_data.js、t3_insertkey/t3_data.js、placement/egg_data.js、real_data.js（真机逐布局结果）。
 * 几何模型复制自 placement.js（钥匙 / 锁 / 充电器 / 插排）和 placement/fillegg.html（篮子 / 蛋托 / 蛋）。
 */
(function () {
  "use strict";
  const LD = window.LAYOUT_DATA, PD = window.PLUG_DATA, KD = window.T1_DATA, ED = window.EGG_DATA, RD = window.REAL_DATA;
  const DEG = Math.PI / 180, TZ = -0.01;
  const $ = (s) => document.querySelector(s);
  const el = (tag, attrs, parent) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs || {}) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const cm = (m) => (m * 100).toFixed(1), sg = (m) => (m >= 0 ? "+" : "−") + Math.abs(m * 100).toFixed(1), dg = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(0) + "°";
  const angd = (a, b) => { let d = ((a - b) % 360 + 540) % 360 - 180; return Math.abs(d); };
  const pct = (a, b) => (b ? Math.round(100 * a / b) + "%" : "—");

  // ---------------------------------------------------------------- camera (real cam_high, OpenCV k1 k2 p1 p2 k3)
  const CAM = (() => {
    const T = LD.cam_high.T_station_cam, K = LD.cam_high.K, d = LD.cam_high.dist;
    const R = [0, 1, 2].map((i) => [T[i][0], T[i][1], T[i][2]]), t = [T[0][3], T[1][3], T[2][3]];
    return { project(P) {
      const q = [P[0] - t[0], P[1] - t[1], P[2] - t[2]];
      const X = R[0][0] * q[0] + R[1][0] * q[1] + R[2][0] * q[2], Y = R[0][1] * q[0] + R[1][1] * q[1] + R[2][1] * q[2], Z = R[0][2] * q[0] + R[1][2] * q[1] + R[2][2] * q[2];
      if (Z < 0.02) return null;
      const x = X / Z, y = Y / Z, r2 = x * x + y * y, rad = 1 + d[0] * r2 + d[1] * r2 * r2 + (d[4] || 0) * r2 * r2 * r2;
      return [K[0][0] * (x * rad + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x)) + K[0][2], K[1][1] * (y * rad + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y) + K[1][2]];
    } };
  })();

  // ---------------------------------------------------------------- object models (station metres)
  const rot = (x, y, h) => [x * Math.cos(h) - y * Math.sin(h), x * Math.sin(h) + y * Math.cos(h)];
  const frame = (ox, oy, oz, hx) => { const h = hx * DEG; return (lx, ly, lz) => { const r = rot(lx, ly, h); return [ox + r[0], oy + r[1], oz + lz]; }; };
  function boxEdges(F, sx, sy, z0, z1) {
    const c = [[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]], L = [];
    for (const z of [z0, z1]) L.push(c.concat([c[0]]).map((p) => F(p[0], p[1], z)));
    for (const p of c) L.push([F(p[0], p[1], z0), F(p[0], p[1], z1)]);
    return L;
  }
  const circ = (cx, cy, r, z, n) => { const P = []; for (let i = 0; i <= n; i++) P.push([cx + r * Math.cos(2 * Math.PI * i / n), cy + r * Math.sin(2 * Math.PI * i / n), z]); return P; };
  const MODELS = {
    key(p, tz) {
      const F = frame(p[0], p[1], tz, p[2]);
      return { lines: boxEdges(F, 0.063, 0.0228, 0, 0.010), marks: [{ P: F(0.0315, 0, 0.010), cls: "head" }],
        foot: [[[-0.0315, -0.0114], [0.0315, -0.0114], [0.0315, 0.0114], [-0.0315, 0.0114]].map((q) => F(q[0], q[1], 0))], arrow: [F(-0.02, 0, 0), F(0.03, 0, 0)], label: "钥匙" };
    },
    lock(p, tz) {
      const F = frame(p[0], p[1], tz, p[2]), O = frame(p[0], p[1], 0, p[2]);
      const lines = [circ(p[0], p[1], 0.05, tz, 36), circ(p[0], p[1], 0.05, tz + 0.055, 36)];
      for (let i = 0; i < 8; i++) { const a = i * Math.PI / 4; lines.push([F(0.05 * Math.cos(a), 0.05 * Math.sin(a), 0), F(0.05 * Math.cos(a), 0.05 * Math.sin(a), 0.055)]); }
      lines.push([F(-0.006, 0, 0.055), F(0.018, 0, 0.055)]);
      return { lines, marks: [{ P: F(0, 0, 0.055), cls: "hole" }], foot: [circ(p[0], p[1], 0.05, 0, 36)], arrow: [O(0, 0, 0), O(0.045, 0, 0)], label: "锁" };
    },
    charger(p, tz) {
      const F = frame(p[0], p[1], tz + 0.0135, p[2] - 90);
      const lines = boxEdges(F, 0.042, 0.063, -0.0135, 0.0135);
      lines.push([F(-0.012, -0.0315, 0), F(0.012, -0.0315, 0)]);
      return { lines, marks: [{ P: F(0, -0.0315, 0), cls: "prong" }], foot: [[[-0.021, -0.0315], [0.021, -0.0315], [0.021, 0.0315], [-0.021, 0.0315]].map((q) => F(q[0], q[1], -0.0135))],
        arrow: [F(0, 0.02, -0.0135), F(0, -0.03, -0.0135)], label: "充电器" };
    },
    socket(p, tz, target) {
      const F = frame(p[0], p[1], tz, p[2] - 90);
      const lines = boxEdges(F, 0.1587, 0.0367, 0, 0.021);
      const marks = [-0.0295, 0.007, 0.0435].map((x, i) => ({ P: F(x, 0.0065, 0.021), cls: i === (target === undefined || target === null || target < 0 ? 2 : target) ? "target" : "outlet" }));
      return { lines, marks, foot: [[[-0.0794, -0.0184], [0.0794, -0.0184], [0.0794, 0.0184], [-0.0794, 0.0184]].map((q) => F(q[0], q[1], 0))], arrow: [F(-0.06, 0, 0), F(0.07, 0, 0)], label: "插排" };
    },
    basket(p, tz, eggsRel) {   // p = [x, y]; eggsRel = [[dx, dy, heading]]
      const BR = 0.1097, BH = 0.0874, R0 = 0.07, EGG_DZ = 0.038;
      const lines = [circ(p[0], p[1], BR, tz + BH, 48), circ(p[0], p[1], R0, tz, 36)];
      for (let i = 0; i < 8; i++) { const a = i * Math.PI / 4; lines.push([[p[0] + R0 * Math.cos(a), p[1] + R0 * Math.sin(a), tz], [p[0] + BR * Math.cos(a), p[1] + BR * Math.sin(a), tz + BH]]); }
      const egg = (cx, cy, hd, z, s) => { const a = hd * DEG, P = []; for (let i = 0; i <= 28; i++) { const t = 2 * Math.PI * i / 28, u = 0.029 * s * Math.cos(t), v = 0.0205 * s * Math.sin(t); P.push([cx + u * Math.cos(a) - v * Math.sin(a), cy + u * Math.sin(a) + v * Math.cos(a), z]); } return P; };
      const E = eggsRel || [], eggs = E.map((e) => egg(p[0] + e[0], p[1] + e[1], e[2], tz + EGG_DZ, 1.0));
      return { lines, extra: [["egg", eggs]], marks: [{ P: [p[0], p[1], tz + 0.01], cls: "centre" }],
        foot: [circ(p[0], p[1], BR, 0, 48)], footExtra: [["egg", E.map((e) => egg(p[0] + e[0], p[1] + e[1], e[2], 0, 1.0))]], label: "篮子中心" };
    },
    holder(p, tz) {   // real holder: grey 2x2 tray ~100 x 100 mm, no lid
      const CUPS = [[-0.028, 0.027], [-0.028, -0.027], [0.028, 0.027], [0.028, -0.027]];
      const c = [[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05], [-0.05, -0.05]];
      const lines = [c.map((q) => [p[0] + q[0], p[1] + q[1], tz]), c.map((q) => [p[0] + q[0], p[1] + q[1], tz + 0.04])];
      for (const q of c.slice(0, 4)) lines.push([[p[0] + q[0], p[1] + q[1], tz], [p[0] + q[0], p[1] + q[1], tz + 0.04]]);
      for (const q of CUPS) lines.push(circ(p[0] + q[0], p[1] + q[1], 0.019, tz + 0.045, 20));
      return { lines, marks: CUPS.map((q) => ({ P: [p[0] + q[0], p[1] + q[1], tz + 0.04], cls: "cup" })), foot: [c.slice(0, 4).map((q) => [p[0] + q[0], p[1] + q[1], 0])], label: "蛋托（4 杯中心）" };
    },
  };

  // ---------------------------------------------------------------- task definitions
  const GROUP_CN = ["真机成功", "推荐", "备选", "真机未成功", "其它"];
  const cardNum = (c) => parseInt(c, 10);
  const realBox = (pts, pad) => { if (!pts.length) return null; const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    return { x: [Math.min(...xs) - pad, Math.max(...xs) + pad], y: [Math.min(...ys) - pad, Math.max(...ys) + pad] }; };
  // egg_run.sh cards all say tier T1, but from 11-16 15:20 on the wrist KPNet was the real-data post-trained one (kp-egg-wrist-real-v1)
  const trialTier = (t) => t.card && t.card.startsWith("egg_") ? (t.t < "11-16 15:20" ? "腕部仿真" : "T3 腕部后训练") : (t.tier || "");
  const trialsHtml = (r) => !r ? "" : `<div class="trials">${r.trials.map((t) => `<span class="${t.ok ? "ok" : t.part ? "part" : "bad"}">${t.t} ${trialTier(t)} ${/^\d+$/.test(t.card) ? "卡" + t.card : ""} ${t.r}</span>`).join("")}</div>`;
  const realCell = (r) => !r ? "—" : `<span class="${r.ok ? "ok" : "bad"}">${r.ok}/${r.tries}</span>${r.partial ? ` <span class="part">+${r.partial} 部分</span>` : ""}`;

  // ---- PlugCharger (right grasp -> handover -> left insert)
  function plugTask() {
    const realKey = (id) => id.replace(/^s1_/, "seed1_");
    const L0 = PD.layouts.filter((L) => L.mode === "R->L").map((L) => {
      const r = RD.plug[realKey(L.id)] || null;
      const cards = (L.cards || []).filter((c) => c[0] === "1");
      const c1 = cards.find((c) => (cardNum(c) >= 110 && cardNum(c) <= 129) || (cardNum(c) >= 140 && cardNum(c) <= 146)) || cards[cards.length - 1] || null;
      const proto = c1 && ((cardNum(c1) >= 110 && cardNum(c1) <= 129) || (cardNum(c1) >= 140 && cardNum(c1) <= 146));
      let g = 4;
      if (r && r.ok > 0) g = 0; else if (!r && L.tier === "A") g = 1; else if (!r && L.tier === "B") g = 2; else if (r) g = 3;
      return { L, id: L.id, r, g, c1, proto, objs: [["charger", L.charger], ["socket", L.socket, L.target_outlet === undefined || L.target_outlet === null ? -1 : L.target_outlet]] };
    });
    L0.sort((a, b) => a.g - b.g || (a.g === 0 ? (b.r.ok / b.r.tries - a.r.ok / a.r.tries) || (b.r.ok - a.r.ok) : 0) || (a.L.rank || 999) - (b.L.rank || 999));
    const okRows = L0.filter((x) => x.g === 0);
    const tries = Object.values(RD.plug).reduce((a, r) => a + r.tries, 0), oks = Object.values(RD.plug).reduce((a, r) => a + r.ok, 0);
    const simTxt = (L) => L.k1 === true ? '<span class="ok">✓1</span>' : L.anyk === true ? `<span class="ok">✓${L.nk}</span>` : L.anyk === false ? '<span class="bad">✗</span>' : L.g1 === true ? '<span class="ok">g✓</span>' : L.g1 === false ? '<span class="bad">g✗</span>' : "—";
    return {
      key: "plug", name: "PlugCharger 插充电器", objs: ["charger", "socket"], rows: L0,
      rec: (x) => x.g <= 1,
      boxes: [["charger", realBox(okRows.map((x) => x.L.charger), 0.02)], ["socket", realBox(okRows.map((x) => x.L.socket), 0.02)]],
      spawn: [["charger", { x: PD.spawn.charger.x, y: [-PD.spawn.charger.ay[1], -PD.spawn.charger.ay[0]] }], ["socket", { x: PD.spawn.socket.x, y: PD.spawn.socket.ay }]],
      stats: [[`${oks}/${tries}`, "真机全部局成功（T3，11-16 起，含早期框架问题局）"], [`${okRows.length}`, "真机成功过的布局"], [`${L0.filter((x) => x.g === 1).length}`, "仿真 A 档、真机还没试"], ["右抓 → 左插", "只跑这个方向（充电器在右、插排在左）"]],
      verdict() {
        const top = L0.slice(0, 3).map((x) => `<li><b>${x.id}</b>（${GROUP_CN[x.g]}${x.r ? `，真机 ${x.r.ok}/${x.r.tries}` : ""}${x.c1 ? `，T1 卡 ${x.c1}` : ""}）</li>`).join("");
        return `<b>先摆真机成功过的布局，再摆仿真 A 档。</b>真机成功的 ${okRows.length} 个布局全部是右抓左插；早期局（11-16 夜）的失败多是当时框架问题（交接夹爪阈值、归零），11-17 修复后 11-20 那批 13 局成功 7 局。<ol>${top}</ol>`;
      },
      head: "<th>#</th><th>布局</th><th></th><th>真机</th><th>仿真</th><th>充电器 x, y, 转角</th><th>插排 x, y, 转角</th><th>T1 卡</th>",
      cells: (x, i) => `<td>${i + 1}</td><td><b>${x.id}</b></td><td><span class="tag g${x.g}">${GROUP_CN[x.g]}${x.L.tier && x.g ? " · " + x.L.tier : ""}</span></td><td>${realCell(x.r)}</td><td>${simTxt(x.L)}</td>
        <td>${cm(x.L.charger[0])}, ${sg(x.L.charger[1])}, ${dg(x.L.charger[2])}</td><td>${cm(x.L.socket[0])}, ${sg(x.L.socket[1])}, ${dg(x.L.socket[2])}</td><td>${x.c1 || ""}</td>`,
      info(x) {
        const L = x.L;
        let h = `<p><span class="tag g${x.g}">${GROUP_CN[x.g]}</span> 仿真档位 ${L.tier || "—"}${L.rank ? `（插头 T1 页推荐第 ${L.rank}）` : ""} · 仿真 ${simTxt(L)}${L.s0 ? ` · S0 观察位姿 ${L.s0.ok ? "够得到（关节最大变化 " + L.s0.dq_max + "°）" : "够不到"}` : ""}</p>`;
        h += x.r ? `<p>真机 ${realCell(x.r)}：</p>${trialsHtml(x.r)}` : `<p class="muted">真机还没跑过这个布局。</p>`;
        if (x.c1) {
          h += `<div class="cmdrow"><b>T1 纯仿真</b><span class="cmd">bash robodojo/zs/${x.proto ? "plug_t1_run.sh" : "plug_t1.sh"} ${x.c1}</span></div>`;
          if (x.proto) h += `<div class="cmdrow"><b>T3 后训练</b><span class="cmd">bash robodojo/zs/plug_t3.sh ${cardNum(x.c1) + 200}</span></div>`;
          h += `<p class="muted">服务：T1 <span class="cmd">bash robodojo/zs/plug_up.sh</span>，T3 <span class="cmd">bash robodojo/zs/plug_t3_up.sh</span>（都不动臂；会先问是否起硬件节点）。</p>`;
        } else h += `<p class="muted">这个布局还没有试验卡。</p>`;
        return h;
      },
      note: "真机列 = 成功局 / 总局（插头按脚本判定 ok：插入下降距离达标并回 HOME）。仿真列：✓1 = 部署学生 s13s-1600 第一次成功，g✓ = 只有 s13g 的结果。档位 A/B/C 见插头 T1 摆放页（仿真成功 + S0 可达 + 典型度）。",
    };
  }

  // ---- InsertKey (right hand picks the key, hands to the left, left inserts into the lock)
  function ikTask() {
    const REF = KD.layouts.find((L) => L.id === "s1_L28");
    const dist = (L) => 100 * (Math.hypot(L.key[0] - REF.key[0], L.key[1] - REF.key[1]) + Math.hypot(L.lock[0] - REF.lock[0], L.lock[1] - REF.lock[1])) + (angd(L.key[2], REF.key[2]) + angd(L.lock[2], REF.lock[2])) / 10;
    const L0 = KD.layouts.filter((L) => L.giver === "right").map((L) => {
      const r = RD.insertkey[L.id] || null;
      let g = 4;
      if (r && r.ok > 0) g = 0; else if (!r && L.tier === 1) g = 1; else if (!r && L.tier === 2) g = 2; else if (r) g = 3;
      return { L, id: L.id, r, g, d: dist(L), objs: [["key", L.key], ["lock", L.lock]] };
    });
    L0.sort((a, b) => a.g - b.g || a.d - b.d);
    const all = Object.values(RD.insertkey), tries = all.reduce((a, r) => a + r.tries, 0), oks = all.reduce((a, r) => a + r.ok, 0);
    const T = { 1: "A", 2: "B", 3: "C" };
    return {
      key: "ik", name: "InsertKey 插钥匙", objs: ["key", "lock"], rows: L0,
      rec: (x) => x.g === 0 || (x.g === 1 && x.d < 12),
      boxes: [["key", realBox([REF.key], 0.02)], ["lock", realBox([REF.lock], 0.02)]],
      spawn: [["key", { x: [0.25, 0.35], y: [-0.2, -0.1] }], ["lock", { x: [0.25, 0.3], y: [0.1, 0.2] }]],
      stats: [[`6/27`, "s1_L28 真机成功（T3，Astra 判插入并转动）"], [`0/38`, "s2_L15 真机（锁视角 / 抓取问题，不推荐）"], [`${L0.filter((x) => x.g === 1).length}`, "A 档（仿真成功 + 真机可达 + 能转）未试"], ["右递 → 左插", "钥匙在右、锁在左（左递真机右腕 j4 限位）"]],
      verdict() {
        const near = L0.filter((x) => x.g === 1).slice(0, 3).map((x) => `<b>${x.id}</b>（离 s1_L28 ${x.d.toFixed(1)}）`).join("、");
        return `<b>首选 s1_L28：</b>InsertKey 只有这个布局真机成功过（共 27 局成功 6 局；成功全在 11-16 19:04 以后，框架修完后的 19:04–19:51 这段 15 局成功 6 局）。
          其次按"离 s1_L28 的距离"排 A 档布局：${near}。距离 = 钥匙和锁的位置差（cm）之和 + 两个朝向差 / 10°。`;
      },
      head: "<th>#</th><th>布局</th><th></th><th>真机</th><th>离 s1_L28</th><th>钥匙 x, y, 朝向</th><th>锁 x, y, 朝向</th><th>落座后能转</th><th>集</th>",
      cells: (x, i) => `<td>${i + 1}</td><td><b>${x.id}</b></td><td><span class="tag g${x.g}">${GROUP_CN[x.g]}${x.g ? " · " + T[x.L.tier] : ""}</span></td><td>${realCell(x.r)}</td><td>${x.d.toFixed(1)}</td>
        <td>${cm(x.L.key[0])}, ${sg(x.L.key[1])}, ${dg(x.L.key[2])}</td><td>${cm(x.L.lock[0])}, ${sg(x.L.lock[1])}, ${dg(x.L.lock[2])}</td><td>${x.L.turn != null ? x.L.turn + "°" : "—"}</td><td>${x.L.split === "test" ? "test" : ""}</td>`,
      info(x) {
        const L = x.L;
        let h = `<p><span class="tag g${x.g}">${GROUP_CN[x.g]}</span> 档位 ${T[L.tier]} · 仿真${L.sim_ok ? '<span class="ok">成功</span>' : '<span class="bad">失败</span>'} · 落座后能转 ${L.turn != null ? L.turn + "°" : "—"} · 离 s1_L28 ${x.d.toFixed(1)}${L.why ? ` · <span class="bad">${L.why}</span>` : ""}</p>`;
        h += x.r ? `<p>真机 ${realCell(x.r)}：</p>${trialsHtml(x.r)}` : `<p class="muted">真机还没跑过这个布局。</p>`;
        if (x.id === "s2_L15") h += `<div class="note">s2_L15 真机 38 局全部失败（11-15 夜到 11-16，T1 早期配置为主），不建议再用。</div>`;
        const force = L.tier === 1 ? "" : " '' --force";
        h += `<div class="cmdrow"><b>T1 纯仿真</b><span class="cmd">bash robodojo/zs/t1_run.sh ${x.id}${force}</span></div>`;
        h += `<div class="cmdrow"><b>T3 后训练</b><span class="cmd">bash robodojo/zs/t3_run.sh ${x.id}${force}</span></div>`;
        h += `<p class="muted">先跑到抓起：命令后加 <code>a2</code>。服务：T1 <span class="cmd">bash robodojo/zs/t1_up.sh</span>，T3 <span class="cmd">bash robodojo/zs/t3_up.sh</span>（不动臂）。${force ? "非 A 档布局脚本默认拒绝，要加 --force。" : ""}开跑前 Astra 会先看头部画面核对摆放。</p>`;
        return h;
      },
      note: "真机列 = Astra/人判定插入并转动 / 总局。档位 A = 仿真成功、真机可达、落座后能转（InsertKey T1 页的离线分析）。钥匙朝向 = 刀根 → 钥匙头方向，锁朝向 = 锁孔 → 槽口方向（俯视逆时针为正）。",
    };
  }

  // ---- FillEggHolder (right arm does everything: basket on the right, holder near the midline)
  function eggTask() {
    const REC = ["real_1538", "s1_L21", "s0_L59", "s1_L7", "s2_L30", "s1_L19"];
    const ref = ED.layouts.find((L) => L.id === "real_1538");
    const realOk = (L) => L.rb >= 10 && L.rh >= 10 && L.cb >= 30 && L.ch >= 30;
    const merged = (() => { const a = RD.fillegg.s1_L21, b = RD.fillegg.real_1538; if (!a && !b) return null; const r = { tries: 0, ok: 0, partial: 0, trials: [] };
      for (const x of [a, b]) if (x) { r.tries += x.tries; r.ok += x.ok; r.partial += x.partial; r.trials = r.trials.concat(x.trials); } r.trials.sort((p, q) => p.t.localeCompare(q.t)); return r; })();
    const L0 = ED.layouts.filter((L) => L.arm === "right").map((L) => {
      let g = 4, r = null;
      if (L.id === "real_1538") { g = 0; r = merged; } else if (REC.includes(L.id)) g = 1; else if (L.ok && realOk(L)) g = 2; else if (L.ok === false) g = 4; else g = 4;
      const d = 100 * (Math.hypot(L.b[0] - ref.b[0], L.b[1] - ref.b[1]) + Math.hypot(L.h[0] - ref.h[0], L.h[1] - ref.h[1]));
      const eggs = (L.eggs || []).map((e) => [e[0] - L.b[0], e[1] - L.b[1], e[2]]);
      return { L, id: L.id, r, g, d, objs: [["basket", L.b, eggs], ["holder", L.h]] };
    });
    L0.sort((a, b) => a.g - b.g || (a.g === 1 ? REC.indexOf(a.id) - REC.indexOf(b.id) : a.d - b.d));
    const reps = (L) => L.real ? "（真机实测摆放）" : L.reps ? L.reps.filter((v) => v === true).length + "/" + L.reps.filter((v) => v !== null).length : "—";
    return {
      key: "egg", name: "FillEggHolder 放鸡蛋", objs: ["basket", "holder"], rows: L0,
      rec: (x) => x.g <= 1,
      boxes: [["basket", realBox([ref.b], 0.02)], ["holder", realBox([ref.h], 0.015)]],
      spawn: [["basket", { x: ED.spawn.basket.x, y: [-ED.spawn.basket.ay[1], -ED.spawn.basket.ay[0]] }], ["holder", { x: ED.spawn.holder.x, y: ED.spawn.holder.y }]],
      stats: [[merged ? `${merged.ok}/${merged.tries}` : "—", "real_1538 摆放真机 4 个全放进"], [merged ? `${merged.ok + merged.partial}/${merged.tries}` : "—", "至少放进 1 个（含部分成功）"], [`${REC.length - 1}`, "仿真推荐备选（of3 成功 + 真机可达）"], ["右手全程", "篮子在右、蛋托在中线附近"]],
      verdict() {
        return `<b>首选 real_1538：</b>就是真机跑过的那个摆放（11-16 15:38 头部 KPNet 实测的篮子 / 蛋托 + 4 个蛋的合爪位置；卡上写 s1_L21 的局摆的也是这里）。
          ${merged ? `真机 ${merged.tries} 局：4 个全进 ${merged.ok} 局、部分 ${merged.partial} 局。` : ""}换布局时按 s1_L21 → s0_L59 → s1_L7 → s2_L30 → s1_L19（仿真 of3 成功、真机关节和头部视野都够）。
          <br>蛋要按框摆：每个蛋 ±1.5 cm、横躺、离篮子中心 3.5–6 cm，不叠放、不贴壁。`;
      },
      head: "<th>#</th><th>布局</th><th></th><th>真机</th><th>仿真 of3</th><th>离 real_1538</th><th>篮子 x, y</th><th>蛋托 x, y</th><th>篮–托间距</th>",
      cells: (x, i) => `<td>${i + 1}</td><td><b>${x.id}</b></td><td><span class="tag g${x.g}">${GROUP_CN[x.g]}</span></td><td>${realCell(x.r)}</td><td>${x.L.real ? "" : x.L.ok === true ? '<span class="ok">✓</span>' : x.L.ok === false ? '<span class="bad">✗</span>' : "—"} ${reps(x.L)}</td>
        <td>${x.d.toFixed(1)}</td><td>${cm(x.L.b[0])}, ${sg(x.L.b[1])}</td><td>${cm(x.L.h[0])}, ${sg(x.L.h[1])}</td><td>${(100 * x.L.gap).toFixed(1)}</td>`,
      info(x) {
        const L = x.L;
        let h = `<p><span class="tag g${x.g}">${GROUP_CN[x.g]}</span> ${L.real ? "真机实测摆放（" + L.note + "）" : `仿真 of3 ${L.ok === true ? '<span class="ok">成功</span>' : L.ok === false ? '<span class="bad">失败</span>' : "—"}（重复 ${reps(L)}）`}· 篮–托间距 ${(100 * L.gap).toFixed(1)} cm · 真机关节余量 ${Math.min(L.rb, L.rh).toFixed(0)}° · 头部画面离边 ${Math.min(L.cb, L.ch).toFixed(0)} px${realOk(L) ? "" : ' · <span class="bad">真机余量不足，不推荐</span>'}</p>`;
        h += `<div class="tline">蛋（相对篮子中心）：${x.objs[0][2].map((e, i) => `${i + 1}: (${sg(e[0])}, ${sg(e[1])}) cm ${dg(e[2])}`).join("；")}</div>`;
        h += x.r ? `<p>真机 ${realCell(x.r)}：</p>${trialsHtml(x.r)}` : `<p class="muted">真机还没跑过这个摆放。</p>`;
        const force = REC.includes(x.id) ? "" : " --force";
        h += `<div class="cmdrow"><b>T1 纯仿真</b><span class="cmd">bash robodojo/zs/egg_t1_run.sh ${x.id}${force}</span></div>`;
        h += `<div class="cmdrow"><b>T3 后训练</b><span class="cmd">bash robodojo/zs/egg_run.sh ${x.id}${force}</span></div>`;
        h += `<p class="muted">先只看感知不动臂：命令后加 <code>scene</code>；只抓一个：<code>grasp</code>。服务：T1 <span class="cmd">bash robodojo/zs/egg_t1_up.sh</span>（26571，腕部仿真 KPNet），T3 <span class="cmd">bash robodojo/zs/egg_up.sh</span>（26570）。${force ? "不在推荐表里的布局要加 --force。" : ""}</p>`;
        return h;
      },
      note: "真机列 = 4 个蛋都放进 / 总局，“部分”= 放进 1–3 个（人工判定）。仿真 of3 = 篮子在右的 of3 结果和 4 次重复。真机关节余量 / 头部画面离边来自 FillEggHolder 摆放页的离线检查（余量 ≥ 10°、离边 ≥ 30 px 才算可行）。",
    };
  }

  const TASKS = { plug: plugTask(), ik: ikTask(), egg: eggTask() };

  // ---------------------------------------------------------------- top view
  const TV = { x0: -0.08, x1: 0.62, y0: -0.56, y1: 0.56, W: 760 }; TV.H = TV.W * (TV.x1 - TV.x0) / (TV.y1 - TV.y0);
  const tv = (x, y) => [TV.W * (TV.y1 - y) / (TV.y1 - TV.y0), TV.H * (TV.x1 - x) / (TV.x1 - TV.x0)];
  function rectXY(svg, R, cls, label) {
    const a = tv(R.x[1], Math.max(R.y[0], R.y[1])), b = tv(R.x[0], Math.min(R.y[0], R.y[1]));
    el("rect", { x: a[0], y: a[1], width: b[0] - a[0], height: b[1] - a[1], class: cls }, svg);
    if (label) { const t = el("text", { x: a[0] + 3, y: a[1] - 4, class: "rlabel " + cls.split(" ").pop() }, svg); t.textContent = label; }
  }
  const OBJCN = { charger: "充电器", socket: "插排", key: "钥匙", lock: "锁", basket: "篮子", holder: "蛋托" };
  function drawTop(svg) {
    const T = st.task;
    svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${TV.W} ${TV.H}`);
    for (let x = 0; x <= 0.601; x += 0.05) { const a = tv(x, TV.y1), b = tv(x, TV.y0), maj = Math.abs(Math.round(x * 100) % 10) === 0;
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: maj ? "grid major" : "grid" }, svg); if (maj) { const t = el("text", { x: 4, y: a[1] - 3, class: "tick" }, svg); t.textContent = `x ${Math.round(x * 100)}`; } }
    for (let y = -0.55; y <= 0.551; y += 0.05) { const a = tv(TV.x1, y), b = tv(TV.x0, y), maj = Math.abs(Math.round(y * 100) % 10) === 0;
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: maj ? "grid major" : "grid" }, svg); if (maj) { const t = el("text", { x: a[0] + 2, y: TV.H - 4, class: "tick" }, svg); t.textContent = `y ${Math.round(y * 100)}`; } }
    const m0 = tv(TV.x1, 0), m1 = tv(TV.x0, 0); el("line", { x1: m0[0], y1: m0[1], x2: m1[0], y2: m1[1], class: "midline" }, svg);
    for (const s of [1, -1]) { const b = tv(0, 0.299 * s); el("circle", { cx: b[0], cy: b[1], r: 13, class: "base" }, svg); const t = el("text", { x: b[0], y: b[1] + 4, class: "baselabel" }, svg); t.textContent = s > 0 ? "左臂" : "右臂"; }
    const lbl = el("text", { x: TV.W / 2, y: TV.H - 18, class: "robotlabel" }, svg); lbl.textContent = "↑ 前方（x+）  ·  机器人在下方  ·  单位 cm";
    for (const [obj, R] of T.spawn) rectXY(svg, R, "spawn " + obj, "官方·" + OBJCN[obj]);
    for (const [obj, R] of T.boxes) if (R) rectXY(svg, R, "okbox", "真机成功·" + OBJCN[obj]);
    for (const x of st.list) for (const [obj, p] of x.objs) {
      if (x === st.sel) continue;
      const a = tv(p[0], p[1]), lv = x.g === 0 ? 0 : x.g === 1 ? 1 : x.g === 2 ? 2 : 3;
      const c = el("circle", { cx: a[0], cy: a[1], r: lv === 0 ? 5 : 3.6, class: `pt ${obj} lv${lv}${x.g === 3 ? " fail" : ""}` }, svg);
      c.addEventListener("click", () => pick(x));
      const tt = el("title", {}, c); tt.textContent = `${x.id} ${OBJCN[obj]} (${cm(p[0])}, ${sg(p[1])}) · ${GROUP_CN[x.g]}${x.r ? ` · 真机 ${x.r.ok}/${x.r.tries}` : ""}`;
    }
    if (st.sel) for (const o of st.target) {
      for (const f of o.m.foot) el("polygon", { points: f.map((P) => tv(P[0], P[1]).join(",")).join(" "), class: "foot " + o.obj }, svg);
      for (const [cls, fs] of o.m.footExtra || []) for (const f of fs) el("polygon", { points: f.map((P) => tv(P[0], P[1]).join(",")).join(" "), class: "foot " + cls }, svg);
      if (o.m.arrow) { const a = tv(o.m.arrow[0][0], o.m.arrow[0][1]), b = tv(o.m.arrow[1][0], o.m.arrow[1][1]); el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "arrow", "marker-end": "url(#ah)" }, svg); }
    }
    const defs = el("defs", {}, svg), mk = el("marker", { id: "ah", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "ahead" }, mk);
  }

  // ---------------------------------------------------------------- camera overlay
  function seg2d(P3, step) {
    const out = [];
    for (let i = 0; i + 1 < P3.length; i++) { const a = P3[i], b = P3[i + 1], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / step));
      for (let k = 0; k <= n; k++) { if (k === 0 && i > 0) continue; const s = k / n; out.push(CAM.project([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])])); } }
    const segs = []; let cur = []; for (const q of out) { if (q) cur.push(q); else { if (cur.length > 1) segs.push(cur); cur = []; } } if (cur.length > 1) segs.push(cur); return segs;
  }
  const poly = (svg, P3, cls) => { for (const s of seg2d(P3, 0.004)) el("polyline", { points: s.map((q) => q.join(",")).join(" "), class: cls }, svg); };
  function drawCam(svg) {
    svg.innerHTML = "";
    for (const [, R] of st.task.boxes) if (R) poly(svg, [[R.x[0], R.y[0], TZ], [R.x[1], R.y[0], TZ], [R.x[1], R.y[1], TZ], [R.x[0], R.y[1], TZ], [R.x[0], R.y[0], TZ]], "camregion okbox");
    for (const s of [1, -1]) { const q = CAM.project([0, 0.299 * s, 0]); if (q) el("path", { d: `M${q[0] - 8},${q[1]} h16 M${q[0]},${q[1] - 8} v16`, class: "basecross" }, svg); }
    if (!st.sel) return;
    for (const o of st.target) {
      for (const L of o.m.lines) poly(svg, L, "camobj " + o.obj);
      for (const [cls, Ls] of o.m.extra || []) for (const L of Ls) poly(svg, L, "camobj " + cls);
      for (const mk of o.m.marks) { const q = CAM.project(mk.P); if (q) el("circle", { cx: q[0], cy: q[1], r: mk.cls === "target" ? 5 : 3.5, class: "cammark " + mk.cls }, svg); }
    }
  }

  // ---------------------------------------------------------------- page
  const st = { task: null, list: [], sel: null, target: [], flt: "rec" };
  const LEG = {
    plug: '<span><span class="sw charger"></span>充电器</span><span><span class="sw socket"></span>插排</span>',
    ik: '<span><span class="sw key"></span>钥匙</span><span><span class="sw lock"></span>锁</span>',
    egg: '<span><span class="sw basket"></span>篮子中心</span><span><span class="sw holder"></span>蛋托中心</span><span><span class="sw egg"></span>蛋</span>',
  };
  function pick(x) {
    st.sel = x;
    st.target = x.objs.map(([obj, p, extra]) => ({ obj, p, m: MODELS[obj](p, TZ, extra) }));
    $("#targetid").textContent = `${x.id}（${st.task.name}）`;
    const pos = x.objs.map(([obj, p]) => `<div class="tline"><span class="sw ${obj}"></span><b>${MODELS[obj](p, 0, []).label}</b> x ${cm(p[0])} cm · y ${sg(p[1])} cm${p.length > 2 && obj !== "basket" && obj !== "holder" ? ` · 朝向 ${dg(p[2])}` : ""}</div>`).join("");
    $("#targetinfo").innerHTML = pos + st.task.info(x);
    $("#layoutsel").value = String(st.list.indexOf(x));
    document.querySelectorAll("#ranktab tr.row").forEach((tr) => tr.classList.toggle("cur", st.list[+tr.dataset.i] === x));
    drawTop($("#topview")); drawCam($("#camsvg"));
  }
  function show(key) {
    const T = TASKS[key]; st.task = T;
    document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.k === key));
    try { history.replaceState(null, "", "#" + key); } catch (e) { /* ignore */ }
    $("#verdict").innerHTML = T.verdict();
    $("#stats").innerHTML = T.stats.map(([v, k]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
    $("#legend").innerHTML = LEG[key] + '<span><span class="sw okbox"></span>真机成功范围（成功位置外扩 2 cm）</span><span>虚线框 = 官方采样框</span><span>大圆点 = 真机成功，淡色 = 备选 / 其它，红圈 = 真机试过未成功</span>';
    $("#tabnote").innerHTML = T.note;
    st.list = st.flt === "rec" ? T.rows.filter(T.rec) : T.rows;
    $("#counts").textContent = `当前 ${st.list.length} 个 / 共 ${T.rows.length} 个`;
    const tab = $("#ranktab");
    tab.innerHTML = `<tr>${T.head}</tr>` + st.list.map((x, i) => `<tr class="row" data-i="${i}">${T.cells(x, i)}</tr>`).join("");
    tab.querySelectorAll("tr.row").forEach((tr) => tr.addEventListener("click", () => pick(st.list[+tr.dataset.i])));
    $("#layoutsel").innerHTML = st.list.map((x, i) => `<option value="${i}">${x.id} · ${GROUP_CN[x.g]}${x.r ? ` ${x.r.ok}/${x.r.tries}` : ""}</option>`).join("");
    if (st.list.length) pick(st.list[0]); else { st.sel = null; drawTop($("#topview")); drawCam($("#camsvg")); }
  }
  $("#tabs").innerHTML = Object.entries(TASKS).map(([k, T]) => {
    const ok = T.rows.filter((x) => x.g === 0).length;
    return `<button type="button" data-k="${k}">${T.name}<span class="n">真机成功布局 ${ok}</span></button>`;
  }).join("");
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.k)));
  for (const r of document.querySelectorAll("input[name=flt]")) r.addEventListener("change", (e) => { st.flt = e.target.value; show(st.task.key); });
  $("#layoutsel").addEventListener("change", (e) => pick(st.list[+e.target.value]));
  $("#showregions").addEventListener("change", (e) => $("#camsvg").classList.toggle("noregions", !e.target.checked));
  const camBase = new URLSearchParams(location.search).get("cam") || `http://${location.hostname || "127.0.0.1"}:8090`;
  const img = $("#camimg"); img.src = `${camBase}/stream/cam_high`;
  img.addEventListener("error", () => { $("#camstatus").textContent = `连不上 ${camBase}/stream/cam_high —— franka 上开查看器：~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py --host 0.0.0.0（只读，不动臂）`; $("#camstatus").className = "status bad"; });
  img.addEventListener("load", () => { $("#camstatus").textContent = `头部画面：${camBase}/stream/cam_high`; $("#camstatus").className = "status ok"; });
  // 画面是否实时：cam_view 在硬件节点停掉后仍会一直发最后一帧，所以要看 /state 里的帧龄
  const stateUrl = new URLSearchParams(location.search).get("cam") ? `${camBase}/state` : "/cam/state";
  const fmtAge = (ms) => ms < 60e3 ? `${(ms / 1e3).toFixed(0)} 秒` : ms < 3600e3 ? `${(ms / 60e3).toFixed(0)} 分钟` : `${(ms / 3600e3).toFixed(1)} 小时`;
  let wasStale = false;
  async function checkAge() {
    let s;
    try { s = await (await fetch(stateUrl, { cache: "no-store" })).json(); } catch (e) { return; }  // 查不到帧龄就不改状态
    const age = s && s.age_ms ? s.age_ms.cam_high : null;
    const stale = age == null || age > 3000;
    img.style.filter = stale ? "grayscale(1) brightness(0.55)" : "";
    if (stale) {
      $("#camstatus").textContent = age == null
        ? "头部相机没有画面：franka 硬件节点没在跑。人在急停旁时在 franka 终端运行 bash robodojo/zs/hw_node.sh（会使能两臂并慢速回零）"
        : `⚠ 画面不是实时的：最后一帧在 ${fmtAge(age)} 前（硬件节点已停）。人在急停旁时在 franka 终端运行 bash robodojo/zs/hw_node.sh（会使能两臂并慢速回零）`;
      $("#camstatus").className = "status bad";
    } else if (wasStale) {
      img.src = `${camBase}/stream/cam_high?t=${Date.now()}`;  // 节点恢复后重连视频流
    }
    wasStale = stale;
  }
  checkAge(); setInterval(checkAge, 2000);
  const h = (location.hash || "").slice(1);
  show(TASKS[h] ? h : "plug");
})();
