"""arx_keyboard_teleop 离线测试: 假臂 + 回放按键, 不连硬件。用法: python scripts/test_arx_teleop_offline.py"""
import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arx_keyboard_teleop as m

class FakeArm:
    def __init__(s, q_deg=(0,0,0,0,0,0)): s.qv = np.radians(q_deg).astype(float); s.g = 0.03; s.cmds = []; s.status = {'fault': None, 'offline': [], 'overlimit': [], 'gripper_offline': False}
    def get_joint_positions(s): return np.append(s.qv, s.g)
    def set_joint_positions(s, q, duration): s.cmds.append((np.array(q), duration)); s.qv = np.array(q, float)[:6]; return True
    def get_gripper_pos(s): return s.g
    def set_gripper_pos(s, p, duration): s.g = p; return True
    def get_status(s): return s.status
class FakeKb:
    def __init__(s, keys=()): s.keys = list(keys)
    def get(s, t): return s.keys.pop(0) if s.keys else None
    def flush(s): pass

def mk(q_deg=(0,)*6, keys=(), home=np.zeros(6)):  # 1~16 沿用 J1=0 的旧零位测几何/按键逻辑
    t = m.Teleop(FakeArm(q_deg), FakeKb(keys), home); t.durs = []
    t.wait = lambda d: t.durs.append(round(d, 2)); t.show = lambda: None
    return t
deg = lambda t: np.round(np.degrees(t.arm.qv), 2)

t = mk(); t.on_key("2"); t.on_key("-"); print("1 零位 J2 负转(应拒):", deg(t), len(t.arm.cmds))
t.on_key("="); print("2 零位 J2 正转 1°(应放行):", deg(t), t.durs)
t = mk(); t.on_key("m"); t.on_key("w"); print("3 零位末端+x(应 IK 拒):", len(t.arm.cmds))
t = mk((0,40,50,0,0,0)); p0 = m.fk(t.arm.qv); t.on_key("m"); t.on_key("]"); t.on_key("w")
print("4 展开后末端+x 1cm: Δxyz(cm)=", np.round((m.fk(t.arm.qv)-p0)[:3]*100, 2), "时长", t.durs)
t = mk((0,40,50,0,0,0)); t.step_idx = 3; t.mode = "ee"; p0 = m.fk(t.arm.qv); t.on_key("r")
print("5 末端+z 5cm:", "放行 Δ=%.2fcm" % (np.linalg.norm((m.fk(t.arm.qv)-p0)[:3])*100) if t.arm.cmds else "拒", t.durs)
t = mk((0,90,90,0,0,0)); t.joint = 1; t.step_idx = 3; p0 = m.fk(t.arm.qv); t.on_key("=")
print("6 伸展姿态 J2 5°: 末端位移 %.1fcm" % (np.linalg.norm((m.fk(np.radians([0,95,90,0,0,0]))-p0)[:3])*100), "->", "放行" if t.arm.cmds else "拒")
t = mk((0,40,50,0,0,0)); t.mode = "ee"; t.step_idx = 2
for _ in range(30): t.on_key("f")
print("7 连续下压: 最低点 z=%.1fcm (基座系下限 %.0fcm)" % (m.lowest_z(t.arm.qv)*100, m.Z_FLOOR*100), "下发", len(t.arm.cmds), "步")
assert m.lowest_z(t.arm.qv) >= m.Z_FLOOR - 1e-6, "下压越过高度下限"
q_dn = np.radians([0, 120, 60, 0, 0, 0]); q_dn2 = np.radians([0, 125, 65, 0, 0, 0])  # 手工构造的低位姿态
print("7b 零位最低点 %.1fcm; 指尖朝下低位姿态 %.1fcm" % (m.lowest_z(np.zeros(6))*100, m.lowest_z(q_dn)*100))
assert m.lowest_z(np.zeros(6)) >= 0
# 7c 沿零位 -> 低位姿态插值, 找到最低点刚好在 0 附近的一对相邻姿态: 往下一步应拒, 往回一步应放行
ks = np.linspace(0, 1, 2001); zs = np.array([m.lowest_z(k * q_dn) for k in ks])
i = int(np.argmax(zs < 0.005)); qa, qb = ks[i] * q_dn, ks[i + 40] * q_dn  # qa 约在 +0.5cm, qb 已低于 0
_, why_dn = m.plan_step(qa, qb); dur_up, why_up = m.plan_step(qb, qa)
print("7c 贴近桌面: qa z=%.2fcm qb z=%.2fcm | 往下 ->" % (m.lowest_z(qa)*100, m.lowest_z(qb)*100), why_dn, "| 往回 ->", "放行" if why_up is None else why_up)
assert m.lowest_z(qb) < 0 and why_dn and "高度" in why_dn and why_up is None
t = mk((0,0,0,0,0,175)); t.joint = 5; t.step_idx = 1; t.on_key("="); print("8 J6=175°(安全区外) 继续正转(应拒):", len(t.arm.cmds)); t.on_key("-"); print("   往回转(应放行):", deg(t)[5])
t = mk((10,30,30,0,0,0)); print("9 非零位 x ->", t.on_key("x"), "| X ->", t.on_key("X"))
t = mk((-6,0,0,-6,0,0)); print("10 右臂零位(J4=-6°) x ->", t.on_key("x"))
t = mk((30,60,60,10,0,0), keys=["y"]); t.on_key("h"); print("11 回零 y:", deg(t), "时长", t.durs)
t = mk((30,60,60,10,0,0), keys=["n"]); t.on_key("h"); print("12 回零取消:", deg(t)[:3])
t = mk(); t.on_key("\x1b"); t.on_key("["); print("13 ESC + [:", t.step_idx)
t = mk(); t.on_key("."); t.on_key("."); print("14 夹爪开 2 次:", t.arm.g); t.arm.g = 4.9; t.on_key("."); print("   上限钳位:", t.arm.g); t.arm.g=0.1; t.on_key(","); print("   下限钳位:", t.arm.g)
# wait() 真逻辑: 空格刹停 + 故障检测
t = m.Teleop(FakeArm((0,40,50,0,0,0)), FakeKb([" "]), np.zeros(6)); t0 = m.time.time(); t.wait(0.5); print("15 运动中空格:", "刹停目标", np.round(np.degrees(t.arm.cmds[-1][0][:3]),1), "dur", t.arm.cmds[-1][1], "耗时 %.2fs" % (m.time.time()-t0))
t = m.Teleop(FakeArm(), FakeKb(), np.zeros(6)); t.arm.status['fault'] = 'E1'
try: t.wait(0.1); print("16 故障: 未触发(错)")
except RuntimeError as e: print("16 故障 -> RuntimeError:", str(e)[:40])
for q in ([0,0,0,0,0,0], [0,90,90,0,0,0], [0,200,170,0,0,0]):
    print("17 J1 5° 末端位移 @", q, "= %.1fcm" % (np.linalg.norm((m.fk(np.radians(np.add(q,[5,0,0,0,0,0])))-m.fk(np.radians(q)))[:3])*100))
# 18 新零位(config.json home_q_deg): can1 J1=+90°, can3 J1=-90°
for port, j1 in (("can1", 90), ("can3", -90)):
    h = np.degrees(m.HOME[port]); assert abs(h[0] - j1) < 1e-9
    t = mk(tuple(h), home=m.HOME[port]); print("18", port, "在新零位 x ->", t.on_key("x"), "| 最低点 %.1fcm" % (m.lowest_z(m.HOME[port])*100))
    t = mk((0,0,0,0,0,0), home=m.HOME[port]); print("   ", port, "J1=0(旧零位) x(应拒) ->", t.on_key("x"))
    t = mk((0,30,30,0,0,0), keys=["y"], home=m.HOME[port]); t.on_key("h"); print("   ", port, "回零 y:", deg(t), "时长", t.durs)
    assert np.allclose(t.arm.qv, m.HOME[port])
# 19 末端模式按工位方向: w = 前(环境 +x), a = 左(环境 +y); 换算回基座系后比较 SDK 正解位移
for port, j1 in (("can1", 90), ("can3", -90)):
    for key, want in (("w", (1, 0)), ("a", (0, 1))):
        t = m.Teleop(FakeArm((j1, 40, 50, 0, 0, 0)), FakeKb(), m.HOME[port], m.BASE_YAW[port]); t.wait = lambda d: None; t.show = lambda: None
        t.mode = "ee"; t.step_idx = 1; p0 = m.fk(t.arm.qv); t.on_key(key)
        d_env = t.env_to_base.T @ (m.fk(t.arm.qv) - p0)[:3]
        print("19", port, key, "Δ环境系(cm)", np.round(d_env * 100, 2))
        assert np.allclose(d_env[:2], np.multiply(want, 0.01), atol=2e-3) and abs(d_env[2]) < 2e-3
