"""离线运动学与安全校验: URDF 正解 + 有界 DLS 迭代, 算法与 PhysRSI-Eval 仿真端 sim_server.ArmFK 一致。

arx5 环境没有 scipy, 这里用 numpy 实现用到的旋转换算, 约定与 scipy 相同:
对外四元数一律 wxyz; rpy 为固定轴 xyz (R = Rz·Ry·Rx, 与 URDF 一致)。
"""
import xml.etree.ElementTree as ET

import numpy as np

ARMS = ('left', 'right')


def axis_angle(axis, angle):
    """Rodrigues 公式。"""
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    x, y, z = axis / n
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rpy_to_mat(rpy):
    r, p, y = rpy
    return axis_angle([0, 0, 1], y) @ axis_angle([0, 1, 0], p) @ axis_angle([1, 0, 0], r)


def mat_to_rpy(m):
    return np.array([np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])])


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    """Shepperd 法, 按最大分量分支避免除以小数; 返回 w >= 0 的单位四元数。"""
    tr = np.trace(m)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    q = np.asarray(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def mat_to_rotvec(m):
    # 走四元数而不是 arccos((tr-1)/2): 后者在 0 和 π 附近数值不稳
    q = mat_to_quat(m)
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n < 1e-12 else 2 * np.arctan2(n, q[0]) * q[1:] / n


def transform(position, quaternion_wxyz):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = quat_to_mat(quaternion_wxyz), position
    return t


class ArmFK:
    """base_link -> link6 的 URDF 链。points() 额外给出用于避碰校验的关键点(各关节原点 + 指尖)。"""

    def __init__(self, urdf, tip_offset, base='base_link', tip='link6'):
        edges = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}
        self.chain = []
        while tip != base:
            j = edges[tip]
            origin = j.find('origin')
            t = np.eye(4)
            t[:3, :3] = rpy_to_mat(np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
            t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            axis = j.find('axis')
            axis = np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([1., 0, 0])
            self.chain.insert(0, (j.get('type'), t, axis))
            tip = j.find('parent').get('link')
        assert sum(kind == 'revolute' for kind, _, _ in self.chain) == 6, 'X5 应为 6 个转动关节'
        self.tip_offset = tip_offset  # 指尖在 link6 +x(J6 转轴、夹爪朝向)上的距离

    def frames(self, q):
        """各关节子坐标系的位姿列表, 最后一个是 link6。"""
        q, t, out, i = np.asarray(q, float), np.eye(4), [], 0
        for kind, origin, axis in self.chain:
            motion = np.eye(4)
            if kind == 'revolute':
                motion[:3, :3] = axis_angle(axis, q[i])
                i += 1
            t = t @ origin @ motion
            out.append(t)
        return out

    def matrix(self, q):
        return self.frames(q)[-1]

    def points(self, root, q):
        """root(基座在环境系下的位姿)下的关键点: J2..J6 子系原点 + link6 + 指尖。"""
        frames = [root @ f for f in self.frames(q)]
        tip = frames[-1][:3, 3] + frames[-1][:3, 0] * self.tip_offset
        return np.array([f[:3, 3] for f in frames[1:]] + [tip])

    def bounded_step(self, q, lo, hi, root, goal):
        """朝固定目标走一步 DLS: 任务空间误差截到 2 cm / 0.1 rad, 每个关节 <= 0.05 rad (与仿真协议相同)。"""
        q = np.asarray(q, float)
        now = root @ self.matrix(q)
        bounded = lambda x, cap: x * min(1., cap / max(np.linalg.norm(x), 1e-12))
        error = np.r_[bounded(goal[:3, 3] - now[:3, 3], .02), bounded(mat_to_rotvec(goal[:3, :3] @ now[:3, :3].T), .1)]
        jacobian = np.zeros((6, 6))
        for i in range(6):
            shifted = q.copy()
            shifted[i] += 1e-5
            nxt = root @ self.matrix(shifted)
            jacobian[:3, i] = (nxt[:3, 3] - now[:3, 3]) / 1e-5
            jacobian[3:, i] = mat_to_rotvec(nxt[:3, :3] @ now[:3, :3].T) / 1e-5
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .05 ** 2 * np.eye(6), error)
        # 零位本身就在 J2/J3 的余量带里: 只禁止往限位更深处走, 已在带内的关节允许原地或往外走
        low = np.maximum(np.minimum(lo, q), q - .05)
        high = np.minimum(np.maximum(hi, q), q + .05)
        return np.clip(q + delta, low, high)


class DualKinematics:
    """两臂共享环境系: 原点为两基座连线中点(基座高度), x 前 y 左 z 上; 基座系相对环境系绕 z 转 base_yaw_deg。"""

    def __init__(self, cfg, urdf, limits_deg):
        s = cfg['safety']
        self.fk = {arm: ArmFK(urdf, s['tip_offset_m']) for arm in ARMS}
        self.root = {}
        for arm in ARMS:
            t = np.eye(4)
            yaw = np.radians(cfg['arms'][arm]['base_yaw_deg'])
            t[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
            t[:3, 3] = cfg['arms'][arm]['base_xyz_m']
            self.root[arm] = t
        lim = np.radians(np.asarray(limits_deg, float))
        margin = np.radians(s['joint_margin_deg'])
        self.lo, self.hi = lim[:, 0] + margin, lim[:, 1] - margin
        self.z_min = s['table_z_m'] + s['table_clearance_m']
        self.min_arm_distance = s['min_arm_distance_m']
        self.max_dq = s['max_joint_delta_per_action_rad']

    def eef(self, arm, q):
        t = self.root[arm] @ self.fk[arm].matrix(q)
        return t[:3, 3], mat_to_quat(t[:3, :3]), np.degrees(mat_to_rpy(t[:3, :3]))

    def plan(self, q_now, target, steps):
        """measured q 出发做 steps 次有界 DLS, 再把整步关节变化截到 max_dq。返回 {arm: q_target}。"""
        out = {}
        for arm in ARMS:
            goal = transform(target[arm]['position'], target[arm]['quaternion_wxyz'])
            q = np.asarray(q_now[arm], float)
            for _ in range(steps):
                q = self.fk[arm].bounded_step(q, self.lo, self.hi, self.root[arm], goal)
            dq = q - q_now[arm]
            peak = np.abs(dq).max()
            out[arm] = q_now[arm] + dq * min(1., self.max_dq / max(peak, 1e-12))
        return out

    def _violations(self, q):
        """(各关节越过安全带的量, 各关键点低于高度下限的量, 两臂关键点间距不足的量), 合规时全为 0。"""
        joints = np.concatenate([np.maximum(0, np.maximum(self.lo - q[a], q[a] - self.hi)) for a in ARMS])
        pts = {a: self.fk[a].points(self.root[a], q[a]) for a in ARMS}
        low = np.maximum(0, self.z_min - np.concatenate([pts[a][:, 2] for a in ARMS]))
        gap = np.linalg.norm(pts['left'][:, None, :] - pts['right'][None, :, :], axis=-1)
        close = np.maximum(0, self.min_arm_distance - gap).ravel()
        return joints, low, close

    def check(self, q_now, q_tgt, max_dq=None, joint_band=True):
        """返回拒绝原因, 合规返回 None。规则: 不允许任何一项违规量比当前更大(已在带内的可以往外走)。
        joint_band=False 只用于回零: 零位本身就贴着 J2/J3 下限, 是已知安全的静止姿态。"""
        max_dq = self.max_dq if max_dq is None else max_dq
        for arm in ARMS:
            peak = np.abs(np.asarray(q_tgt[arm]) - q_now[arm]).max()
            if peak > max_dq + 1e-9:
                return f'{arm} joint change {peak:.3f} rad exceeds {max_dq:.3f} rad'
        names = ('a joint would move deeper into its limit band',
                 f'an arm point or fingertip would go below z={self.z_min:.3f} m',
                 f'the two arms would come closer than {self.min_arm_distance:.2f} m')
        for i, (name, old, new) in enumerate(zip(names, self._violations(q_now), self._violations(q_tgt))):
            if (i or joint_band) and np.any(new > old + 1e-6):
                return name
        return None

    def check_path(self, q_now, q_tgt, samples=30, joint_band=True):
        """大范围移动(回准备位 / 回零)沿关节直线插值逐点校验, 不限步长。"""
        prev = q_now
        for s in np.linspace(0, 1, samples + 1)[1:]:
            q = {a: q_now[a] + s * (np.asarray(q_tgt[a]) - q_now[a]) for a in ARMS}
            reason = self.check(prev, q, max_dq=np.inf, joint_band=joint_band)
            if reason:
                return f'{reason} (at {s:.0%} of the path)'
            prev = q
        return None
