"""T020 镜像全流程（2026-11-12，win/claude/1fb48433）：左右镜像的几何。纯 numpy + cv2，不连任何东西。

真机：充电器在左、插排在右 -> 左手抓、交给右手、右手插。现有脚本（学生、KPNet、kp_insert）都只会"右抓左插"，
所以让它们在一个"虚拟世界"里照常运行：虚拟世界 = 真实世界关于工位 y = 0 平面的镜像。
  * 虚拟左臂 = 真实右臂的镜像，虚拟右臂 = 真实左臂的镜像（关节、夹爪、腕部相机互换）。
  * 关节：按真实角度（编码器 + 零位修正 dq）取镜像符号 S = (-, +, +, +, -, -)：
        q_virt_L = S * (q_real_R + dq_R) - dq_L      （反过来是同一个公式，映射是对合的）
    这样 EVA / ArmFK / kp_insert 的 FK（用各自的 dq）在虚拟世界里给出的 link6 恰好是真实 link6 的镜像
    （名义底座下精确；标定底座差 4.5 mm / 0.4 度，见 T020）。
  * 腕部相机：虚拟左腕图 = 真实右腕图在归一化坐标里 x -> -x（去畸变 K_R/D_R，重新按 K_L/D_L 成像），精确；
    虚拟相机外参 T_link6_cam = F6 @ T_link6_cam_R @ FX（写进虚拟标定文件，给 KPNet 镜像实例和 S1 中线约束用）。
  * 头部相机：虚拟头部图 = 用桌面上方 plane_z 的平面做的镜像（plane_z 上的点精确，高处的点有视差，约几个像素）。
    虚拟头部相机位姿 = 真实头部相机位姿（学生看到的视角和原来一样）。
数值核对见 sh2 /mnt/home/lizekai/physrsi_real/eval/t020_mirror/。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

S = np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
M = np.diag([1.0, -1.0, 1.0, 1.0])     # 工位系 y -> -y
F6 = np.diag([1.0, -1.0, 1.0, 1.0])    # 底座 / link6 系里的 y -> -y
FX = np.diag([-1.0, 1.0, 1.0, 1.0])    # 相机系 x -> -x（图像左右翻转）
L6, R6, LG, RG = np.arange(0, 6), np.arange(7, 13), 6, 13
CAM_SWAP = {"cam_high": "cam_high", "cam_left_wrist": "cam_right_wrist", "cam_right_wrist": "cam_left_wrist"}
W, H = 640, 480


class Mirror:
    def __init__(self, calib_path: str | Path):
        c = json.loads(Path(calib_path).read_text())
        self.calib = c
        self.dq = {a: np.array(c["joint_zero_offsets"][f"{a}_arm"], float) for a in ("left", "right")}
        self.TB = {a: np.array(c["bases"][a], float) for a in ("left", "right")}
        wc = c["wrist_cameras"]
        self.cam = {a: dict(K=np.array(wc[f"cam_{a}_wrist"]["K"], float), D=np.array(wc[f"cam_{a}_wrist"]["dist"], float),
                            T=np.array(wc[f"cam_{a}_wrist"]["T_link6_cam"], float)) for a in ("left", "right")}
        h = c["cam_high"]
        self.head = dict(K=np.array(h["K"], float), D=np.array(h["dist"], float),
                         T=np.array(h["v2_after_20261111"]["T_station_cam"], float))

    # ------------------------------------------------------------------ joints (14-D: L 0-5, L grip 6, R 7-12, R grip 13)
    def joints(self, q14) -> np.ndarray:
        """真实 -> 虚拟，也是 虚拟 -> 真实（对合）。夹爪互换。"""
        q = np.asarray(q14, np.float64)
        out = q.copy()
        out[L6] = S * (q[R6] + self.dq["right"]) - self.dq["left"]
        out[R6] = S * (q[L6] + self.dq["left"]) - self.dq["right"]
        out[LG], out[RG] = q[RG], q[LG]
        return out

    def arm_state(self, state: dict) -> dict:
        """节点 state {'left_arm': 7, 'right_arm': 7} -> 镜像后的 state（多出来的维度原样互换）。"""
        l = np.asarray(state["left_arm"], np.float64).reshape(-1)
        r = np.asarray(state["right_arm"], np.float64).reshape(-1)
        q = self.joints(np.r_[l[:7], r[:7]])
        nl, nr = r.copy(), l.copy()
        nl[:7], nr[:7] = q[:7], q[7:14]
        out = dict(state)
        out["left_arm"], out["right_arm"] = nl.astype(np.float32), nr.astype(np.float32)
        return out

    # ------------------------------------------------------------------ virtual calibrations
    def virtual_cam(self, virt_arm: str) -> np.ndarray:
        """虚拟 <virt_arm> 腕部相机的 T_link6_cam（来自另一只真实臂的相机）。"""
        src = "right" if virt_arm == "left" else "left"
        return F6 @ self.cam[src]["T"] @ FX

    def virtual_base(self, virt_arm: str) -> np.ndarray:
        """虚拟 <virt_arm> 的标定底座 = 另一只真实臂底座的镜像（底座系 y 取反，保持右手系）。"""
        src = "right" if virt_arm == "left" else "left"
        return M @ self.TB[src] @ F6

    def calibration_json(self) -> dict:
        """calibration_v3.1.json 格式的虚拟标定：ArmFK.camera()（S1 中线约束）读 wrist_cameras；头部相机不变。"""
        c = copy.deepcopy(self.calib)
        c["version"] = f"MIRROR (T020) of {self.calib.get('version')}"
        c["mirror_note"] = ("virtual world = real world mirrored about station y = 0; virtual left arm = real right arm. "
                            "Images: wrist = exact x-flip remap, head = plane remap (mirror_geom.py).")
        for a in ("left", "right"):
            c["wrist_cameras"][f"cam_{a}_wrist"]["T_link6_cam"] = self.virtual_cam(a).tolist()
            c["bases"][a] = self.virtual_base(a).tolist()
        return c

    def kpnet_calib_json(self, real_calib: dict) -> dict:
        """real_calib_v3.1.json（KPNet 服务）格式的虚拟标定：服务只用 left_wrist / left_arm / table / seat_bias。"""
        c = copy.deepcopy(real_calib)
        c["version"] = f"MIRROR (T020) of {real_calib.get('version')}"
        c["mirror_note"] = "left_wrist / left_arm = mirror of the real RIGHT arm (mirror_geom.py); use with mirror_shim images"
        for a in ("left", "right"):
            if f"{a}_wrist" in c:
                c[f"{a}_wrist"]["T_link6_cam"] = self.virtual_cam(a).tolist()
            if f"{a}_arm" in c:
                c[f"{a}_arm"]["T_station_base"] = self.virtual_base(a).tolist()
        if "table" in c and "normal_station" in c["table"]:
            n = np.array(c["table"]["normal_station"], float)
            c["table"]["normal_station"] = (M[:3, :3] @ n).tolist()
        return c

    # ------------------------------------------------------------------ image remaps (cv2 maps: virtual pixel -> real pixel)
    @staticmethod
    def _grid():
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        return np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)

    def wrist_map(self, virt_arm: str) -> np.ndarray:
        """虚拟 <virt_arm> 腕部图的每个像素在真实另一只腕部图里的位置 (H, W, 2) float32。"""
        import cv2
        src = "right" if virt_arm == "left" else "left"
        kv, ks = self.cam[virt_arm], self.cam[src]
        xn = cv2.undistortPoints(self._grid(), kv["K"], kv["D"]).reshape(-1, 2)
        ray = np.c_[-xn[:, 0], xn[:, 1], np.ones(len(xn))]
        uv = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), ks["K"], ks["D"])[0].reshape(H, W, 2)
        return uv.astype(np.float32)

    def head_map(self, plane_z: float) -> np.ndarray:
        """虚拟头部图（真实头部相机看镜像世界）的每个像素在真实头部图里的位置：经过工位系 z = plane_z 的平面。"""
        import cv2
        K, D, T = self.head["K"], self.head["D"], self.head["T"]
        xn = cv2.undistortPoints(self._grid(), K, D).reshape(-1, 2)
        d = (T[:3, :3] @ np.c_[xn, np.ones(len(xn))].T).T
        o = T[:3, 3]
        t = (plane_z - o[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
        t = np.where((t > 0) & (t < 5.0), t, 5.0)            # 不和平面相交（地平线以上）：取 5 m 处
        X = o + d * t[:, None]
        X[:, 1] *= -1.0                                       # 镜像世界的点 -> 真实世界的点
        Tinv = np.linalg.inv(T)
        Xc = (Tinv[:3, :3] @ X.T).T + Tinv[:3, 3]
        uv = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), K, D)[0].reshape(H, W, 2)
        return uv.astype(np.float32)

    def remappers(self, plane_z: float):
        """{虚拟相机名: (真实相机名, map1, map2)}，map 已转成 cv2 定点格式（remap 快）。"""
        import cv2
        out = {}
        for virt, m in (("cam_left_wrist", self.wrist_map("left")), ("cam_right_wrist", self.wrist_map("right")),
                        ("cam_high", self.head_map(plane_z))):
            m1, m2 = cv2.convertMaps(m[..., 0], m[..., 1], cv2.CV_16SC2)
            out[virt] = (CAM_SWAP[virt], m1, m2)
        return out


def gray_world(img: np.ndarray) -> np.ndarray:
    """逐帧灰度世界白平衡：三个通道的均值拉到同一值（LUT，约 1 ms）。
    节点用 --realsense-profile auto（自动白平衡），真实右腕（D435i）在 HOME 看墙时明显偏青（墙面 R 通道只有左腕的一半）。
    把这个偏色加到左腕图上，插排检测器全部失败、充电器 112 帧里丢 10 帧；做了灰度世界后两者都恢复（112/112、4 片），
    对不偏色的图几乎无影响（sh2 eval/t020_mirror/mirror_color.py）。"""
    import cv2
    m = np.array(cv2.mean(img)[:3], np.float64)
    g = m.mean() / np.maximum(m, 1.0)
    lut = np.clip(np.arange(256, dtype=np.float64)[:, None] * g[None, :], 0, 255).astype(np.uint8).reshape(256, 1, 3)
    return cv2.LUT(np.ascontiguousarray(img), lut)


def remap_images(images: dict, rm: dict, gray_world_cams=()) -> dict:
    """真实三路图 -> 虚拟三路图（通道顺序不变）。gray_world_cams：做完重映射后再做灰度世界白平衡的虚拟相机名。"""
    import cv2
    out = {}
    for key, img in images.items():
        name = key.split(".")[-1]
        if name not in rm:
            continue
        src_name, m1, m2 = rm[name]
        src_key = key[: len(key) - len(name)] + src_name
        if src_key not in images:
            continue
        img = cv2.remap(np.asarray(images[src_key]), m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[key] = gray_world(img) if name in gray_world_cams else img
    return out


def write_virtual_calibs(calib_path, real_calib_path, out_dir) -> dict:
    """写 calibration_mirror.json（S1 中线约束 / ArmFK）和 real_calib_mirror.json（KPNet 镜像实例）。"""
    m = Mirror(calib_path)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    p1, p2 = out_dir / "calibration_mirror.json", out_dir / "real_calib_mirror.json"
    p1.write_text(json.dumps(m.calibration_json(), indent=1))
    p2.write_text(json.dumps(m.kpnet_calib_json(json.loads(Path(real_calib_path).read_text())), indent=1))
    return dict(calibration=str(p1), kpnet=str(p2))


if __name__ == "__main__":
    import sys
    print(write_virtual_calibs(sys.argv[1], sys.argv[2], sys.argv[3]))
