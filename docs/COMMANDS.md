# 命令速查

所有涉及机械臂的命令都由人在现场执行,执行前请先过一遍 `CLAUDE.md` 里的安全约束。

## CAN

```bash
sudo bash scripts/setup_arx_can.sh            # 首次:装 can-utils + 写 udev 规则 + 拉起 can1/can3
sudo bash scripts/setup_arx_can.sh --up-only  # 重启/重插适配器后:只拉起 CAN
ip -br link | grep can                        # 查看接口(UNKNOWN 状态属正常)
```

左臂 = can1,右臂 = can3(按 USB2CAN 序列号固定)。

零位 = `physrsi_real/config.json` 的 `home_q_deg`:左臂 J1≈+90°、右臂 J1≈-90°,其余关节折叠≈0°。连接前把 J1 转到这个角度。

## 只读检查(连接前臂必须停在零位)

```bash
conda activate arx5
python scripts/arx_readonly_check.py --port can1
```

## 键盘点动(连接前臂必须停在零位)

```bash
conda activate arx5
python scripts/arx_keyboard_teleop.py --port can1
# 离线测试(不连硬件): python scripts/test_arx_teleop_offline.py
```

| 按键 | 作用 |
|---|---|
| `m` | 切换 关节模式 / 末端平移模式 |
| `1`-`6`,`=` / `-` | 关节模式:选关节,正转 / 反转 |
| `w/s` `a/d` `r/f` | 末端模式:前/后、左/右、上/下(工位方向,已按 `base_yaw_deg` 换算) |
| `[` / `]` | 步长减 / 增(关节 1/2/3/5°,末端 0.5/1/2/5 cm) |
| `,` / `.` | 夹爪闭 / 开(每次 0.5,范围 0~5) |
| `p` | 打印状态 |
| `h` → `y` | 慢速回零(路径不做碰撞检查) |
| 空格 | 运动中刹停 |
| `x` / `X` | 退出(需在零位)/ 强制阻尼退出 |
| `Ctrl+C` | 紧急阻尼退出 |

- 零位折叠时末端模式 IK 无解,要先用关节模式把 J2/J3 展开。
- 每步末端位移不超过 5 cm;贴近限位、IK 跳解、末端低于高度下限的目标都会被拒绝。

## 相机快照

```bash
conda activate arx5
python scripts/rs_snapshot.py                          # 所有相机各存 3 帧 + overview.png
python scripts/rs_snapshot.py -n 5 --serial 218622274805
```

输出在 `data/camera_snapshots/<时间戳>/`,每帧对应三个文件:`*_color.png`、`*_depth.png`(伪彩色,0~1 m)、`*_depth_raw.npy`(原始 z16)。

## 相机取图

```bash
conda activate arx5
python scripts/capture_cameras.py            # 连接检查 + 取图(RealSense + Orbbec),输出到 data/camera_check/<时间戳>/,overview.png 为总览图
```

最后会打印"连接检查":按 `EXPECTED` 里登记的 3 个序列号逐一核对是否在线、是否 USB3、能否取图,全部通过才以 0 退出。换相机后要同步更新脚本里的 `EXPECTED`。

## PhysRSI-Eval 真机评测(吐司放入烤面包机, evaluate / K0)

由 Codex(默认 gpt-6-astra / xhigh)通过 PhysRSI 协议的 4 个工具控制双臂,只用三路 640x480 RGB,无步数上限,由人工判定成功或失败。配置文件为 `physrsi_real/config.json`,任务定义为 `physrsi_real/task.json`。

```bash
conda activate arx5
python -m physrsi_real.test_offline                      # 离线测试(假臂,不连硬件)
python -m physrsi_real cameras                           # 只读:三路 RGB 各存一张,核对相机映射
python -m physrsi_real codex-check --system gpt-6-astra  # 只做 Codex 握手,不发 turn
python -m physrsi_real k0 --system gpt-6-astra --fake    # 演练:假臂 + 灰图,会消耗模型额度
python -m physrsi_real k0 --system gpt-6-astra           # 真机:3 个 episode,连接前两臂必须在零位
```

| 按键 | 作用 |
|---|---|
| 空格 | 急停:保持当前位置,本 episode 判失败 |
| `g` | 操作员判定吐司已放入:本 episode 判成功并结束 |
| `Ctrl+C` | 中止:臂保持当前位置,再选 `h` 慢速回零或 `x` 阻尼退出 |

- 每个 episode 开始前,要求复位场景并按 `y`,之后双臂张开夹爪,用 ≥6 s 慢速移到准备位 `ready_q`(每臂一组,J1 与零位相同:左 +90°、右 -90°)。
- 每个动作的执行方式:先离线做有界 IK,然后校验关节余量带 5°、所有关键点与指尖不低于桌面 +1 cm、两臂间距 ≥10 cm、单步关节变化 ≤0.1 rad;校验不通过就拒绝,臂不动。每个动作执行约 1 s。
- 输出在 `runs_real/<system>/toast_into_toaster/K0/r<i>/`(client/ 下是观测、动作、图像和 receipt;agent/ 下是 Codex 事件日志),`summary.json` 记录平均分。中断后重跑同一条命令,已判分的 episode 会跳过。

## 开机流程

见仓库根目录 `README.md`。一键自检:`bash scripts/boot.sh`(CAN 拉起 + SDK + 相机 + 点动离线测试,不会让臂动)。
