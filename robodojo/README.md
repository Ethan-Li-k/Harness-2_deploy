# Robodojo PICO 遥操作(ARX X5 2023 双臂,Ubuntu 20.04)

来源:上游 EVA-CLIENT `926cdf4`(lzk5090:/lizekai/RSIws/reference/ref/repo/EVA-CLIENT)
→ r4 交付包 `4e35ce4e`(原样保存在 `robodojo/r4/`)→ 本分支 `robodojo` 的本机适配。
机械臂安全规则以 `~/Robodojo/CLAUDE.md` 为准。

## 和 r4 的区别

| 项 | r4 | 本机 |
|---|---|---|
| 系统 | Ubuntu 22.04 / glibc ≥ 2.35,自带 venv | Ubuntu 20.04 / glibc 2.31,conda 环境 `eva-teleop`(3.11)、`eva-x5`(3.12),`PYTHONNOUSERSITE=1` |
| 服务管理 | tmux | `setsid` + `robodojo/run/*.pid`,日志 `robodojo/logs/` |
| adb | 22.04 deb(需 glibc 2.34) | `sudo apt install adb` 或 `robodojo/setup_adb.sh` |
| SDK | 内置 1aa8a7d2,`type 2`,夹爪 -3.4~0.1 | `~/Robodojo/ref/repo/ARX5_beta` V2.1.3,`type 0`(其他类型直接拒绝),夹爪 0=闭 / 4.0=开 |
| HOME | 全 0 关节(J1 朝两臂之间) | `station.HOME_Q_DEG`:左 J1=+90°、右 J1=-90°,与 `physrsi_real/config.json` 一致 |
| 真机启动动作 | 固定 5 s 移到全 0;reset 脚本做 J2 试探 | **不动**:检查两臂距 HOME ≤ 3°,不满足就拒绝、不发任何位置指令;满足则原地保持 |
| VR→基座映射 | 两臂共用 | 每臂按 `base_yaw ±90°` 单独旋转:手往前推,两臂都朝工位正前方 |
| 工作空间 | 按臂朝 base +x 设计 | r4 的框按 HOME J1 旋转;link6 z ≥ 0.1365(指尖朝下离桌面 ≥ 16 mm),两框指尖间距 ≥ 0.14 m |
| 遥操作步长 | 0.03 rad/拍 | 0.01 rad/拍(30 Hz 约 0.3 rad/s);RESET/HOME 仍为 0.15 rad/s |
| 硬件节点频率 | 100 Hz | 30 Hz(与 EVA 一致,每条指令插值 1/30 s) |
| 相机 | 3 × D405,640x480,手调曝光 | Orbbec 335L(cam_high)+ 2 × D405;D405 按 848x480 取流再缩放到 640x480,自动曝光;右腕图像转 180° |

工位参数只写在 `src/robots/zoo/arx_x5/station.py` 一处。
`tests/teleop_client/test_robodojo_station.py` 会和 `~/Robodojo/physrsi_real/config.json` 对照。

## 一次性安装

```bash
cd ~/arx-x5-teleop
bash robodojo/setup_env.sh        # conda 环境 eva-teleop
sudo apt install -y adb           # 或: bash robodojo/setup_adb.sh
bash robodojo/verify.sh           # 离线测试
bash robodojo/setup_hw_env.sh     # 只有上真机才需要: conda 环境 eva-x5
```

## 模拟(不接真机)

```bash
bash robodojo/start_stack.sh fake   # Fake X5 + WebXR + EVA,全部在 127.0.0.1
```

1. 在浏览器打开 http://127.0.0.1:8080/ 。
2. 头显打开开发者模式和 USB 调试,用数据线接到电脑,在头显里允许调试。`adb devices -l` 应该显示 `device`。
3. 运行 `bash robodojo/connect_pico.sh`。token 会自动从 `robodojo/run/vr_token` 读取。
4. 头显浏览器打开页面后,**面朝工位正前方(烤面包机方向)** 点 ENTER MR。
5. 在 EVA 里依次操作:COLLECT → 选 `FAKE_X5_INPUT_CHECK` → 开 ARM → 长按对应一侧的 Grip 约 1 s 授权 → 慢慢移动手柄,扳机控制夹爪。B 键切换 ARM。
6. 复位:先关 ARM,再点 RESET / HOME(或按左手 X)。两臂回到 Robodojo 零位(J1 ±90°),夹爪保持当前开合。
7. 结束:`bash robodojo/stop_stack.sh`,然后 `adb reverse --remove tcp:43876`。

模拟配置继承真机配置,所以 HOME、映射、工作空间和步长与真机完全一致。

## 真机(只能由人在现场执行)

前置条件(见 CLAUDE.md):

- 两臂停在 Robodojo 零位(J1 朝前);
- 1.5 m 内没有人、没有易碎物,急停 / 电源开关在手边;
- 没有其他进程占用 can1、can3 或相机。

1. `bash ~/Robodojo/scripts/boot.sh`,把 CAN 拉起来。
2. **第一次使用 eva-x5 环境前**,先用它跑一遍只读检查:
   `PYTHONNOUSERSITE=1 ~/anaconda3/envs/eva-x5/bin/python ~/Robodojo/scripts/arx_readonly_check.py --port can1`(can3 同样做一遍)。
   对照实物确认读数合理。
3. 终端 A:`bash robodojo/run_hardware.sh`,输入 `yes`。
   - 两臂都在零位 3° 以内时,日志打印 `verified at HOME and holding position`。
   - 否则直接拒绝启动,并列出偏差最大的关节。
4. 终端 B:`bash robodojo/start_stack.sh real`,然后按"模拟"一节的第 2~5 步操作,任务选 `ROBODOJO_PICO_TELEOP_CHECK`。
   - 第一次上真机:只授权一只手,小幅、慢速移动;先确认方向正确,再扩大动作。
5. 结束:
   - EVA 里先关 ARM,点 RESET / HOME,等两臂回到零位;
   - 终端 A 按 Ctrl+C(节点让臂进入阻尼后断开);
   - 最后 `bash robodojo/stop_stack.sh`。
6. 出现异常声音、抖动或偏离预期时,**第一动作是断电**。

尚未在真机上验证的内容:

- 方向映射的实际手感;
- 0.01 rad/拍下的跟随效果;
- Orbbec / D405 在 eva-x5 环境里能否出图;
- SDK V2.1.3 在 eva-x5(pin 4.1.0 + numpy 2.4.6,与实验室 arx5 同为 numpy 2)里的实际运行。openpi-client 声明 numpy<2,但传输层用到的编解码与 numpy 版本无关,已验证 eva-x5 与 eva-teleop(numpy 1.26)互相解码一致。r4 的 N1 限制仍然有效:EVAL/RL 流程不得在真机上使用。

上游的 `examples/hardware/arx_x5/run_hardware.sh` 和 `reset_hardware.sh` 已改为直接拒绝运行。
