# PROGRESS

## 2026-10-29 配置 ARX5_beta SDK 并检测系统适配性

**问题 / 背景**
- 需要在本机(Ubuntu 20.04.6, 内核 5.15.76-rt53, glibc 2.31)上配置 [ARX5_beta](https://github.com/ARXroboticsX/ARX5_beta)。官方 README 写明"只支持 Ubuntu 24.04"。
- SDK 是闭源发行版: `bimanual/` 全是 `cpython-312-x86_64` 的 Cython `.so`,工具(ARX_CAN_doctor、start_CAN、01_global_nopasswd_sudo.sh.x)均为 PyInstaller / shc 加密二进制。

**做了什么**
- 克隆到 `ref/repo/ARX5_beta`(depth 1)。
- 新建独立 conda 环境 `arx5`(Python 3.12),用清华源装 `numpy 2.5.4 / python-can 4.6.1 / pin 4.1.0 / ruckig 0.19.4`;设置 `PYTHONNOUSERSITE=1`,屏蔽 `~/.local` 里已有的 openpi-client 等包(其要求 numpy<2,会产生冲突告警)。
- `conda run -n arx5 bash setup.sh --check`:系统/Python/依赖/SDK 自检(import + FK/IK 往返)全部通过,SDK 1.0.0。

**适配结论**
| 组件 | 结论 | 依据 |
|---|---|---|
| `bimanual` SDK `.so` | 可用 | 最高需要 GLIBC_2.14,本机 2.31 |
| `start_CAN/arx_canN` | ELF 可加载,内容加密无法审查 | 内嵌 ELF 需 GLIBC_2.14 |
| `ARX_CAN_doctor` | **不可用** | PyInstaller 内嵌 libpython3.12 / libcrypto.so.3 需 GLIBC_2.38;实测报 `libm.so.6: version 'GLIBC_2.38' not found` |
| can-utils | 未安装 | 需 `sudo apt install can-utils` |
| USB2CAN | 已插 2 个(ttyACM0/1, 16d0:117e),无 udev 规则、无 can 接口 | `udevadm info` |

**以后如何避免**
- ARX 的发行版二进制默认在 24.04 上构建;拿到新版本先用 `objdump -T` 检查 GLIBC 需求,PyInstaller 包要解开内嵌库检查(脚本思路:解析 `MEI\014\013\012\013\016` cookie 后的 TOC)。
- 不要在 base 环境里装 SDK 依赖;`~/.local` 下有 Python 3.12 用户包,新环境要设 `PYTHONNOUSERSITE=1`。
- `01_global_nopasswd_sudo.sh.x` 会给全局 sudo 免密,属于安全降级,未执行。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 写入机械臂安全约束 + CAN 手动配置脚本

**问题 / 背景**
- 实验室机械臂是 ARX X5 **2023 款**(`type: 0`),调试时安全优先,需要把约束固化下来,不能每次靠口头提醒。
- 离线反射 SDK 发现两处安全隐患:`SafetyConfig` 默认 `limit_margin=0.0, overlimit_fatal=False`(不留余量、越限不报错);`single_arm_demo.py` 启动时 `go_home(1)`、Ctrl+C 时 `go_home(0.5)`,都是快速运动。
- `ARX_CAN_doctor` 在本机跑不起来,需要手动配置 CAN。

**改了什么**
- 新建 `CLAUDE.md`:硬件型号/限位表、conda 环境约定(每个项目新建环境、`PYTHONNOUSERSITE=1`)、机械臂安全红线(Agent 不自主执行任何可能使能/运动的代码)与上机调试流程。
- 新建 `scripts/setup_arx_can.sh`:按 USB2CAN 序列号写 udev 规则,生成固定软链 `/dev/arxcanN`,再用 slcand 以 1 Mbit/s 挂成 can1/can3。只做了 `bash -n` 语法检查,未执行(需要 sudo)。

**以后如何避免**
- 闭源 SDK 先离线 `inspect` 出 `SafetyConfig` 默认值和 demo 的实际动作,再决定能不能上机。
- 臂和 CAN 口的对应关系靠序列号固定,不靠 ttyACM 编号。已拔插确认:`001D00224C48570920373330`=左臂=can1,`002400354C48570E20353734`=右臂=can3。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 CAN 配置完成 + 首次上机只读检查脚本

**问题 / 背景**
- 用户执行 `scripts/setup_arx_can.sh`:can-utils 已装,udev 规则生效(`/dev/arxcan1 -> ttyACM0`、`/dev/arxcan3 -> ttyACM1`),can1 / can3 均为 UP。slcan 网卡状态显示 `UNKNOWN` 属正常。被动 `candump` 无流量,因为 ARX 电机只在收到指令后才回报文,所以无法靠被动抓包判断臂是否上电。
- 离线反射发现:`ArmController.start()` 会读取 `q0` 并调用 `_enable_all`,随后运行 200 Hz 控制循环,模式有 `IDLE/PROTECT/GRAVITY/JOINT/EE_POSE`。**SDK 不存在"不使能电机的纯只读"路径**,IDLE 模式下是保持位置还是松开力矩无法确认。

**改了什么**
- 新建 `scripts/arx_readonly_check.py`:连接前逐项人工确认(场地、急停、零位、单臂);只调用 `get_*`;采样期间关节漂移超过 0.05 rad 立即 `damp`;退出时只做 `damp` → `close`,不回零。
- 离线单测发现:零位本身就是 J2/J3 的下限(0°),一开始用"向内 5° 余量"判断,会把正常零位误报为越界。改为只读检查"向外 3° 容差";运动目标仍按"向内 ≥5° 余量"。

**以后如何避免**
- 区分两类限位检查:读数合理性(向外放容差)与运动目标安全性(向内留余量)。
- CAN 配置不会持久化:重启或重插适配器后要执行 `sudo bash scripts/setup_arx_can.sh --up-only`。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 双臂只读检查结果

**结果**
- 左臂(can1)和右臂(can3)通信均正常:`tx_errors=0`,无故障、无离线、无越限;控制循环 200 Hz,`loop_dt_max` 1.3~1.7 ms。
- 夹爪约 0.03(闭合,在 0~5 范围内)。J2~J6 接近 0°,J4 约 -3° ~ -6°。
- **J1:左臂 96.0°,右臂 81.3°。** FK 交叉验证自洽:设零位时末端到 J1 轴距离为 r≈0.097 m,则 x=r(cosθ-1)、y=r·sinθ,与读数误差 ≤1 mm。物理朝向待用户确认(底座确实转过,还是零点丢失)。
- 连接后 SDK 处于 `PROTECT`(阻尼)模式。

**改了什么**
- `arx_readonly_check.py`:`get_joint_positions()` 返回 7 个值(含夹爪),改为只取前 6 个。
- `CLAUDE.md`:补充"连接即进入阻尼模式"、"折叠≠零位,回零前先读 J1"两条。

**以后如何避免**
- 回零之类的大范围动作,先读当前关节角并算出位移量,再定 duration。不要默认臂已在零位。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 左臂 J1 零点确认

- 用户手动把左臂 J1 转回约 90° 后复测(Agent 在用户逐项确认安全清单后运行只读脚本):J1 从 96.0° 变为 1.78°,其余关节不变,末端 xyz ≈ (-0.2, 3.5, -5.5) mm。
- 结论:之前 J1≈90° 是底座确实转过了,**零点正常、没有丢**。J4 在零位下固定约 -3.3°(两次读数一致),属于静态偏差。
- 右臂 J1 仍为 81.3°,未处理。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 右臂 J1 零点确认

- 用户手动把右臂 J1 转回约 90° 后复测(用户逐项确认安全清单后,由 Agent 运行只读脚本):J1 从 81.3° 变为 0.40°,末端 xyz ≈ (-0.5, 0.7, -10.2) mm。
- 结论:右臂零点同样正常。J4 在零位下固定约 -6.0°(两次读数一致),为静态偏差;下发 J4 目标时要考虑这个偏差。
- 至此**双臂均在零位附近,通信和读数正常**,可以进入运动测试。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 键盘点动测试脚本

**需求**:用键盘控制机械臂运动,每次按键位移不超过 5 cm(或按角度)。

**改了什么**
- 新建 `scripts/arx_keyboard_teleop.py`,提供关节模式和末端平移模式。复用 `arx_readonly_check.py` 的安全清单 `confirm()`、`ARM_TYPE`、SDK 路径。
- 每步下发前离线校验:末端位移 ≤ 5 cm(关节模式也用 FK 算实际位移)、单步关节变化 ≤ 15°(挡住 IK 跳解)、限位向内留 5° 余量、末端高度下限 `Z_MIN=-2 cm`。末端模式先离线 IK 再校验,最终下发的是校验过的关节目标。
- 每步时长由速度上限决定(0.25 rad/s、5 cm/s,至少 1 s);从阻尼切到位置保持时原地保持 3 s;运动中只响应空格刹停,积压的按键全部丢弃;每个周期都检查 SDK 的 fault/offline/overlimit,有异常就抛错并退到阻尼。
- 不在零位时禁止普通退出(阻尼会让臂下沉),回零需要按 `h` 再按 `y` 确认。
- 新建 `docs/COMMANDS.md` 命令速查。

**离线验证**(假的机械臂对象 + 回放按键,17 项全部符合预期)
- 零位时 J2 往负方向被拒、往正方向放行;零位下末端模式 IK 无解被拒;展开后末端 +x 1 cm 实测 Δ=0.99 cm;+z 5 cm 实测 Δ=4.99 cm。
- 伸展姿态下 J1 转 5° 末端走 5.2 cm,超过 5 cm 被拒。说明在关节模式下,"按角度"不能保证 5 cm,必须用 FK 校验。
- 运动中按空格会以 0.2 s 刹停;fault 能触发 RuntimeError;转义序列不会误触 `[`。

**以后如何避免**
- 末端位移上限要按 FK 计算的实际位移来约束,不能只限关节角。
- 限位检查采用"只拦往限位方向更深的目标",否则零位(本身就在余量带内)无法起步。
- 上机前必须由人执行。首次建议:关节模式、1° 步长、只动 J1。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 相机连接检查

- 识别到 3 台 RealSense,均为 USB 3.2:D435 `261922074923`(固件 5.15.1.55)、D405 `218622274805`(5.17.0.10)、D405 `218622279615`(5.12.14.100)。librealsense 推荐的固件版本为 5.17.0.10。
- 验证方法:`rs-enumerate-devices` 枚举,再对每台的深度节点(/dev/video0、6、12)用 `v4l2-ctl --stream-mmap --stream-count=30` 抓帧。3 台都拿到 30/30 帧,且没有被其他进程占用。
- 所有 Python 环境都没装 pyrealsense2,后续要在 Python 里取图,需要在对应 conda 环境里安装。
- 写入 CLAUDE.md 硬件清单。固件未升级(需用户决定)。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 相机取图

- 经用户同意,在 `arx5` 里安装 `pyrealsense2 2.59.1.11053` 和 `opencv-python-headless 5.0.0.93`,numpy 仍为 2.5.4。CLAUDE.md 的环境重建命令已同步更新。
- 新建 `scripts/rs_snapshot.py`:逐台开流,丢弃前 30 帧等自动曝光收敛,深度对齐到彩色后保存彩色图、伪彩色深度图、原始深度,并拼成 `overview.png`。
- 首次结果保存在 `data/camera_snapshots/20261029_224631/`:
  - D435:有效深度 86~88%,中心深度约 0.93 m。镜头朝向桌下的地面、三脚架和椅子,看不到工作区。
  - D405 `…4805`:有效深度约 50%,中心深度约 0.36 m。D405 `…9615`:有效深度约 65%,中心深度约 0.42 m。两台画面里都能看到一个 X5 夹爪,底部还有近处的黑色指状物,看起来像腕部相机。
  - D405 有效深度偏低是正常现象:它没有红外投射器,纯被动双目,在白色无纹理的桌面上匹配不出深度;最佳工作距离 7~50 cm,更远就会变稀疏。

**以后如何避免**:多台 RealSense 共用一个 hub 时,只做检查就逐台开流;要长期同时开流,得先评估 USB 带宽。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 三相机取图脚本

**改了什么**
- `arx5` 环境新增 `pyrealsense2 2.59.1`、`pillow 13.0.0`。
- 新建 `scripts/capture_cameras.py`:依次从每台相机取彩色图、深度伪彩色图和 16 位原始深度图,并拼成总览图 `overview.png`,同时打印有效深度比例和画面中心距离。

**遇到的问题**
1. `enable_stream` 不指定分辨率时报 `Couldn't resolve requests`(SDK 自动挑的组合冲突)。改为按型号显式指定:D435 深度 848x480、彩色 1280x720;D405 彩色和深度出自同一个传感器,两路都是 848x480;全部 30 fps。
2. pyrealsense2 2.59 报出的型号名是 `RealSense D435`,没有 `Intel` 前缀,所以字符串替换没生效,导致 KeyError。改为取名称的最后一段作为型号。

**首次结果**(`data/camera_check/20261029_225008`)
- D435:有效深度 82%,中心距离 0.95 m。目前朝向桌下和地面,机位还需要调整。
- 两台 D405(腕部相机,画面下方能看到夹爪指尖):有效深度 51~53%。主要损失在白色无纹理桌面和超过约 0.5 m 的远景,这是 D405 的特性(没有红外投射器,最佳工作距离 7~50 cm),不是故障。

**以后如何避免**
- RealSense 的流配置一律显式写全(分辨率、格式、fps),不要依赖默认解析。
- 依赖设备名字符串的逻辑要考虑到 SDK 版本之间的差异。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 相机复检:D435 换成 Orbbec Gemini 335L,接入 Orbbec SDK

**问题**
- 复检时 `rs-enumerate-devices` 只看到两台 D405。查内核日志:22:53 端口 2-8 上的 D435 断开,22:59 同一端口接入了 **Orbbec Gemini 335L**(2bc5:0804,序列号 CP28563000VV,USB 3)。
- 用 V4L2 直接抓帧:彩色和红外都能出帧,深度节点 10 秒内一帧都没有。Orbbec 的深度要经过 SDK 初始化才会输出。

**做了什么**
- `arx5` 环境装了 `pyorbbecsdk2 2.1.2`,连带装了 opencv-python 5.0、pygame、av、pynput 等依赖。检查了 glibc 兼容性:SDK 最高要求 GLIBC 2.17 / GLIBCXX 3.4.22,本机分别是 2.31 / 3.4.28。
- 不装 udev 规则也能用:深度 60/60 帧,彩色 51/60(缺的是启动阶段的帧)。
- `capture_cameras.py` 拆成 `capture_realsense` 和 `capture_orbbec` 两个函数,`list_cameras()` 汇总两家的相机。Orbbec 输出 RGB,深度用 jet 伪彩色(0.1~3 m 截断),它的 `depth_scale` 单位是毫米,换算成米。
- 结果(`data/camera_check/20261029_230605`):335L 有效深度 84%,白色桌面也测得出来(带投射器);两台 D405 分别为 55% 和 62%。

**以后如何避免**
- "相机不见了"先查 `journalctl -k` 里的 USB 断开 / 接入记录,确认是不是硬件被换了,再去怀疑驱动。
- Orbbec 的深度不能用 V4L2 裸抓来判断好坏,要用 SDK 测。
- 不同厂家的 depth_scale 单位不一样(RealSense 是米/单位,Orbbec 是毫米/单位),统一换算成米。

**待办**:Orbbec udev 规则还没装(需要 sudo),IMU、元数据、固件升级会用到。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)
- 补充:`arx5` 里同时存在 opencv-python(23:04 随 pyorbbecsdk2 装入)和 opencv-python-headless(22:46 由别人另外装入,`CLAUDE.md` 的重建命令里也加了这一项),两者都是 5.0.0.93,共用 `cv2/` 目录。目前能正常 import。已在 `CLAUDE.md` 注明不能单独卸载其中一个。

## 2026-10-29 Orbbec udev 规则生效 + 相机连接检查

- 用户安装了 `/etc/udev/rules.d/99-obsensor-libusb.rules`,并且只对 Orbbec 设备重新触发了 udev。已确认生效:`/dev/Gemini_335L -> bus/usb/002/010`,权限 `crw-rw-rw-`。
- `capture_cameras.py` 增加连接检查:`EXPECTED` 登记 3 台相机的序列号和用途。检查内容:有没有缺少的相机、有没有未登记的相机、是否跑在 USB 3、取图是否成功。单台取图失败会记进汇总,继续检查其余相机,最后以非零码退出。
- 结果(`data/camera_check/20261029_231224`):3 台全部通过。D405 有效深度 55% / 64%,335L 为 84%。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 PhysRSI-Eval evaluate(K0)接入真机 ARX X5 + Codex:吐司放入烤面包机

**需求**:用 `ref/repo/PhysRSI-Eval-code` 的 evaluate 协议,由本机 Codex 控制真实的 ARX X5 双臂,完成"把吐司放入烤面包机"。用户确定的设定:双臂保持原协议,两臂并排同向、间距 0.6 m;动作自动执行,空格急停;人工判成功/失败;无步数上限;桌面在基座系下高 10 mm;只用 RGB(头部 335L,左腕 D405 `…4805`,右腕 D405 `…9615`)。

**改了什么**(新建 `physrsi_real/`,ref 仓库一行未改)
- 复用 ref 仓库的 `CodexAgent`、`ToolHost` 和 `protocol`(无系统提示词,提示词为 "evaluate task",4 个工具),只把仿真 `Episode` 换成 `RealEpisode`:接口不变,观测包字段相同,`step_id` 记录已执行的动作数。
- `RealToolHost` 只改两处:`robodojo_contract` 改为真机描述(坐标系、安全包络、只有 RGB、无步数上限);收尾原因区分 `operator_stop`。
- 动作语义与仿真相同:从实测关节角出发,做 `steps` 次有界 DLS(每次 2 cm / 0.1 rad / 0.05 rad)。在此之上,真机还把单步关节变化截到 0.1 rad,并做安全校验(关节余量带、关键点与指尖高度、两臂间距,规则是"只拦往更深处走的目标"),最后用 `set_joint_positions` 约 1 s 执行完。
- 判分:按 `g` 判成功;急停判失败;agent 自己结束或推理超时则由操作员按 y/n 判分。
- arx5 环境里没有 scipy 和 msgpack:旋转换算用 numpy 自己实现(与 scipy 对比误差约 2e-15);msgpack 只在仿真 RPC 里用到,导入时放一个空模块,没有新增依赖。

**验证**
- `python -m physrsi_real.test_offline` 20/20 通过:自写 URDF 正解与 SDK `forward_kinematics` 的位移误差为 0.00 mm;合法动作的末端朝目标移动;旧 request_id、超过 5 cm、reason 含中文都被拒绝;一直往下压,最低点停在 z=0.021 m(下限 0.020 m);急停、`g`、actor_completed 三种收尾都符合预期。
- `codex-check`:Codex 0.165.0 app-server 握手成功,建线程成功(gpt-6-astra / xhigh,带 4 个动态工具)。
- `cameras`:三路 640x480 RGB 均出图(`data/camera_check/physrsi_20261029_233118/`)。335L 正对双臂;烤面包机在机器人右侧,吐司盘在左侧。
- **真机部分未执行**(安全红线),需要操作员现场运行。

**以后如何避免**
- SDK 的 FK 输出系原点不在 base_link(零位时约为 0),比较时用位移,不要直接比绝对坐标。
- 复用外部仓库时优先换掉后端,不要改协议文本;改了就不再是同一个评测条件。
- `tip_offset_m=0.15` 和 `table_z_m=0.010`(按"桌面比基座高 10 mm"理解)都是保守取值,上机前要实测核对。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-29 会话交接

- 新建 `docs/review/handoff_20261029_arx_setup.md`:内容包括环境、硬件实测状态、闭源 SDK 的已知行为、各文件的作用和验证状态、点动脚本的设计要点、与 PhysRSI 并行线的交集、待办和工具层面的坑。
- 点动脚本的离线测试原本放在临时目录,已迁到 `scripts/test_arx_teleop_offline.py`,接手的人可以直接重跑(交接前已重跑通过)。

commit: 无(`/home/franka/Robodojo` 不是 git 仓库)

## 2026-10-30 opencv 双安装清理后修复 cv2

**问题**:用户只卸载了 opencv-python-headless,两个包共用 `cv2/` 目录,卸载把文件一并删掉,留下的 opencv-python 导入后没有 `cvtColor`,`capture_cameras.py` 在 Orbbec 取图处报 `AttributeError`(退出码 1)。

**改动**:`arx5` 环境里 `pip install --force-reinstall --no-deps opencv-python==5.0.0.93`。重跑 `capture_cameras.py`,3 台相机全部通过(`data/camera_check/20261030_134342`)。现在环境里只有 opencv-python。

**以后如何避免**:清理 opencv 双安装要么两个一起卸载再装一个,要么卸载后立刻 `--force-reinstall` 保留的那个(见 CLAUDE.md)。

commit: 无(已 `git init`,但尚无提交)

## 2026-10-30 工位几何实测值落地 + 点动高度下限改为基座系 + README

**问题**
1. 用户实测:桌面比基座低 10 mm(±1 mm),指尖到 link6 原点 13 cm(±0.5 cm)。`physrsi_real/config.json` 里 `table_z_m=+0.010`、`tip_offset_m=0.15` 都是当时的估计,而且 `table_z_m` **符号取反了**(桌面在基座下方,应为负)。
2. 点动脚本的 `Z_MIN=-2 cm` 以 SDK 零位末端为原点,既不是基座系,也只检查 link6 原点,不管指尖;指尖朝下时实际可比 link6 低 13 cm,保护形同虚设。
3. 开机步骤没有集中说明。

**改动**
- `physrsi_real/config.json`:`table_z_m` 0.010 → **-0.010**,`tip_offset_m` 0.15 → **0.13**,更新 `_说明`。`z_min = table_z + clearance = 0`,与用户"基座系 z ≥ 0"的规则一致。`physrsi_real.test_offline` 20/20 通过。
- `scripts/arx_keyboard_teleop.py`:删除 `Z_MIN`,新增 `Z_FLOOR=0`、`lowest_z(q)`(用 URDF 的 `ArmFK.points` 取 J2~J6 原点和指尖的最低高度,基座系),`plan_step` 里仍只拦"往更低处走"。`tip_offset_m` 从 `config.json` 读,两边同一个数。URDF 正解的位移已与 SDK `forward_kinematics` 交叉验证一致(差 0.0 mm)。
- `scripts/test_arx_teleop_offline.py`:原用例 7 其实是被限位拦下,没测到高度下限;新增 7b/7c,构造贴近桌面的相邻姿态,验证往下一步被拒、往回一步放行。全部通过。
- `CLAUDE.md` 记录工位几何和换算关系;新增 `README.md`(开机流程、常见问题);新增 `.gitignore`(`ref/repo/`、`data/`、`runs_real/`、`Log/`、缓存)。
- 清理 `Z_MIN` 的相关注释。

**第一次点动真机测试(左臂 can1,用户执行)结论**:无 fault;J1、J2 正反转方向正确,每步约 0.9° 而不是 1°(目标由实测 q 加步长得出,到位容差约 0.1°,不累积);回零后各关节回到 0 附近(J4 -0.7°~-0.8°);阻尼退出 400 周期正常。未测:夹爪、右臂、末端模式、`x` 正常退出。

**以后如何避免**
- 高度下限一律用基座系,并覆盖指尖;不要用 SDK FK 的绝对 z(原点在零位末端)。
- 配置里的高度值写清楚参考系和正负号,量完就更新 `_说明`。

commit: cecc0ac

## 2026-10-30 新增开机自检脚本

**改动**:新增 `scripts/boot.sh`,把 README 第 2、3 步合成一条命令:CAN 缺才拉起(需要 sudo)、`setup.sh --check`、`capture_cameras.py`、点动离线测试,最后汇总,有失败项退出码为 1;`--no-cam` 跳过相机。不用 `set -e`,保证某项失败时其余项仍跑完。全程不会让臂动。README 和 COMMANDS 已指向它。
**验证**:`bash -n` 通过;在 can1/can3 已就绪时实跑,4 项全过(未触发 sudo 分支,CAN 缺失时的路径未实测)。
**以后如何避免**:无。

## 2026-10-30 给 Codex 的合约加夹爪朝向备注

**问题**:用户指出两个夹爪在零位是对向的,使用前需先转 90° 才是夹爪朝外的姿势,抓吐司前要先确定好夹爪位置,需要告诉 Codex。
**改动**:`physrsi_real/episode.py` 的 `real_contract` 新增 `operator_note` 键。Codex 的用户提示词按协议固定为 `"evaluate task"`,不能改(改了就不是同一评测条件),任务信息只能经 `robodojo_contract` 工具返回,所以加在合约里。离线测试 20/20 通过。
**未改**:`config.json` 的 `ready_q` 仍是 J6=0,即臂回准备位时夹爪还没转 90°,需要 Codex 自己先转;是否把转 90° 并入准备位由用户决定。
**以后如何避免**:给 Codex 的任何额外信息都放进合约,不要动固定提示词。

## 2026-10-30 撤销合约里的夹爪朝向备注

用户决定不靠提示词告诉 Codex,改为把"夹爪转 90°"并入准备位 `ready_q`。已删除 `real_contract` 里的 `operator_note`(离线测试 20/20)。`ready_q` 的 J6 符号待用户现场确认后再改。
URDF 事实:joint6 轴为 link5 系 +x,限位 ±120°;零位时该轴指向基座 +x(夹爪朝向),所以 J6 是绕夹爪自身轴的滚转,不是俯视下的转动。URDF 里没有手指关节,无法从模型推出哪个符号对应"朝外"。

## 2026-10-30 零位改为 home_q_deg(左 J1=+90°,右 J1=-90°)

**问题**:用户要求把当前折叠姿态设为新零位:can1 `[90, 0.2, 0.5, -3.2, 0.9, -1.1]`,can3 `[-90, 0.3, 0.3, -5.4, -1.5, -4.1]`(度)。

**改动**(软件零位,不改电机编码器零点,FK/IK/限位仍按原关节角)
- `physrsi_real/config.json`:`arms.left/right` 增加 `home_q_deg`。
- `physrsi_real/__main__.py`:连接时的"在零位"检查、评测结束回零、异常回零都改用 `home_q_deg`;`slow_move` 支持每臂各自的目标;`--fake` 假臂从新零位起步。
- `scripts/arx_keyboard_teleop.py`:`h` 回零和 `x` 退出检查按 `--port` 取对应 `home_q_deg`。
- `scripts/arx_readonly_check.py`:打印读数与零位的偏差;`scripts/boot.sh` 提醒文字改为 J1 ±90°。
- 测试:`physrsi_real.test_offline` 新增 3 项,23/23 通过;`test_arx_teleop_offline.py` 新增第 18 项(两臂在新零位可退出、J1=0 被判不在零位、回零到 home_q_deg,用时 6.3 s)。

**注意**
- 随后用户要求准备位也保持 J1=±90°:`ready_q` 改为每臂一组 `{"left": [+π/2, 1.2, 1.0, -0.6, 0, 0], "right": [-π/2, ...]}`,回准备位时底座不再转动。离线测试 24/24 通过。
- 用户确认实物上 J1=±90° 朝前(朝烤面包机和吐司),之前"基座与环境系同向"的假设是错的。修正:
  - `config.json` 每臂加 `base_yaw_deg`:左 -90°(基座 x 指向环境 -y),右 +90°(基座 x 指向环境 +y)。
  - `kinematics.DualKinematics` 的基座变换加入 yaw,末端位姿、IK 目标、高度和两臂间距校验都在正确的环境系下计算。
  - `episode.real_contract`:frame 描述改为"每个基座相对环境系偏航 arm_base_yaw_deg",新增 `arm_base_yaw_deg` 字段。
  - 点动末端模式:`w/s a/d` 改为工位方向(前后/左右),按 `base_yaw_deg` 换算到基座系。
  - 测试:`physrsi_real.test_offline` 25/25(准备位两臂末端都在基座前方 +0.243 m、y 偏移为 0;内转相撞测试改为相对准备位转 1.2 rad);点动测试第 19 项:两臂按 w 末端沿环境 +x 走 0.99 cm,按 a 沿 +y 走 0.99 cm。
- `base_xyz_m`:两基座在中点左右各 0.3 m(间距 0.6 m),2026-10-30 用户确认为准确值。
- 真机未执行。

commit: 无


## 2026-11-02 结果目录改为按尝试、按时间命名

**问题**:用户要求结果目录统一用时间命名,一次实验的全部信息放在同一个目录里。旧结构中,`r<i>/`、`K<kk>/` 作废时会改名为 `.void-<ts>`,运行日志单独放在 `recordings/<ts>/`,每段日志跨多个 episode。

**改动**
- 新增 `physrsi_real/attempts.py`:每次 episode 尝试一个目录 `<YYYYmmdd_HHMMSS>_<r<i>|K<kk>>/`,含 `meta.json`(状态 running → graded → committed / void)、`client/`、`agent/`、`recording/`。作废只改 `meta.json` 里的状态,目录不改名。上游 `evidence.round_dir` 改为按标签查找,所以 `m1_development` 不会读到作废的尝试。
- `recorder.py`:新增 `switch()`,每次尝试开始时把日志切到该尝试目录的 `recording/`,后台取图不中断,帧号从 0 重新计数。
- `__main__.py`:新增 `run_k0()`;`run_chain()`、`session()` 改为新结构;续跑前先把未完成的尝试标为 void;都已完成时只重写汇总,不连接机械臂。`summary.json` 和 `curve.json` 的每行增加 `attempt` 字段(目录名)。
- `scripts/migrate_k0_r3.py`:一次性迁移脚本,把 `gpt-6-astra/.../K0/r3` 和 `recordings/20261102_190228` 合并为 `K0/20261102_190228_r3/`,状态记为 void(19:53 被 Ctrl+C 中止,未判分)。默认只打印对照表,加 `--apply` 才执行。
- 测试:`physrsi_real.test_offline` 54/54 通过。新增覆盖:按尝试分段录制、K0/chain 中断后标 void 再重跑、汇总行带目录名、作废尝试不进入 `m1_development`。
- `docs/COMMANDS.md` 已同步更新。

**注意**
- 用户已执行迁移,并删除了 K0 下其余旧目录(r1、r2、`*.void-*`)以及 `gpt-6-astra-fake`、`gpt-6-sol` 下的旧结构结果。原本加过"组里有旧结构目录就拒绝运行"的检查,用户确认用不上,已去掉。
- 真机未执行。

commit: 无


## 2026-11-02 Codex 操控中 Ctrl+C:选择终止原因,可从终止的动作续跑

**问题**:用户要求 Codex 操控机械臂时按 Ctrl+C 先选原因。选"执行时间过长":视为操作结束,得分为零。选"其它原因":再次运行时可以选择从上次终止的动作继续。

**先实测了 Codex 的行为**(codex 0.166.0,本地假 Responses 服务,不耗额度、不连机械臂)
- 终端 Ctrl+C 会连带杀掉 `codex app-server`(退出码 -2),它和 Python 在同一个前台进程组。
- 新进程 `thread/resume` 能接回线程:SIGINT、stdin 关闭、kill、`turn/interrupt` 四种中断方式都行。历史和动态工具从 `codex-home` 的 rollout 恢复,`instructions` 和工具列表与首轮相同,没回复的工具调用补成 `aborted`。`thread/resume` 会校验 provider。
- r3 那条真实线程的副本(77 MB、180 个动作、含一次 compaction)1.4 s 恢复完,新 turn 正常完成。

**改动**
- `episode.py`:新增 `RealAgent.resume_thread`、`RESUME_PROMPT`、`RealEpisode.snapshot/resume`、`RealToolHost.resume`。新增终止原因 `operator_timeout`(判失败,不问成败)。动作执行到一半被打断时在 `history.json` 里记为 `aborted`。"是否开始过"改看 `episode_id`,续跑时 `started` 留 False,这样 Codex 调 `robodojo_start` 才拿到新观测,之前的动作被拒绝。
- `__main__.py`:`run_round` 捕获 Codex 操控期间的 `KeyboardInterrupt`:原地保持后选原因。选 1 判 0 分并照常收尾;chain 用新进程接回线程做修订。选 2 写 `pause.json`,再把 Ctrl+C 往外抛给 `session` 复位。新增 `restore_pose`(夹爪先张开回到位姿,再闭合)、`no_interrupt`(`recover` 也改用它)。`open_group` 询问续跑或作废。`run_chain` 续跑时不重建 workspace。
- `attempts.py`:新增状态 `paused` 和 `pause.json`,`open_group` 增加 `keep`。
- `recorder.py`:续跑的尝试接着写同一个 `recording/`,帧号接着数。
- 测试:`physrsi_real.test_offline` 89/89 通过(新增 35 项)。另在 scratchpad 跑了一次端到端演练:真 `RealAgent` + 真 `codex app-server` + 假模型 + 假臂,真 SIGINT 发给整个进程组,覆盖 K0 选 1、K0 选 2 后续跑、动作执行中打断、chain 选 1 后修订,11/11 通过。这个脚本没有进仓库。
- `docs/COMMANDS.md` 已同步更新。

**注意**
- 合约的 `terminal` 字段没有加"操作员判定超时",因为改 Codex 能看到的文本等于改实验条件。`operator_stop` 已经提到操作员可以停止;chain 的修订反馈里 Codex 能看到 `operator_timeout`。
- 续跑时 Codex 多收到一条 `RESUME_PROMPT`,这是新增的实验条件。`RESUME_PROMPT` 只说明事实,不含任务策略。
- 回到终止位姿走关节直线,不检查与物体碰撞,靠操作员清空路径。
- 模型正在进行的推理在 Ctrl+C 时丢失。接回后从上一个已完成的步骤继续。
- 真机未执行,真实模型下的续跑也没有跑过(会消耗额度),只用假模型验证过。

commit: 无

## 2026-11-04 插头任务：25分钟任务上限、卸载修订及温度保护

- 用户要求并确认仅对 `plug_in_charger`（K0/chain）启用：实际任务用时1500秒，轮间卸载冷却至少300秒；温度55°C预警、60°C保护、全部电机不高于45°C才允许重新进入位置保持。
- 新增 `safety.py`：独立监测线程每秒读取 SDK 缓存、显示/记录14个电机温度；用主线程信号打断模型或键盘等待；缺失、无效、过期温度及电机故障也锁止任务。`wall_time_limit` 不依赖模型推理计时，暂停记录累计实际用时；旧暂停缺少用时则拒绝续跑。
- 正常收尾先写 `client/end_pose.json`（关节、EEF、夹爪、温度、实际用时），操作员确认取走物体和回零路径后回零，通过到位检查再卸载，然后才允许策略修订。回零被取消/失败或失能失败均禁止修订。安全回零、冷却和修订不计入25分钟任务预算。
- 卸载调用顺序：`SingleArm.disable()` 切 IDLE → `_ctrl.stop()` 停控制线程 → `_ctrl._disable_all()` 失能六个关节和独立夹爪，避免把停止发送位置命令误认为全部电机已经失能。下一轮先等待冷却时间，再确认零位并重新连接，验证新鲜温度后进入位置保持。
- 冷却记录保存在 `runs_real/.safety/plug_in_charger.json`，重启进程不能跳过剩余冷却。卸载修订时间计入冷却。失能后反馈可能不更新，显示“旧值”，不以旧值许可下一轮。
- 已过热或反馈故障时禁止自动带故障回零；程序锁止任务，要求操作员支撑两臂、接住夹持物后确认失能，避免非零位自动卸载导致坠落。紧急情况仍以现场关闭电源为先。
- 验证：原有离线回归124/124通过；新增 `python -m unittest physrsi_real.test_safety -v` 共16项，覆盖真实主线程信号打断空闲等待、温度故障、时间累计、跨进程冷却、回零卸载先于修订、失能调用顺序及失败锁止。SDK检查只读取类信息或对替身调用未绑定方法，未实例化真实机械臂、未发 CAN 命令、未调用模型。
- 硬件验收未执行：需现场核对温度通道、SDK失能后的实际卸载、新鲜反馈与冷却表现。软件阈值为用户指定，不代表厂商额定值。命令与日志说明见 `docs/COMMANDS.md`。

commit: 无

## 2026-11-04 温度显示移到独立终端

- 按用户要求，任务进程不再每秒打印温度；后台采样、日志和过热保护继续执行。真实安全中止仍提示操作员处理。
- 新增 `scripts/watch_motor_temperature.py`：仅用标准库读取任务进程原子发布的 `runs_real/.safety/plug_in_charger-temperature.json`，显示两臂六关节和夹爪的控制器/转子温度、反馈年龄、预警/保护状态；支持 `--fake`、`--file`、`--interval`、`--once`。不导入 SDK、不连接 CAN，退出不影响任务。任务结束、采样停止、反馈过期均明确标记，避免把历史温度当成实时值。
- 快照写入失败不阻止温度保护；去掉已无用途的 `display_period_s` 配置。更新后的任务进程需重新启动才会发布快照并停止原温度刷屏。
- 验证：安全与显示测试23/23通过，包含主终端静默、独立快照及写入失败时过热检测仍有效；另用系统 `/usr/bin/python3` 对假数据跑 `--once` 检查显示，无 SDK/硬件连接。

commit: 无

## 2026-11-04 调整温度阈值

- 按用户要求，插头任务改为65°C预警、70°C终止任务；恢复阈值仍为45°C。
- 同步独立温度显示脚本的缺省阈值、文档和测试样例。任务从配置读取阈值，运行中的旧进程需重启才生效。
- 安全与显示测试23/23通过，未连接硬件。
