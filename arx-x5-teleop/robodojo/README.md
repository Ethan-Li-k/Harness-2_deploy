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
| 真机启动动作 | 固定 5 s 移到全 0;reset 脚本做 J2 试探 | 先查故障和限位(超限位读数容差 3°:拒绝、不发任何位置指令,人工处理);然后原地保持,距 HOME > 3° 的臂**自动慢速回零**(峰值 0.15 rad/s,≥ 3 s;路径只查桌面高度和两臂间距,不查物体)。路径不通过、关节受阻(落后指令 > 0.1 rad)、SDK 故障或回零后仍差 > 3°:日志 `MANUAL INTERVENTION`,两臂继续原地保持,直到人托住臂后按 Ctrl+C |
| VR→基座映射 | 两臂共用 | 每臂按 `base_yaw ±90°` 单独旋转:手往前推,两臂都朝工位正前方 |
| 跟随 | 位置 1:1 | 位置 1:1、姿态 1:1;末端滤波 α=0.85(时间常数约 18 ms,匀速运动时只落后约 6 ms;上游 0.1 约 0.3 s 滞后);X5 的 IK 静止项权重 1→0.01(6 关节没有冗余,原值让末端偏离目标约 2 cm/rad) |
| 工作空间 | 按臂朝 base +x 设计 | 只是粗略的可达框:每臂基座前方 0.03~0.50 m、高 0.05~0.45 m、左右各 0.30 m(向内到两臂中线) |
| 安全检查 | 无 | 2026-11-06 起以跟随优先(交接任务):每条指令检查关节离限位 ≥ 5°(CLAUDE.md)和 link2~link6 原点、指尖、两指边缘离桌面 ≥ 10 mm(基座系 z ≥ 0,CLAUDE.md);两臂间距按部位检查(2026-11-06):**夹爪对夹爪**(指尖、两指边缘)不限,方便交接;只要一方是 link2~link6 原点(肘、小臂、腕),两臂之间保持 ≥ 0.08 m(估计值,首次交接时核对)。已在距离内的臂只要不更近就能动,往外退一定放行(修复了 00:12 两臂 9.6 cm 互相挡住一分多钟的死锁:被挡住的臂停在离指令差几 mrad 处,这段偏差被算到另一只臂头上)。启动自动回零的路径对所有点对仍按 0.10 m 检查。新指令不通过时那只臂保持上一条指令,另一只照常跟随;停在实测位置的臂静止 0.5 s 后自动恢复。IK 误差容许 8 cm / 0.5 rad。手柄工作盒左右 ±0.45 m,link6 可越过两基座中线 0.15 m |
| 遥操作步长 | 0.03 rad/拍 | 真机默认就是最快:0.10 rad/拍(30 Hz 下 3 rad/s,CLAUDE.md 单步上限),指令超前上限 J1~J3 0.16 rad、腕部 J4~J6 0.30 rad;`real slow` 只用于降速(0.05 rad/拍,0.12 / 0.24 rad)。模拟 0.12 rad/拍、不限超前。超前上限限制臂被挡住时的出力(J1 0.16 + 0.02 rad 约 22 Nm,低于 27 Nm 堵转上限);任何关节被挡住 0.25 s,节点把指令收回到只超前 0.05 rad。RESET/HOME 仍为 0.15 rad/s |
| 硬件节点频率 | 100 Hz | 30 Hz(与 EVA 一致,每条指令插值 1/30 s) |
| 相机 | 3 × D405,640x480,手调曝光 | Orbbec 335L(cam_high)+ 腕部 RealSense:左 D435 `261922074923`、右 D435i `243522074886`(2026-11-05 起,均正装不旋转);按 848x480 取流再缩放到 640x480,自动曝光 |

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
3. 运行 `bash robodojo/connect_pico.sh`。token 会自动从 `robodojo/run/vr_token` 读取,每次启动都换新;上次启动留下的页面标签只会被拒绝(401),不会抢占连接。
4. 头显浏览器打开页面后,**面朝工位正前方(烤面包机方向)** 点 ENTER MR。
5. 在 EVA 里依次操作:COLLECT → 选 `FAKE_X5_INPUT_CHECK` → 开 ARM → 长按对应一侧的 Grip 约 1 s 授权 → 慢慢移动手柄,扳机控制夹爪。B 键切换 ARM。
6. 复位:先关 ARM,再点 RESET / HOME(或按左手 X)。两臂回到 Robodojo 零位(J1 ±90°),夹爪保持当前开合。
7. 结束:`bash robodojo/stop_stack.sh`,然后 `adb reverse --remove tcp:43876`。

模拟配置继承真机配置:HOME、映射、工作空间、安全检查和 5° 关节余量与真机一致;
只有关节步长(0.12)、不限超前量和 IK 误差容许值(8 cm / 0.5 rad)是模拟专用的放宽值,所以模拟里的大臂比真机快。

3D 视图的延迟:本机 GPU 驱动不可用,Firefox 用 llvmpipe 在 CPU 上渲染。页面检测到软件渲染后,
会关掉抗锯齿、按 1 倍像素渲染、最多 30 帧/秒,且只在画面变化时重绘;位姿每 33 ms 取一次,
平滑时间常数 30 ms。通过远程桌面(如 ToDesk)看画面,还会再叠加远程桌面自己的延迟。
判断真机跟随延迟时,请直接看实物臂。

## 真机(只能由人在现场执行)

前置条件(见 CLAUDE.md):

- 两臂折叠在 Robodojo 零位附近(J1 朝前);不在零位的臂启动时会自动慢速回零(各关节同时动,峰值 0.15 rad/s,至少 3 s),
  只检查桌面高度和两臂间距,**不检查桌上物体**,所以先清空回零路径;关节超出限位的臂不会自动动,要人工处理;
- 1.5 m 内没有人、没有易碎物,急停 / 电源开关在手边;
- 没有其他进程占用 can1、can3 或相机。

### 一键启动 / 停止(2026-11-06)

先把两臂大致放回零位、清空周围 1.5 m,急停在手边。不需要再输入 yes:

```bash
bash ~/Robodojo/scripts/boot.sh      # CAN(开机后一次)
cd ~/arx-x5-teleop
bash robodojo/start_real.sh          # 自检 → 硬件节点(自动回零)→ WebXR + EVA → 打开 EVA 控制台 → 连接 PICO
bash robodojo/stop_real.sh           # 停止:先在 EVA 里 HOME;不在零位会拒绝(--force 跳过,先托住两臂)
```

- 顺序固定为先后端、再前端:硬件节点确认零位且相机、观测都正常后才启动 WebXR + EVA;EVA 通过检查后才自动用 Firefox 打开控制台(新标签页;`OPEN_CONSOLE=0` 关闭),最后打开头显页面。不要提前手动打开控制台。
- 中途某一步失败,修好后再运行一次 `start_real.sh` 即可:已在运行的硬件节点和服务会被复用,不会重新连接机械臂。

- `start_real.sh slow`:降速版。环境变量 `GRIP_MODE=hold|toggle`(默认 hold)、`PICO_SERIAL=…`。
- 握把(GRIP_MODE):`hold` = 按住握把跟随、松开立即停(随时松开重握即可重新对齐手和夹爪);`toggle` = 旧的长按 1 s 开/关。
- 中途 Ctrl+C 只停止脚本,硬件节点继续保持两臂。出现 MANUAL INTERVENTION 或超时,节点继续保持:先托住两臂,再 `stop_real.sh --force`。任何异常先断电。
- ARM 开着时,EVA 控制台不允许切换模式或页签(之前刷新网页会把遥操作切掉),先关 ARM。

### 连接诊断 / 断电恢复(2026-11-06)

随时可运行(只读,不使能机械臂、不发 CAN):`cd ~/arx-x5-teleop && bash robodojo/check_hw.sh`。
检查其他控制程序、can1/can3(适配器、slcand 是否挂在当前设备上、网卡 UP、总线空闲)、三台相机、
硬件节点(在运行就看状态;没运行就看上次运行是否掉电 / 相机断开)、WebXR/EVA、PICO。每项失败都给处理命令。

机械臂掉电的表现:状态里电机故障码 **0x4(电压过低)**,SDK 锁定阻尼、不会自动恢复;USB-CAN 适配器常随之
重新枚举,下次启动时自检报 "slcand ... 挂在已失效的设备上"。恢复顺序:
1. 托住两臂;节点还在跑就 `cd ~/arx-x5-teleop && bash robodojo/stop_real.sh --force`
2. 检查电源适配器、电源线、急停,恢复供电
3. 按诊断提示 `sudo kill <旧 slcand>`,再 `sudo bash ~/Robodojo/scripts/setup_arx_can.sh --up-only`
4. `bash robodojo/check_hw.sh` 全部通过
5. `bash robodojo/start_real.sh`

### 跟随调参

全部在 `robodojo/configs/x5_vr.py` 的 `client=dict(...)` 开头("跟随调参"一段),改完重启 EVA 生效:

| 参数 | 默认 | 作用 |
|---|---|---|
| `position_scale` | 1.0 | 手移动 : 夹爪移动 |
| `rotation_scale` | 1.0 | 手转动 : 夹爪转动(<1 更平缓) |
| `rotation_mode` | roll_pitch_yaw | 手柄滚转只转 J6;手柄俯仰让夹爪指向同角度抬起/压低,主要由 J4 完成、J1~J3 配合保持 J6 原点;手柄偏航让夹爪指向同角度左右摆,主要由 J5 完成。`roll_pitch` = 不要偏航;`roll_only` = 只有滚转;`full` = 跟随完整旋转 |
| `roll_sign` | 1.0 | 滚转方向反了改成 -1.0 |
| `pitch_sign` / `pitch_scale` | 1.0 / 1.0 | 俯仰方向反了改成 -1.0;手俯仰 : 夹爪俯仰(0~2)。折叠零位附近 J2/J3 在下限,向上抬时 J6 原点会被带走约 3 cm,先把臂伸出来再抬 |
| `yaw_sign` / `yaw_scale` | 1.0 / 1.0 | 偏航方向反了改成 -1.0;手偏航 : 夹爪偏航(0~2)。偏航 0.4 rad 时 J5 约 26°、J1 约 3° 配合,J6 不动 |
| `pivot_offset_m` | [0.13, 0, 0] | 指尖为原点:位置跟随指尖,俯仰绕指尖(指尖在 J6 轴上,滚转仍只转 J6);[0,0,0] = J6 原点 |
| `yaw_pivot_offset_m` | [0, 0, 0] | 偏航的转动中心:J6 原点 = 主要靠 J5(0.4 rad 时 J5 24°、J1 3°,指尖像手一样跟着摆);[0.13,0,0] = 绕指尖(J5 37°、J1 16°) |
| `coupling_deadband_deg` / `roll_coupling` | 2 / 0.5 | 滚转串到俯仰/偏航的抑制:软死区 = 2° + 0.5×|滚转角|。滚转时 J5 还动就加大 roll_coupling |
| `hand_pivot_offset_m` | [0, 0, 0] | 手上作为位置输入的点(手柄坐标系),设成手腕可避免转手时手臂平移;按 eva.log 的 "VR ... moved N mm" 标定 |
| `heading.mode` | headset | 每次重新握住时以头显朝向为"前方";session = 旧行为(进入 MR 时的朝向) |
| `heading.offset_deg` | 0 | 前方方向人工微调(+ 向左) |
| `one_euro.min_cutoff_hz` | 1.5 | 静止/慢速时的平滑,越小越稳 |
| `one_euro.beta` | 10.0 | 快速运动时减小延迟,越大越跟手(滞后 0.3 m/s 时约 24 ms,原 38 ms) |
| `one_euro.rotation_*` | 1.5 / 2.0 | 旋转的同两项 |
| `safety.max_qpos_step` | 0.10 rad/拍 | 关节最大速度(CLAUDE.md 上限 0.10) |
| `safety.max_command_lead_rad` | 0.16 / 0.30 | 指令最多领先实测多少(限制受阻时的出力) |

eva.log 里的 `VR heading: ...` 记录每次对齐用的角度;`Teleop follow: step_capped / lead_capped` 是被限速的周期数。

### 版本回退

`~/arx-x5-teleop` 每个可用版本都有 git 标签:`git tag -l 'robodojo-*'` 查看,`git log --oneline` 看提交。
回到某个版本:先 `cd ~/arx-x5-teleop && bash robodojo/stop_real.sh`(先 HOME),再 `git checkout <标签>`;回到最新:`git checkout robodojo`。
未提交的改动先 `git stash` 保存。回退后第一次启动会重跑离线测试(约 2 分钟)。

### 分步启动(调试用)

1. `bash ~/Robodojo/scripts/boot.sh`,把 CAN 拉起来。
2. **第一次使用 eva-x5 环境前**,先用它跑一遍只读检查:
   `PYTHONNOUSERSITE=1 ~/anaconda3/envs/eva-x5/bin/python ~/Robodojo/scripts/arx_readonly_check.py --port can1`(can3 同样做一遍)。
   对照实物确认读数合理。
3. 终端 A:`bash robodojo/run_hardware.sh`。
   - 先自动自检(`robodojo/preflight.py hardware`,不加载 SDK、不在 CAN 上发送、不和电机通信;
     只写测试缓存 `robodojo/run/tests_passed.json` 和 pytest 临时文件):离线软件测试(代码、测试环境、
     PhysRSI 工位配置都没变就不重跑,否则约 1 分钟);can1 / can3 的适配器序列号与 MAP 一致、
     恰好一个 slcand 把这个适配器挂成这个网卡且晚于适配器枚举、网卡 UP、没有程序打开这两路(或 any)CAN 套接字、
     0.5 s 内总线无流量;没有 physrsi_real、点动、只读检查、其他硬件节点或加载了 ARX SDK 的进程;
     三台相机(Orbbec 335L、左腕 D435、右腕 D435i)按型号各一台且都在 USB 3 上。
     任何一项失败都会打印具体原因和处理办法,并且**不使能机械臂**。
   - 全部通过后直接连接两臂(不再需要输入 yes):电机不应答时逐个电机点名;任一关节超出限位时拒绝启动(不发位置指令)。
     不在零位 3° 以内的臂先原地保持,再自动慢速回零(日志 `ARX X5 auto HOME`,Ctrl+C 原地停住);
     到位后打印 `verified at HOME and holding position`。
   - 回零被拒或中途停止时打印 `MANUAL INTERVENTION: 原因`,两臂**继续原地保持**(不退出,因为退出会进入阻尼、臂会下沉):
     托住两臂 → 排除原因 → 按 Ctrl+C → 手动把臂放回零位附近 → 重新运行 run_hardware.sh。
     故障或关节超限位时不会发任何位置指令,节点直接退出,此时臂已在阻尼状态,要立即托住。
     这时运行 start_stack.sh 会提示"自动回零没有完成,需要人工处理"或"正在自动回零"。
4. 终端 B:`bash robodojo/start_stack.sh real`。
   - 启动前自检:恰好一个硬件节点在运行,日志里有这个进程(按 pid)的启动记录,已确认两臂在零位,
     最新状态里两臂都 online(有掉线就要求掉线之后又有新的正常状态)、三台相机 1 s 内有新画面、观测约 30 Hz;
     启动后确认 EVA 收到观测,并再查一遍硬件节点。失败(包括启动超时)就打印原因、停掉已启动的服务。
   - 然后 `bash robodojo/connect_pico.sh`:先检查 WebXR token(问节点的 `/auth`)和头显(adb 命令成功、确认 Awake),
     打开页面后等这次打开的页面连上(日志里出现新的 WebXR connected session)、两个手柄都被追踪且数据在更新,
     任何一步失败都会说明原因。会启动 adb server 并给头显发一个唤醒键。
   - 关节被挡住时硬件节点会先让步(2026-11-05 第二次堵转:右臂 J1 在指令超前 0.16 rad 时被挡,23.76 Nm、上限的 88% 就触发了 SDK 堵转锁):
     某关节的指令超前实测 ≥ 0.04 rad、但 0.25 s 内动了不到 0.03 rad,节点就把这个关节的指令改成只超前 0.05 rad
     (J1 约 7 Nm),直到它重新动起来;SDK 的堵转判定要 0.5 s,所以不会再锁死。`hardware.log` 里会出现
     `blocked joint (J1 lead ...)`:说明有东西顶着臂(桌面、线缆、物体或另一只臂),先看清楚再继续。
     插头插座这类要用力的动作,压入力也被限制在这个水平。
   - 过载卸力与温度保护(2026-11-06 01:28~01:30 事故:交接时右臂越过中线顶住左臂,VR 随后断流,
     SDK 继续朝最后目标出力,右臂 J1 约 11.5 A、左臂 J1 约 7.3 A,静止 70 s,右臂 J1 过热故障 0x1,
     SDK 转阻尼、右臂下沉。原来的让步只在收到新指令时运行,所以没起作用)。现在每次读状态都检查,
     不论有没有指令:
     - J1 电流 ≥ 5 A 且 1 s 内动了不到 0.03 rad:J1 指令改为当前角度(竖直轴无重力负载,几乎不出力、不下沉),
       之后不再允许往同一方向推,往反方向退开 0.03 rad 后解除。日志 `overload relief`。
     - 任一关节持续过载 3 s(J1 5 A,J2/J3 12 A;腕部电流没有历史数据,暂不按电流判断):
       状态报 `overload(...)`,EVA 按硬件故障停住所有臂;电流降下来后状态恢复,在 EVA 里关开 ARM 继续。
     - 超过 0.2 s 没有新指令时,节点自己对最后目标做堵转让步(腕部指令超前最多 0.30 rad,不再无限期顶着)。
     - 电机温度(SDK 缓存反馈,每秒一次,含夹爪电机,取控制器/转子较高者):≥ 65°C 日志预警,
       ≥ 70°C 或反馈缺失/过期/电机报错:该臂锁定为 `temperature_fault(...)`,不再接受新目标、原地保持(不进阻尼),
       EVA 停住所有臂,**重启节点才解除**。状态行 `temp_max=..C@Jn` 显示最热电机。
     阈值是按 hardware.log 估算的(J1 正常时从未是电流最大的关节;J2 重力负载实测最大 10.7 A),需上机核对。
   - 运行中如果硬件节点报某台臂 fault / offline(例如 SDK 堵转保护),EVA 立即让两臂停在原地
     (超出限位的故障臂保持上一条指令,不会被要求动作),之后不再给真机发任何指令:
     遥操作、RESET/HOME、回放、策略、回滚都会被拒绝,控制台显示原因。处理:托住故障臂,
     在终端 A 按 Ctrl+C 停节点(两臂进入阻尼,都要托住)或直接断电;排除原因后把两臂放回零位,
     重新 run_hardware.sh,再在 EVA 里关开 ARM。
   - 之后按"模拟"一节的第 4~5 步操作,任务选 `ArxX5_PlugCharger_PowerStrip_v1`(Plug the charger into the power strip.)。
   - 第一次上真机:只授权一只手,小幅、慢速移动;先确认方向正确,再扩大动作。
   - 跟随是 1:1 的,关节最快 3 rad/s:手动多快、多远,臂就动多快、多远(到限位为止)。
   - 超前上限同时把速度限制在 超前量 / 臂的滞后:J1~J3 0.16 rad 在滞后 100 ms 时约 1.6 rad/s。默认已是最快;需要降速时用 `bash robodojo/start_stack.sh real slow`。
   - 在零位附近臂是折叠的:手往前 15 cm,J2 要转约 1.5 rad(87°),0.5 s 内做完需要 7 rad/s,所以大臂一定跟不上快动作;往正下方基本到不了。伸出去以后同样的动作只需要约 2 rad/s。先慢慢把臂往前伸,再做快动作和精细动作。
   - 判断是什么在限制跟随:`tail -f robodojo/logs/eva.log | grep "Teleop follow"`,每秒一行。`step_capped` 多:关节步长上限(0.1 rad/拍,已是 CLAUDE.md 上限)在限制。`lead_capped` 多或 `max_lead` 接近上限:真臂本身跟不上指令,先别再提速,查 SDK 滞后或负载。`max_tick` 超过 33 ms:本机算力不够。
5. 结束:
   - EVA 里先关 ARM,点 RESET / HOME,等两臂回到零位;
   - 终端 A 按 Ctrl+C(节点让臂进入阻尼后断开);
   - 最后 `bash robodojo/stop_stack.sh`。
6. 出现异常声音、抖动或偏离预期时,**第一动作是断电**。

尚未在真机上验证的内容:

- 启动自动回零(各关节同时动,不是 CLAUDE.md 调试阶段的"一次一个关节");第一次请手扶急停,先从离零位不远的姿态试;
- 关节受阻让步(`blocked joint`)的实际效果;

- 方向映射的实际手感;
- 1:1 跟随、0.05 rad/拍下真臂的实际跟随效果和 SDK 的跟踪滞后(`Teleop follow` 日志可以直接看到;`lead_capped` 多说明速度被 0.12 rad 的超前上限限制);
- 臂被挡住时的实际出力(关节最多被多要求 0.12 rad,按 J1 约 120 Nm/rad 估算约 15 Nm,是从一次堵转日志估的,急停仍要在手边);
- 真机编码器噪声的大小。保持上一条指令时允许比实测深 3 mm,离线模拟在噪声 2 mrad 下不会误停,4 mrad 下 最快档(0.1 rad/拍) 约每分钟误停 1 次;日志里频繁出现 `stopped where it is` 就说明噪声更大;
- Orbbec / 腕部 RealSense(D435、D435i)在 eva-x5 环境里能否出图;
- SDK V2.1.3 在 eva-x5(pin 4.1.0 + numpy 2.4.6,与实验室 arx5 同为 numpy 2)里的实际运行。openpi-client 声明 numpy<2,但传输层用到的编解码与 numpy 版本无关,已验证 eva-x5 与 eva-teleop(numpy 1.26)互相解码一致。r4 的 N1 限制仍然有效:EVAL/RL 流程不得在真机上使用。

上游的 `examples/hardware/arx_x5/run_hardware.sh` 和 `reset_hardware.sh` 已改为直接拒绝运行。

## 采集数据(2026-11-05)

- 录制帧率 25 fps(`configs/02_collection/arx_x5_vr.py` 的 `storage.fps`;遥操作和硬件节点仍是 30 Hz,保存时对齐到 25 fps)。
- 夹爪标定:EVA 的 1.0 = 真机全开 = 仿真 0.044 m,0.0 = 全闭。端点是 SDK 夹爪位置(2023 款 0~5),默认 4.0 / 0.0,用环境变量改:
  1. `GRIPPER_OPEN_POS=5.0 bash robodojo/run_hardware.sh`(人在现场执行);
  2. 用 PICO 把夹爪完全张开,看 `hardware.log` 状态行里的 `gripper_sdk=...`,同时量指间开口是否和仿真 1.0 一致;
  3. 取刚好全开、不顶死的值,以后都用 `GRIPPER_OPEN_POS=<该值> bash robodojo/run_hardware.sh`(全闭同理用 `GRIPPER_CLOSE_POS`)。脚本只接受 0 ≤ 全闭 < 全开 ≤ 5。
- 每条 episode 除了 LeRobot 主表,还写 `meta/hardware/episode_XXXXXX.parquet`:每个硬件帧一行,`capture_time`(和主表的 `capture_time` 同一时钟)、`<臂>.joint_current`(6 个关节电流,A)、`<臂>.gripper_pos_sdk`(夹爪实测,SDK 单位)。某帧读失败就是空值,不会重复旧值。
- 关节速度:SDK 没有速度接口,转换时用关节位置差分计算,采集端不记录。
- 标注(2026-11-06 简化,不再填 giver):COLLECT 页第 5 个面板"EPISODE 标注"。每条保存后点一下 **✓ 成功 / ✗ 失败 / ⊘ 失效** 即写入 `meta/annotations/episode_XXXXXX.json`(失效 = 这条不能用,如摆放或录制失误)。stage_id 和"标签"(可选,逗号分隔)提前填好会保留到下一条,不填也行。JSON 字段:`episode_index`、`stage_id`、`outcome`(success/failure/invalid)、`success`(true/false,失效为 null)、可选 `labels`、`task`、`dataset`、`annotated_at`。默认标最新保存的一条;先在队列里点选某条可改标那条;重复点击会覆盖。
- 2026-11-06 修复录制截尾:VR 遥操作时原来每发一次动作才取一帧观测,积压滞后 16~22 s,按 A 时最后这段被丢掉(当天 episode 0/1/2 分别少了 16/22.5/18 s 结尾,无法恢复)。现在每拍取完已到达的观测,按 A 时先收齐到按下时刻再保存。
- 任务(2026-11-10):控制台 COLLECT 页可选 **插头**(`ArxX5_PlugCharger_PowerStrip_v1`)和 **insert key**(`ArxX5_InsertKey_v1`,提示词同 `physrsi_real/tasks/insert_key.json`)。有两个任务后,按 A 录制前必须先在控制台选任务,否则拒绝录制(每次重启 EVA 后都要重新选)。
- 录错任务的 episode 迁移:`~/anaconda3/envs/lerobot044/bin/python robodojo/move_episodes.py <源 raw> <目标 raw> --episodes 202- --task "<目标提示词>" [--apply]`。不加 `--apply` 只打印计划;目标数据集里从末尾接着编号,改写 episode_index/index/task_index、任务、标注,`migrated_from` 记录原编号;原文件和迁移前的 meta 移到 `robodojo/data/archive/<时间>_move_..`,不删除。EVA 运行时拒绝执行(录制器在内存里缓存编号;先 `bash robodojo/stop_stack.sh`,硬件节点不用停)。测试:`tests/teleop_client/test_move_episodes.py`。
- 交付(插头任务规范 v1,`lzk5090:/lizekai/RSIws/data/real/_spec/validate_plug_delivery.py`):`~/anaconda3/envs/lerobot044/bin/python robodojo/deliver_plug.py <raw 目录> <输出目录>`,只取标注为成功的 episode,J1 换到官方零位(左 -π/2、右 +π/2),夹爪 state 用实测值,输出 LeRobot v3.0;再用规范脚本校验(先数值,看图后加 `--visual-ok`)。录制结束前两臂要静止约 1 s(规范要求最后 10 帧静止)。
- 两个下游的统一导出(raw 只读不改,一套代码两个配置):`~/anaconda3/envs/lerobot044/bin/python robodojo/export_plug.py <raw 目录> <输出目录> --profile p1|p2 [--zero raw|sim] [--episodes ..] [--operator 名字] [--layouts 3=A,5=B] [--include-red]`。
  `p1` = 上面 deliver_plug.py 的交付(仿真零位、v3.0,与旧工具逐值一致);`p2` = EXACT 真机数据规格 v1(真机控制器零位、v2.1、eef xyzw、modality.json、README.md、success/quality/layout_id 等、首尾静止裁到 1 s,只导出成功且 quality green 的 episode)。
  导出后用 `~/Downloads/EXACT_realdata_spec/check_realdata.py <输出目录> --expect-task "Plug the charger into the power strip." --sheet sheet.jpg` 检查。测试:`tests/teleop_client/test_export_plug.py`。
- 真机遥操作 -> s13 学生训练格式(2026-11-10):`~/anaconda3/envs/lerobot044/bin/python robodojo/real_to_s13.py <raw 目录> <输出目录> [--stride 3] [--idle-keep 4] [--tail 50]`。
  按夹爪和指尖位置切出 S1 抓起 / S2 搬运 / S3 交接 / S45 对齐插入 / S6 回位(阶段码 0/1/2/3/5,与仿真一致),去掉遥操作停顿、3 帧取 1(11-10 试过 2/3/4,3 比 2 更接近仿真教师:S1–S3 每步关节变化中位数 0.015–0.017 rad,仿真 0.042–0.055),保留到 S3 结束后 50 帧;
  关节换到官方仿真零位(已用仿真运动学核对:末端与真机实测差 0.1 mm / 0.05°),图像按 plug_tools 的方式缩放到 224;状态里的夹爪值和仿真一样取上一步指令并限制在实测开口 ±0.2 内(11-10 修正,之前误用实测开口,`grip_measured` 另存实测值)。标注分数按阶段(抓取 /2、交接 /3、对齐插入 /5)分到 `full/`(抓取和交接满分)或 `partial/`。
  训练用 `train_student.py --data <输出>/full@3,<输出>/partial@3,...`。解码视频很占 CPU,硬件节点或 EVA 运行时拒绝执行(FORCE_LIVE=1 可强制)。测试:`tests/teleop_client/test_real_to_s13.py`。
- 仿真 S1–S3 学生上真机(2026-11-10,`robodojo/student_rollout.py`,**只能由操作员运行**;总控 `bash robodojo/student_test.sh up|check|dry|s1|s2|s3|home|down`,完整流程见 `robodojo/STUDENT_REAL_TEST.md`):
  学生服务在 lzk5090(`/lizekai/RSIws/experiments/plug-real-s13-20261110/deploy/run_student.sh <gpu> 26520`,s13s-1600,只监听 127.0.0.1),本机 `ssh -N -L 26520:127.0.0.1:26520 lzk5090` 转发。
  先停掉 EVA 客户端(它也往同一个 node 发指令),hardware node 保持运行、两臂在零位。`--dry-run` 只读观测、根本不建立发指令的连接,打印推理延迟和第一块动作会让指尖移动多少;
  真机运行默认 `--slow 3`(仿真每步 40 ms,真机按 120 ms 执行)、每次推理执行 5 步、`--stop-after S1|S2|S3`。
  输入和仿真工具一致:三路图 BGR→RGB、补边缩放到 224、关节换仿真零位、状态夹爪 = 上一步指令限制在实测开口 ±0.2 内。
  EVA 的策略模式只按官方限位裁剪,所以脚本自己做每条指令的检查:关节离限位 ≥ 5°、每关节 ≤ 0.6 rad/s、领先实测不超过遥操作的上限、遥操作同一套离桌和两臂间距检查(违例则该臂不发、暂停),每块指尖位移 ≤ 4.5 cm、转角 ≤ 0.33 rad(超出按比例缩小)。空格暂停(目标拉回实测位置),q 退出;结束后臂停在原处,重启 EVA 用 HOME 回零。
  记录在 `robodojo/data/student_rollout/<时间>/`。开环评估(不用机械臂):`student_openloop.py <raw> <out.json> --sim-kin <plug_vendor>`。测试:`tests/teleop_client/test_student_rollout.py`。
- 三份命名导出(原始数据只读不改):`bash robodojo/export_all.sh <raw 目录> <目标目录> [日期] [-- 额外参数]` 一次生成
  `plug_<日期>_p1_simzero_v30`(项目 1 规格 v1:仿真零位、v3.0)、`plug_<日期>_p2_rawzero_v21`(项目 2:真机控制器零位、v2.1)、
  `plug_<日期>_p2_simzero_v21`(项目 2 若部署端要 sim 零位)。每份有 `export_manifest.json`,带原始数据的 sha256 指纹;导出器拒绝写进 raw 目录,导出前后指纹不同会丢弃导出。
- 插入对准抖动诊断(rec-home-v2 配置,日志默认关闭):`bash robodojo/record_chain.sh [TAG] [slow]`(用预设时 `EVA_CONFIG=robodojo/configs/x5_vr_steady.py bash robodojo/record_chain.sh steady`)。
  它设好 `VR_POSE_LOG_DIR=robodojo/logs/chain/<时间>_<TAG>`、写 `meta.json`(git 版本、未提交差异哈希、实际使用的遥操作配置、时钟对应),再调用 `start_real.sh`。
  记录三层:`vr_raw_*`(PICO 原始帧,~85 Hz)、`vr_pose_*`(重定向:手→目标→实测 link6)、`arm_*`(IK 各阶段:ik→proj→cand→act→实测,含 hold 原因)。`t` 列是 `time.monotonic()`,与数据集 `capture_time` 同一时钟。
  事后 `python tools/vr_chain_report.py <日志目录>` 给出 PICO 噪声、重定向增益/反向/延迟、各阶段抖动阶梯、贴限位邻近关节抖动,并指出抖动在哪一级增长。
- 可选预设 `robodojo/configs/x5_vr_steady.py`(默认 x5_vr.py 不变):手臂层 `safety.command_smoothing`(关节空间 One Euro,min_cutoff 3 Hz、beta 3;离线在录制命令上抖动 -41%、约 +34 ms 延迟,见 `src/robots/smoothing.py`)、PICO 层 `client.swing_clamp_deg=150`(俯仰/偏航展开并限幅,避免摆过半圈后反向)。测试:`tests/teleop_client/test_steady_preset.py`、`test_vr_chain_report.py`、`test_vr_pose_log.py`。
- PICO 按键(2026-11-07 第二版):控制、回零、录制三件事分开。
  - 右手 B = **使能 / 失能**:失能时按 B 使能,握住握把即可遥操作;再按 B 失能,两臂停在原处保持。ARM 关着时按 B 会先开 ARM 并使能。B 不影响录制。
  - 左手 X = **回零**:只在失能状态下有效(使能时按 X 会被拒绝,提示先按 B),两臂平滑回零位;正在录制时回零过程录进当前这条,不打断录制。
  - 右手 A = **录制**,与使能、回零都无关:短按开始,再短按结束并保存;**长按约 1 s** = 取消(这条作废,不保存、删掉已写的部分)。ARM 关着时按 A 会先开 ARM(保持失能)再开始录制。
  - 一条完整数据:两臂在零位 → A 开始录制 → B 使能 → 握把遥操作完成任务 → B 失能 → X 回零 → 等两臂静止约 1 s → A 保存。数据从零位开始、回到零位结束,结尾静止,满足交付规范的首帧零位和尾帧静止检查。
  - 控制台 ARM 开关关掉仍会先保存正在录的这条再关 ARM。

