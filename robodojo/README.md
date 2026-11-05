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
| 跟随 | 位置 1:1 | 位置 1:1、姿态 1:1;末端滤波 α=0.85(时间常数约 18 ms,匀速运动时只落后约 6 ms;上游 0.1 约 0.3 s 滞后);X5 的 IK 静止项权重 1→0.01(6 关节没有冗余,原值让末端偏离目标约 2 cm/rad) |
| 工作空间 | 按臂朝 base +x 设计 | 只是粗略的可达框:每臂基座前方 0.03~0.50 m、高 0.05~0.45 m、左右各 0.30 m(向内到两臂中线) |
| 安全检查 | 无 | 与 PhysRSI 真机规则一致,每条指令都检查:关节离限位 ≥ 5°;link2~link6 原点、指尖和两指边缘离桌面 ≥ 10 mm(基座系 z ≥ 0);两臂关键点间距 ≥ 0.10 m。新指令不通过时,那只臂保持上一条指令并重新锚定,另一只照常跟随;上一条指令也不通过,或臂离它超过超前上限,就停在实测位置。每次接管只停一次:停下后这只臂不再接受新指令,要长按手柄关闭再长按开启才恢复。停下后目标又不通过时,两臂都停在实测位置,不再发布任何指令,要关 ARM 再开。停止不要求运动,只有一个例外:关节读数超出 URDF 限位时目标回到限位上,最多 0.004 rad(`feedback_tolerance_rad`,超过就直接报错不发布)。没有新指令的拍(空闲、输入丢失、丢拍)也同样重新检查 |
| 遥操作步长 | 0.03 rad/拍 | 真机 0.05 rad/拍(30 Hz 下 1.5 rad/s,与 PhysRSI 每步 0.05 rad 相同);`real fast` 0.08(2.4 rad/s);模拟 0.12(3.6 rad/s)。指令最多超前实测关节 0.12 rad(`real fast` 0.16 rad,模拟不限),用来限制臂被挡住时的出力:2026-11-05 右臂 J1 被挡住时指令超前 0.22 rad,力矩到 27 Nm 上限,触发 SDK 堵转保护(臂锁进阻尼,要重启节点);0.12 rad 约 15 Nm;`real fast` 的 0.16 rad 加上保持余量 0.02 rad 约 22 Nm(低于上限约 18%,刚度只是按一次堵转估算的)。运动指令每拍不超过这个步长;只有停止时,目标才可能一拍跳过步长(可超过 0.1 rad),且只朝臂的实测位置收回。RESET/HOME 仍为 0.15 rad/s |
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

- 两臂停在 Robodojo 零位(J1 朝前);
- 1.5 m 内没有人、没有易碎物,急停 / 电源开关在手边;
- 没有其他进程占用 can1、can3 或相机。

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
   - 全部通过后输入 `yes`。节点连接两臂:电机不应答时逐个电机点名;两臂都在零位 3° 以内时打印
     `verified at HOME and holding position`,否则拒绝启动并列出偏差最大的关节。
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
   - 运行中如果硬件节点报某台臂 fault / offline(例如 SDK 堵转保护),EVA 立即让两臂停在原地
     (超出限位的故障臂保持上一条指令,不会被要求动作),之后不再给真机发任何指令:
     遥操作、RESET/HOME、回放、策略、回滚都会被拒绝,控制台显示原因。处理:托住故障臂,
     在终端 A 按 Ctrl+C 停节点(两臂进入阻尼,都要托住)或直接断电;排除原因后把两臂放回零位,
     重新 run_hardware.sh,再在 EVA 里关开 ARM。
   - 之后按"模拟"一节的第 4~5 步操作,任务选 `ArxX5_PlugCharger_PowerStrip_v1`(Plug the charger into the power strip.)。
   - 第一次上真机:只授权一只手,小幅、慢速移动;先确认方向正确,再扩大动作。
   - 跟随是 1:1 的,关节最快 1.5 rad/s:手动多快、多远,臂就动多快、多远(到限位为止)。
   - 超前上限同时把速度限制在 超前量 / 臂的滞后:默认 0.12 rad 在滞后 100 ms 时约 1.2 rad/s。默认速度运行正常后,如果还觉得跟不上,改用 `bash robodojo/start_stack.sh real fast`:步长 0.08 rad/拍(2.4 rad/s),超前上限 0.16 rad(滞后 100 ms 时约 1.6 rad/s,快约 1/3)。代价是臂被挡住时出力从约 17 Nm 升到约 22 Nm,所以 `real fast` 下更要注意别让臂顶住东西;万一还是触发了堵转保护,EVA 会让所有臂停住(见下文故障处理)。
   - 在零位附近臂是折叠的:手往前 15 cm,J2 要转约 1.5 rad(87°),0.5 s 内做完需要 7 rad/s,所以大臂一定跟不上快动作;往正下方基本到不了。伸出去以后同样的动作只需要约 2 rad/s。先慢慢把臂往前伸,再做快动作和精细动作。
   - 判断是什么在限制跟随:`tail -f robodojo/logs/eva.log | grep "Teleop follow"`,每秒一行。`step_capped` 多:关节步长上限在限制,可以换 `real fast`。`lead_capped` 多或 `max_lead` 接近上限:真臂本身跟不上指令,先别再提速,查 SDK 滞后或负载。`max_tick` 超过 33 ms:本机算力不够。
5. 结束:
   - EVA 里先关 ARM,点 RESET / HOME,等两臂回到零位;
   - 终端 A 按 Ctrl+C(节点让臂进入阻尼后断开);
   - 最后 `bash robodojo/stop_stack.sh`。
6. 出现异常声音、抖动或偏离预期时,**第一动作是断电**。

尚未在真机上验证的内容:

- 方向映射的实际手感;
- 1:1 跟随、0.05 rad/拍下真臂的实际跟随效果和 SDK 的跟踪滞后(`Teleop follow` 日志可以直接看到;`lead_capped` 多说明速度被 0.12 rad 的超前上限限制);
- 臂被挡住时的实际出力(关节最多被多要求 0.12 rad,按 J1 约 120 Nm/rad 估算约 15 Nm,是从一次堵转日志估的,急停仍要在手边);
- 真机编码器噪声的大小。保持上一条指令时允许比实测深 3 mm,离线模拟在噪声 2 mrad 下不会误停,4 mrad 下 `real fast` 约每分钟误停 1 次;日志里频繁出现 `stopped where it is` 就说明噪声更大;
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
- stage_id / success / giver:COLLECT 页第 5 个面板"EPISODE 标注",每条 episode 保存后填写并点"保存标注 JSON",写到 `meta/annotations/episode_XXXXXX.json`(默认标最新保存的一条;先在队列里点选某条可改标那条;重复保存会覆盖)。

