# 仿真 S1–S3 学生上真机测试流程(2026-11-10)

测试对象:仿真里训练的 pi05 学生 **s13s-1600**,做插头任务的前三段——S1 抓起充电器并抬高、S2 搬到交接位置、S3 交给另一只手。
S4–S6(对齐、插入、松手)依赖 KPNet 测偏差,KPNet 还没有真机标定,本次不测。

**会让机械臂运动的命令(`up`、`s1`、`s2`、`s3`、`run`、`home` 后在控制台点 HOME)只能由现场操作员执行。**

## 0. 涉及的脚本

| 脚本 | 作用 |
|---|---|
| `robodojo/student_test.sh` | 总控:起硬件节点、起学生服务、开隧道、检查、空跑、分阶段测试、回零、收尾 |
| `robodojo/student_rollout.py` | 实际执行:读 node 观测 → 发给学生 → 安全检查 → 下发关节指令;结束后沿原路退回 |
| lzk5090 `/lizekai/RSIws/experiments/plug-real-s13-20261110/deploy/run_student.sh` | 学生服务(GPU1,端口 26520,只监听本机,经 SSH 隧道访问) |
| `robodojo/student_openloop.py` | 离线开环评估(不用机械臂) |

所有命令都在 `~/arx-x5-teleop` 下执行。

## 1. 现场准备(每次开测前)

1. 基座 1.5 m 内清空人员和易碎物;急停和电源开关在手边。
2. 两臂折叠在零位附近(左 J1 ≈ +90°、右 J1 ≈ −90°),夹爪里没有东西。
3. 插排固定在平时的位置(左臂前方),**断开所有电源**。
4. 充电器平放在右臂前方、平时采集开始时的位置(学生在仿真里学的是"充电器和插排在中线两侧",由靠近充电器的那只手抓)。
5. 不要开 EVA 客户端(它和学生会同时往硬件节点发指令)。如果已经用 `start_real.sh` 起了整套,先运行 `bash robodojo/stop_stack.sh`,它只停 EVA/WebXR,硬件节点继续保持两臂。

## 2. 启动:`up`

```bash
cd ~/arx-x5-teleop
bash robodojo/student_test.sh up
```

它依次做:

1. **启动硬件节点**(和 `start_real.sh` 第 1 步相同,不启动 EVA/WebXR/PICO)。先跑自检,再连接两臂;不在零位的臂会自动慢速回零。等到出现 `硬件节点就绪:两臂在零位保持`。
2. **检查学生服务**(lzk5090 GPU1)。没在运行就启动,加载约 2–4 分钟。
3. **开 SSH 隧道** `127.0.0.1:26520 → lzk5090`(独立进程,pid 在 `robodojo/run/student_tunnel.pid`)。
4. **只读检查**,最后应打印:

```
node: joints L [ 90.   0.2 ...] R [-90.   0.3 ...] deg, grippers 1.00 / 1.00 (1 = open)
HOME error 0.5 deg (limit 5.0) | fault: none
cameras (frames/s): cam_high 30, cam_left_wrist 30, cam_right_wrist 30
EVA client running: False
OK
[student_test] 可以开始
```

任何一项不对都会写明原因和处理方法。硬件节点已经在运行时,`up` 不会重启它。

## 3. 空跑:`dry`(机械臂不动)

```bash
bash robodojo/student_test.sh dry
```

空跑只订阅观测,**不建立下发指令的连接**。它推理 5 次,每次打印一行:

```
[0] latency 250 ms | grippers cmd 1.00/0.98 | tip move after 5 steps L 0.3 cm, R 4.1 cm | after 50: L [...] R [ 0.12 -0.05 -0.06] m (x fwd, y left, z up)
```

需要看这几项:

- **latency**:应在 400 ms 以内。超过 1 s 时,检查网络和 lzk5090 的 GPU。
- **R tip move**:离充电器近的那只手(右手)应该有明显移动;**after 50** 的方向应该是朝前、朝下,朝向充电器。
- **L**:另一只手应基本不动(几毫米以内)。
- 不应出现 `clearance:`,即预测不会撞桌,也不会碰到另一只臂。

如果方向明显不对(比如右手往后或往上甩、左手大幅移动),**先不要真动**,把运行目录发给我。运行目录会打印在第一行。

## 4. 第一次真动:只做 S1(抓起并抬高)

人站在急停旁,手放在急停上:

```bash
bash robodojo/student_test.sh s1 --max-vel 0.4     # 第一次用更低的关节速度上限(默认 0.6 rad/s)
```

1. 脚本先做一次检查,然后提示安全确认。夹爪不是张开的时候,会先问 `open both grippers?`,按 `y`。
2. 出现 `start the student ...? y = go` 时按 `y`,开始运行。
3. 运行时每次推理打印一行(每行约 0.6 s 的动作):

```
[3] step 20 | 245 ms | grip cmd 1.00/0.10 meas 1.00/0.43 | milestones {} | scaled [1.   0.62] | ['right_arm lead']
```

   - `grip cmd`、`meas`:左/右夹爪的指令值和实测开口(1 = 张开;真机夹住充电器时约 0.42)。
   - `scaled`:这一块动作超过了 4.5 cm 或 0.33 rad,已按比例缩小。
   - `['... speed' / '... lead' / '... margin']`:速度上限、跟随上限、关节限位余量起了作用。
   - `milestones {'S1': 35}`:S1 在第 35 步完成。
4. **随时按空格暂停**,目标会拉回到实测位置,臂原地保持。暂停后按 `c` 继续,按 `q` 结束。
   **出现异常声音、抖动、明显要撞时,第一动作是拍急停或断电。**
5. 正常结束时显示 `run ended: reached S1`。其它结束原因:
   - `max_steps`:到了 280 步上限;
   - `drop`:抓住之后又松开掉了;
   - `operator_quit`:你按了 q;
   - `hardware_fault`:硬件节点报故障。
6. 按 `g`(成功)、`f`(失败)或 `s`(跳过)给出判定。
7. **退回起始姿态**:**先用手托住或取下夹爪里的充电器**,再按 `o`。两个夹爪会先张开,然后沿刚才走过的路径反向、以 0.3 rad/s 慢慢回到起始零位。过程中可以按空格暂停。
   按 `s` 则臂停在原处;之后取下充电器,运行 `bash robodojo/student_test.sh back`,它会沿上一次运行的路径退回(见第 7 节)。
8. 把充电器放回原位,再进行下一次。

**判定参考:**
- **成功**:右手(或左手)夹住充电器,抬高至少 3 cm 并保持;
- **部分成功**:伸到充电器附近,但没夹住或夹偏;
- **失败**:方向不对、碰到插排或桌面、触发了检查暂停。

建议 S1 先做 3–5 次。前一两次正常后,可以去掉 `--max-vel 0.4`,改用默认的 0.6。

## 5. S2(搬到交接位置)和 S3(交接)

S1 能稳定成功后再做:

```bash
bash robodojo/student_test.sh s2
bash robodojo/student_test.sh s3
```

- S2 完成的判定:持物手还夹着,并且停稳(每步移动小于 3 mm,连续 5 步),或者另一只手开始移动超过 2 cm。
- S3 完成的判定:接物手夹住、给物手张开(开口大于 0.9),两个指尖相距 10 cm 以上,连续 10 步。
- S3 时两只手会靠近交接。间距检查允许夹爪之间靠近,但手腕、小臂等连杆之间仍要保持 8 cm。**手放在接物手下方,准备接住掉落的充电器。**
- 结束后同样先取下充电器。**S3 之后按 `d`(直线回零),不要按 `o`**:原路退回要把交接时几十秒的来回微调倒放一遍,两只夹爪一直只隔 4–5 cm(夹爪之间不做间距检查),而且这时夹爪是张开的。`d` 会先离线检查从当前姿态直线回零的整条路径(先左臂再右臂、先右臂再左臂、两臂同时,三种方案),只选两臂间距只增不减、也不比现在更低的方案,然后一只臂一只臂地走,每条指令仍做间距检查。

## 5b. 实时分块(RTC,2026-11-10)

默认模式(同步):每次推理时两臂停住约 0.25 s,然后执行 5 步。RTC 模式下两臂一直在动:执行当前块的同时计算下一块;下一块的前 d 步(推理期间会执行的步数,按最近延迟估计)由服务端引导,跟上一块保持一致(Black et al. 2025 的 ΠGDM 引导,β = 20),切换后的 3 步再从旧块线性过渡到新块。

```bash
bash robodojo/student_test.sh rtc-up                       # lzk5090 GPU1 端口 26521 的 RTC 服务 + 隧道(不动臂)
bash robodojo/student_test.sh rtc S3 --anchor command      # 动臂
bash robodojo/student_test.sh rtc-stop                     # 测完关掉
```

每行输出多了 `d 3 ran 3`:预计 / 实际在推理期间执行的步数。安全检查和夹爪锁定与同步模式相同;暂停、间距暂停、掉落后会丢弃正在计算的块,用同步推理重新开始。
离线(212307 的 37 次真实切换):切换处的跳变从 0.066 rad 降到 0.040 rad;服务端推理 66 → 95 ms。

## 6. 可调参数(加在 `s1/s2/s3` 后面)

| 参数 | 默认 | 含义 |
|---|---|---|
| `--slow` | 3 | 真机每步时长 = 仿真 40 ms × 这个值。数值越大越慢 |
| `--max-vel` | 0.6 | 每个关节相邻两条指令之间的速度上限(rad/s) |
| `--block-tip-m` / `--block-rot-rad` | 0.045 / 0.33 | 每次推理执行的 5 步里,指尖位移和转角的上限(和仿真 harness 一样) |
| `--max-steps` | 280 | 仿真步数上限(75 + 75 + 130) |
| `--margin-deg` | 5 | 关节离官方限位的余量 |
| `--return-vel` | 0.3 | 退回时的关节速度(rad/s) |
| `--anchor` | measured | 学生的动作增量加在哪个关节值上:`measured` 实测;`command` 上一条指令(该臂离指令 3° 以内时),抵消真机重力下沉逐块累积(2026-11-10 S3 交接下沉问题) |
| `--rtc-beta` / `--rtc-blend` | 20 / 3 | RTC 引导强度上限 / 切换后的过渡步数 |
| 夹爪锁定(默认开) | | 两臂夹爪指令变成 0/1:学生要求 < 0.5 立即闭合;要求 > 0.8 连续 3 步(`--grip-open-confirm`)才张开;闭合后至少保持 15 步(`--grip-min-closed`),张开后至少 5 步。`--no-grip-lock` 关闭 |
| 交接互锁(默认开) | | 两指尖距离 < 15 cm(`--handover-zone-m`)时,夹着充电器的手只有在另一只手确实夹住后才能张开:另一只手已锁定闭合 ≥ 8 步,且连续两次推理时实测开口都在 0.3–0.6(`--hold-band`,真机充电器约 0.42;抓空时会闭合到 0.05 左右)。`--no-release-interlock` 关闭 |

示例:`bash robodojo/student_test.sh run S1 --slow 4 --max-vel 0.4`

## 7. 异常处理

| 情况 | 处理 |
|---|---|
| 运行中出现 `clearance: ... Paused.` | 某只臂的下一条指令会让关键点低于桌面 +1 cm,或让两臂连杆距离小于 8 cm。这条指令没有下发,臂已保持在原处。按 `q` 结束,再按 `o` 退回 |
| 结束时选了 `s`,臂停在半空 | `bash robodojo/student_test.sh back`:读取最近一次真动运行保存的指令,先张开夹爪再沿原路退回零位(要求两臂还在那次结束的位置附近 5° 内;指定目录:`back robodojo/data/student_rollout/<时间>`) |
| 交接后两臂靠得很近,或原路退回看起来在往一起凑 | 按空格、`q` 停下,然后 `bash robodojo/student_test.sh direct-home`:打印选中的方案和沿途的最小连杆间距、夹爪间距、最低点,按 `o` 执行。没有满足条件的方案时它不动 |
| 退回途中被检查拦下,或 `back` / `direct-home` 拒绝 | `bash robodojo/student_test.sh home` 启动 EVA,在 http://127.0.0.1:8080/ 的控制台点 HOME;回零后运行 `bash robodojo/student_test.sh unhome` 停掉 EVA |
| `hardware_fault`(例如堵转锁定) | 臂处于 SDK 保护状态。先托住两臂,再按硬件节点日志的提示处理。通常要重启硬件节点:`bash robodojo/stop_real.sh --force`,然后 `bash robodojo/student_test.sh up` |
| 学生服务连不上 / 隧道断了 | `bash robodojo/student_test.sh up`,只会补起缺少的部分 |
| 推理一次超过 1 s | 查看 lzk5090:`ssh lzk5090 nvidia-smi`;服务日志在 `deploy/logs/student-26520.log` |
| 任何异常声音、抖动、偏离预期 | **先断电**,不要先改代码 |

## 8. 收尾

```bash
bash robodojo/student_test.sh down          # 关隧道,两臂在零位时停硬件节点(stop_real.sh)
bash robodojo/student_test.sh server-stop   # 不再测试时停掉 lzk5090 的学生服务,释放 GPU1
```

## 9. 记录和回传

每次运行生成 `robodojo/data/student_rollout/<时间>/`:

- `events.jsonl`:参数、每块的推理延迟、缩放比例、触发的检查、阶段进度、结束原因、你的判定、退回结果;
- `blocks/NNNN.npz`:学生输入(三路 224 图像、状态)、预测的 50 步、实际下发的指令、实测关节;
- `blocks/NNNN_cam_*.jpg`:每次推理时的三路原图。

测完把这些目录的路径告诉我(或者 `rsync` 到 lzk5090),我来统计成功率、分析失败,并确定后训练要补哪些真机数据。

## 10. 安全层做了什么(供核对)

EVA 的策略模式只把指令裁剪到官方关节限位,所以 `student_rollout.py` 自己对每条 30 Hz 指令做下面这些检查:

1. 关节离官方限位至少 5°。已经在余量带内的关节(零位的 J2/J3)只允许保持或往外移动。
2. 每个关节相邻两条指令的变化不超过 `--max-vel`/30。
3. 指令领先实测不超过遥操作的上限:J1–J3 0.16 rad,J4–J6 0.30 rad。
4. 用和遥操作相同的工位间距检查(`robodojo/configs/x5_vr.py`):所有关键点不低于桌面 +1 cm,两臂连杆之间至少 8 cm;检查的是从实测位置到指令的整段路径。违例的指令不下发,并暂停。
5. 每次推理的 5 步动作,指尖位移不超过 4.5 cm、转角不超过 0.33 rad,超出就按比例缩小。
6. 硬件节点报告故障时立即停止。检测到 EVA 客户端在运行时,拒绝下发任何指令。

离线测试:`tests/teleop_client/test_student_rollout.py`,用假 node、假学生,覆盖抓起、间距暂停、退出和退回。
