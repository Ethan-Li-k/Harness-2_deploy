# Robodojo

ARX X5 (2023 款) 双臂 + 三相机工位(Orbbec Gemini 335L 第三视角 + 2 × RealSense D405 腕部)。
**动手前先读 `CLAUDE.md`,里面的机械臂安全约束优先级最高。** 命令速查见 `docs/COMMANDS.md`,变更流水见 `docs/PROGRESS.md`。

## 每次开机该做什么

按顺序做,前一步没过不要往下走。

**第 2、3 步已封装成脚本,开机后直接运行:**

```bash
bash scripts/boot.sh            # 缺 CAN 时会调用 sudo 并要密码; 最后打印汇总
bash scripts/boot.sh --no-cam   # 相机被别的进程占用时跳过相机
```

脚本不会让臂动。第 1 步(看实物)和第 4 步(上机)仍须人工。下面是脚本里每一步的手动写法,出问题时用来单步排查。

### 1. 先看一眼实物

- 两台臂都在**折叠零位**,基座固定牢靠,1.5 m 内无人、无易碎物,急停/电源开关在手边。
- 折叠时 J1 可以自由转动(曾实测 80°~96°)。**J1 没转回正前方就不要连接,也不要 `go_home`**,否则底座会在 1 s 内甩 90° 左右。需要时用手把 J1 转回。
- 给两台臂上电,USB 线(2 个 CAN 适配器、3 台相机)都插好。

### 2. 拉起 CAN(重启或重插适配器后每次都要做)

udev 软链是持久的,但 slcand 进程和 can 网卡**不是**,开机后需要手动拉起:

```bash
ls -l /dev/arxcan1 /dev/arxcan3       # 两个软链都应存在, 否则检查 USB 线
ip -br link | grep can                # 已经看到 can1 和 can3 就跳过下一行 (UNKNOWN 状态属正常)
sudo bash scripts/setup_arx_can.sh --up-only
```

左臂 = can1,右臂 = can3,按 USB2CAN 序列号固定,与插哪个口无关。

### 3. 自检(不会让臂动)

```bash
conda activate arx5
cd ref/repo/ARX5_beta && bash setup.sh --check && cd -    # SDK + can-utils + CAN 口, 应全部通过
python scripts/capture_cameras.py                         # 3 台相机在线 + 取图, 全部通过才以 0 退出
python scripts/test_arx_teleop_offline.py                 # 点动安全逻辑的离线测试
```

### 4. 需要时再上机(由人在现场执行)

```bash
python scripts/arx_readonly_check.py --port can1          # 只读检查, 连接前臂必须在零位
python scripts/arx_keyboard_teleop.py --port can1         # 键盘点动
python -m physrsi_real                                    # PhysRSI 真机评测, 参数见 docs/COMMANDS.md
python -m physrsi_real chain --system gpt-6-astra --task stack_blocks_by_language  # 选择任务
```

- 同一时间每个 CAN 口和每台相机只能被**一个进程**占用。
- 连接即使能电机并进入阻尼模式,不抵抗重力;**非零位连接会下沉**。
- 退出走 `x`(需在零位)或阻尼退出;出现异常声音、抖动、偏离预期,**第一动作是断电**。

## 常见问题

| 现象 | 处理 |
|---|---|
| `/dev/arxcan*` 不存在 | 适配器没插好或 udev 规则丢失, 重插后 `sudo bash scripts/setup_arx_can.sh` (不带 `--up-only`) |
| `ip link` 看不到 can1/can3 | 第 2 步没做 |
| `setup.sh --check` 报"SDK 跑不起来" | 没激活 `arx5` 环境 |
| 相机报 `cv2 has no attribute cvtColor` | opencv 双安装被单独卸载过, 见 `CLAUDE.md` 的 cv2 说明 |
| 右腕 D405 掉帧 | 先查 hub 和线缆;固件(5.12.14.100)偏旧但目前不需要升级 |

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/` | CAN 配置、只读检查、键盘点动及其离线测试、相机取图 |
| `physrsi_real/` | PhysRSI-Eval 真机版(配置在 `config.json`；默认吐司任务在 `task.json`，其它任务在 `tasks/`) |
| `docs/` | `plan/` 给 agent 的计划, `review/` 给 agent 的说明, `summary/` 给用户的总结 |
| `ref/repo/` | 第三方仓库(不入库): `ARX5_beta` SDK、`PhysRSI-Eval-code` |
| `data/` `runs_real/` `Log/` | 运行产物(不入库) |


## Common command

详见 [COMMANDS.md](docs/COMMANDS.md)

