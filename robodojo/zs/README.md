# zs：零样本真机框架（T037）

方案：`C:\Users\galbot\Desktop\robodojo\真机部署测试方案_T1-T4_20261115.md`。现有框架（`pipeline/`、`insertkey/` 及其依赖脚本）一个文件都没改，也不 import；需要的代码复制进来，来源见各文件开头。

## 人怎么用
| 操作 | 命令 | 动臂 |
|---|---|---|
| 批准安全范围（第一次、以及每次修改后） | `bash robodojo/zs/approve_safety.sh` | 否 |
| 只读预检 | `bash robodojo/zs/go.sh --preflight` | 否 |
| 看队列 | `bash robodojo/zs/go.sh --list` | 否 |
| 运行下一张试验卡 | `bash robodojo/zs/go.sh`（显示卡 → 按 y → 执行 → 判结果） | 看卡 |

运行中：空格 = 暂停（两臂保持），q = 结束（两臂保持），物理急停随时可用。

## 文件
| 文件 | 内容 |
|---|---|
| `safety.yaml` | 安全范围，只有人能改；`safety.approved` 由 approve 写入，md5 不一致就不能动臂 |
| `safety.py` | 闸门：限位余量、速度、领先量、夹爪裁剪；桌面 / 两臂间隙 / 指尖工作区（EVA 工位间隙逻辑：不允许比实测更差）；观测过期、故障、NaN |
| `world.py` | 唯一能发指令的地方：每条 30 Hz 指令 → 按键 → 闸门 → 记录；仿真步、关节直线、回零 |
| `link.py` / `fake.py` | 硬件节点连接（复制自 student_rollout）/ 假机器人（离线测试） |
| `fk.py` | 工位系 FK / IK（复制自 handover_guard.ArmFK，零偏 v3.1 直接加在链上），启动时与 EVA FK 比对 < 1 mm |
| `camadapt.py`、`sim_cameras.json` | T1：真机图像 → 官方仿真相机模型（光心不变、仿真朝向和内参） |
| `cards.py`、`queue/` | 试验卡（Agent 写）和队列状态 |
| `recorder.py`、`trials/` | 每局记录 |
| `runner.py` | 各 kind 的执行：check、gate_selftest、home（任务卡逐步加入） |
| `go.py` / `go.sh` | 人的入口 |
| `analyze.py` | sh2 上出 REPORT.md / BOARD.md |
| `sync.sh` | 记录同步到 sh2（只拷贝） |
