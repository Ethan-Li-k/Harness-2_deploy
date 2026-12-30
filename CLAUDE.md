# arx-x5-stack 约束

## 机械臂安全（最高优先级）

- **Agent 不得执行任何可能让机械臂上电使能或运动的代码**。包括启动硬件节点、`start_real.sh`、各 rollout 的 `run`、`go.sh`、`--live` / `--official`，以及实例化 SDK 的 `SingleArm` / `BimanualArm`。这类命令只能写好后交给现场人员执行。
- 允许 Agent 做的：离线代码、离线测试（`robodojo/verify.sh`）、只读检查（`check_hw.sh`、`--preflight`、`--plan`、`dry`）、写代码和文档。
- 完整规则：[`Robodojo/CLAUDE.md`](Robodojo/CLAUDE.md)。真机注意事项：[`arx-x5-teleop/robodojo/ARX_X5_真机注意事项.md`](arx-x5-teleop/robodojo/ARX_X5_真机注意事项.md)。
- franka 工控机上不做数值计算（曾 OOM），计算放到 sh2。

## 仓库约定

- 先读 [`README.md`](README.md)（架构、来源、路径依赖）和 [`docs/PROGRESS.md`](docs/PROGRESS.md)。工位底层的历史问题见 `Robodojo/docs/PROGRESS.md`。
- 工位参数（HOME、零位修正、工作空间）只在 `arx-x5-teleop/src/robots/zoo/arx_x5/station.py` 和 `Robodojo/physrsi_real/config.json` 里定义，不要在别处另写一份。
- 零位修正 `q_true = q_encoder + dq` 只能加一次：EVA 用修正后的 URDF，zs 在 FK 链上加。
- 不要提交数据、日志、录像、`*.bak`、SSH 密钥和 `safety.approved*`（每台机器由人执行 `approve_safety.sh` 生成）。
