# PROGRESS

## 2026-12-30 23:15 合并 ARX X5 遥操作与部署的全部仓库为 arx-x5-stack

**问题 / 为什么改**
ARX X5 工位的代码分散在 franka 上 7 个目录：`~/arx-x5-teleop`、`~/Robodojo`、`~/exact_deploy`、`~/pear-arx`、`~/robodojo_pages`、`~/robodojo_pages_srv`、`~/handover`。
其中只有前两个和 pear-arx 有 git，`arx-x5-teleop` 有 133 项、`Robodojo` 有 17 项未提交改动，代码和约 240 GB 数据、几十个备份混在一起，很难看清全貌，也很难迁移。

**改了什么**
- 新建 `~/arx-x5-stack`。`arx-x5-teleop`、`Robodojo` 用 `git subtree add` 导入，保留完整历史。两者的未提交改动先在本地 clone 里各做一个快照提交再导入，原仓库没有任何改动。
- `exact_deploy`、`pear-arx` 的部署部分、页面、交接文档按快照拷贝，每个来源单独一个提交。
- 排除了数据、试验记录、日志、录像、`*.bak*` / `backup_*`、SSH 私钥（`exact_deploy/keys`）、本机安全批准文件（`zs/safety.approved*`）、Python 环境，以及 PEAR 的非部署部分。
- 新增 `README.md`（架构、来源、排除项、路径依赖）、`docs/COMMANDS.md`、`CLAUDE.md`。根目录 `.gitmodules` 里放了 4 个外部仓库，包括 `physrsi_real` 依赖的 `Robodojo/ref/repo/{ARX5_beta,PhysRSI-Eval-code}`。
- 代码逻辑一行没改（按用户要求“不要影响原有 code”），所以脚本里仍是 `~/Robodojo`、`~/exact_deploy` 这类绝对路径。

**怎么验证的**
逐文件比对 2 270 个文件，与原目录全部一致。全部历史和文件的密钥扫描没有命中。`verify.sh` 结果为 842 passed，`test_safety` 18/18 通过，`test_offline` 123/124（失败项是右腕换相机后没更新的旧测试，原目录里也一样）。详见 README 第 6 节。

**以后如何避免**
- 新代码直接提交到本仓库，不再在 home 下新开无 git 的目录。备份交给 git 历史，不要再留 `*.bak_*` 和 `backup_t0xx_*`。
- 数据和代码分开存放：本仓库只放代码，数据仍在原位置的 `data/`、`runs/`。
- 密钥和本机批准文件永远不进版本库。

**提交**：快照 `558002c`（arx-x5-teleop）、`723c081`（Robodojo），subtree `6ebd516`、`202743e`，快照 `e18b0bb`（exact_deploy）、`2822613`（pear-arx）、`1ad5513`（pages / handover），文档与 submodule `6cf2bbb`。本条记录与 README 计数修正为本提交之后的下一个提交。
