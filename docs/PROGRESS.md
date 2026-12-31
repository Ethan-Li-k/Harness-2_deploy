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

**提交**（2026-12-31 改写作者后的 ID）：快照 `9e207a4`（arx-x5-teleop）、`07f201e`（Robodojo），subtree `b44dea7`、`2082e8b`，快照 `e2fe0b0`（exact_deploy）、`cfe735e`（pear-arx）、`90952d8`（pages / handover），文档与 submodule `7315d49`、`9e8e67d`。

## 2026-12-31 推送到 GitHub，作者改为 Ethan_Li_k，README 增加使用方法

**为什么改**
用户要求推送到 `Ethan-Li-k/Harness-2_deploy`，作者署名 Ethan_Li_k，并在 README 里说明使用方法。

**改了什么**
- 仓库本地 `user.name` / `user.email` 设为 Ethan_Li_k。合并时新建的 10 个提交，作者和提交者都改成 Ethan_Li_k。上游和原仓库的 156 个历史提交保持原作者和原哈希不变。
- README 新增第 0 节「使用方法」：克隆和 submodule、软链原路径、一次性安装（CAN、3 个 conda 环境、adb）、离线验证、开机流程、各用途的入口，以及注意事项。

**遇到的问题**
第一次用 `git filter-branch` 改写全部分支时，上游 EVA-CLIENT 里带 GPG 签名（GitHub 网页合并）的提交被去掉了签名，导致其后所有历史提交的哈希都变了。
解决办法：回退后用 `-- main --not 968229b 1f99efa` 把改写范围限制在本次新建的提交上，然后核对原仓库 HEAD 仍是 main 的祖先，并且 156 个哈希不变。

**以后如何避免**
改写作者时只改写自己的提交范围（`--not <上游 HEAD>`）。改写前先建备份分支，改写后核对上游 HEAD 仍是祖先。

## 2026-12-31 README 精简，新增设备型号与摆放

**为什么改**
用户反馈 README 废话多，不方便使用者阅读，并要求写明设备型号和摆放位置。

**改了什么**
- 新增第 1 节「设备与摆放」：设备清单（型号、序列号、位置、连接方式，包括 CAN 适配器序列号）、俯视坐标图，以及关键尺寸（底座间距、桌面高度、头部和腕部相机外参、指尖偏移、HOME、关节限位）。数据来自 `station.py`、`physrsi_real/config.json`、`setup_arx_can.sh` 和 v3.1 标定。
- 删除合并过程、验证结果、来源历史等说明（已记录在本文件中）。「未包含内容」压缩为一句话。

**以后如何避免**
README 只写使用者需要的内容：设备、摆放、安装、启动、目录。过程和历史写进 PROGRESS。
