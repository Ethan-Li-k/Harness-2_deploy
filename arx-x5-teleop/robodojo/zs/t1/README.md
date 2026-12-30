# zs InsertKey T1（零样本）——总线 T040

## 两条命令
| 谁 | 命令 | 动臂 |
|---|---|---|
| 人或 Agent | `bash robodojo/zs/t1_up.sh`：拉起 / 核对仿真学生 26540 + T1 KPNet 26565 + 隧道，并自检（标定 md5、样例图检测） | 否 |
| 人（站在急停旁） | `bash robodojo/zs/t1_run.sh <布局> [stop_after]`：写一张 `insertkey_stages` 卡并用 go.sh 运行 | 是 |

第一次动臂前：`bash robodojo/zs/approve_safety.sh`（批准 safety.yaml），并按摆放页 http://<franka>:8095/placement/ 摆好钥匙和锁。
建议顺序：`t1_run.sh <布局> a2` → `a3` → `carry` → 全流程。

## 组成
| 部分 | 内容 |
|---|---|
| 学生 | 仿真 pi05：A2 `dagr1-w05-3k-s41`、A3 `edge0-6k`（lzk5090 26540，共用实例） |
| KPNet | `kp_t1.pt`：只用仿真里交接成功后的接收手腕部帧训练（8 点 = 仿真真值位姿 × CAD）。服务 lzk5090 `zs-ik-kp-20261115/`，tmux `real-zs-ik-kp-26565`。服务端把真机原图映射到官方仿真腕部相机（camadapt），左腕镜像，结果映回真机原图像素 |
| 流程 | `zs/ik/`（robodojo/insertkey 的复制，源 md5 见 `ik/SOURCES_MD5.txt`），配置 `zs/configs/t1_insertkey.yaml`：仿真 gstkc 路由、仿真预算、A2.5 关节直线、几何搬运、漏斗插入（per_frame） |
| 安全 | 每条 30 Hz 指令走 zs 闸门（safety.yaml）+ 记录；每阶段前人确认 y / h（归零）/ q；空格暂停、q 结束 |
| 记录 | `zs/trials/<时间>_insertkey_<卡号>/`（zs 记录）+ 其中 `ik/<时间>_ik/`（InsertKey 事件、RESULT.json、模型看到的帧） |
| T2 | 试验卡 `components.skills: <包>` 时，学生每块动作先过 skill 包的 `filter_student`，overrides 套在配置上 |

## 训练（sh2 `physrsi_real/zs/kp_t1/`）
`t1/kpt1.py`（训练）、`t1/launch.sh`（8 个对照）、`t1/summarize.py`（数据效率表）、`t1/make_sample.py`（自检用的合成样例图，不是真机照片）。
