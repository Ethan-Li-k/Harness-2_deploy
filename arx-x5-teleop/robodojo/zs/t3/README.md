# zs T3（总线 T041）：仿真学生 + 用真机遥操帧补训的 KPNet

T3 = 仿真 pi05 学生（同 T1，零样本）+ KPNet（T1 的仿真帧 + 少量真机遥操帧）。执行层、闸门、路由与 T1 完全相同，只换 KPNet，便于对比。

## InsertKey
| 谁 | 命令 | 动臂 |
|---|---|---|
| 人或 Agent | `bash robodojo/zs/t3_up.sh`：仿真学生 26540（共用）+ T3 KPNet 26566（lzk5090 tmux `real-zs-ik-kp-26566`）+ 隧道 + 自检；`status` / `down` | 否 |
| 人（急停旁） | `bash robodojo/zs/t3_run.sh <布局> [stop_after]`：写一张 tier T3 的 `insertkey_stages` 卡（`params.config: t3_insertkey.yaml`）并用 go.sh 运行 | 是 |

- `configs/t3_insertkey.yaml` = `t1_insertkey.yaml` 的副本，只改 KPNet 端口 26566、`expect: kp_t3_ik.pt`（`t3/make_t3_cards.py` 生成）。
- 权重：lzk5090 `/lizekai/RSIws/experiments/zs-t3-20261115/models/kp_t3_ik.pt`；服务代码复用 T040 的 `zs-ik-kp-20261115/code/kp_server_t1.py`（t3_up.sh 调 t1_up.sh，换端口和权重）。
- 信息预算写在 `t3/BUDGET_insertkey.txt`，t3_run.sh 自动填进卡片。

## PlugCharger（框架已就绪，等插头遥操数据）
| 谁 | 命令 | 动臂 |
|---|---|---|
| 人或 Agent | `bash robodojo/zs/plug_t3_up.sh`：plug_up.sh（T039）+ T3 插头 KPNet 26567（tmux `real-zs-kp-26567`） | 否（plug_up.sh 会问是否起硬件节点） |
| 人（急停旁） | `bash robodojo/zs/plug_t3.sh [卡号]`：下一张 / 指定的 T3 插头卡 | 是 |

- 卡 310–329、340–346 = T1 协议卡 110–129、140–146 的同布局副本（tier T3、kp_url 26567）。
- 权重 `zs-t3-20261115/models/kp_t3_plug.pt` 还没有：插头遥操数据采到后，按 sh2 `physrsi_real/zs/t3/` 的流程（自动标签 → 训练）产出。

## 训练侧（sh2 `/mnt/home/lizekai/physrsi_real/zs/t3/`）
1. `code/t3_label.py`：真机原始数据 → 接收手腕部帧（交接放手 → 插入转完），适配到官方仿真腕部相机（同 T1 服务），
   T1 KPNet 给种子点，CAD 刚体约束拟合（手中物体：相机和物体同在 link6 上 → 图像位置恒定，取鲁棒中位；桌上物体：
   每局一个位姿，高度用 CAD 先验，插入时锁孔落在钥匙轴线上）→ 每帧标签 + 每局 QA 图。
2. `code/kpt3.py`：T1 仿真帧 + 真机帧混合训练（从部署的 kp_t1 初始化），真机按局留出验证；`code/launch_train.sh` 跑条数–误差曲线。
3. `code/t3_coverage.py`：真机帧对仿真 A4 视角分布的覆盖率、按条数的覆盖曲线、下一条遥操该补的视角（给 VLM / 遥操员）。
