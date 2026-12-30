"""T022（2026-11-12，win/claude/750c0992）：plug_in_charger 真机统一框架。顶层是写死的阶段状态机，按固定顺序推进。

    S1 抓起 -> S2 搬到交接位 -> S3 交接        pi05 学生（components: student），每个阶段单独跑，用仿真工具的停止规则和步数上限
    S4-S6 对齐、插入、松手、两臂复位           一个 Astra 回合（components: insert = astra），只给 measure_plug_offset + robodojo_act
                                             （也可以换成脚本 kp_insert：insert = kp_insert，作对照 / 兜底）
    同侧布局在 S1 和 S1-S3 之间多一个 R：搬到另一侧放下（components: relocate）

四种布局都化成"在某个世界里跑异侧链"（worlds.py）：
    opposite    充电器右、插排左        真实世界：右抓 -> 交左 -> 左插
    mirror      充电器左、插排右        镜像世界（mirror_shim 中转 + KPNet 镜像实例，T020）
    same_left   都在左                  镜像世界里左手 S1 -> 真实世界 R（左手搬到右侧）-> 真实世界异侧链
    same_right  都在右                  真实世界右手 S1 -> 真实世界 R（右手搬到左侧）-> 镜像世界异侧链

文件：
    core.py        StageResult / Stage / StateMachine（不碰硬件）
    components.py  可替换组件的接口和注册表：StudentPolicy（pi05）、KeypointLocator（KPNet）、InsertExecutor（S4-S6）、Relocator（R）
    worlds.py      真实世界 / 镜像世界：端口、标定、KPNet 地址、插排锁定、目标偏置、回 HOME
    stages.py      具体阶段 + 运行上下文 RunContext
    layouts.py     布局 -> 阶段序列
    config.py      configs/pipeline.yaml（组件选择、阶段参数）
    run.py         命令行入口（robodojo/pipeline_run.sh）

现有脚本一个不改，只 import 复用：student_rollout（学生执行、约束）、astra_run（Astra 宿主、robodojo_act、测量换算）、
auto_run / mirror_run / mirror_exec / sameside_run（锁定插排、回 HOME、镜像中转、搬运）、kp_insert（脚本插入）。
"""
