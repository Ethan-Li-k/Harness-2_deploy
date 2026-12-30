# T2 InsertKey 真机探索（Opus 5.5，总线 T040）

本目录是 clidex / Claude Code 的工作区入口。你的真正工作目录是上一级 `~/arx-x5-teleop/robodojo/zs/`：
**所有命令先 `cd ~/arx-x5-teleop/robodojo/zs`**（手册里的相对路径都相对它）。

开始时先运行（不动臂）：
`cd ~/arx-x5-teleop/robodojo/zs && source ../env.sh && $EVA_ENV_PREFIX/bin/python t2ik/agent/tools/t2_status.py`

最重要的三条（细节见下面导入的手册）：
1. 不运行任何会让机械臂动的命令（go.sh / go.py / t1_run.sh / approve_safety.sh / EVA / CAN / sudo），卡由人在终端里跑。
2. 不改 safety.yaml、T1 / 共用文件；只写 `queue/` 的卡、`skills/t2_work/`、`t2ik/notes/`。
3. skill 包里不能有具体摆放；训练期只用训练集布局。

@agent/SKILL.md
