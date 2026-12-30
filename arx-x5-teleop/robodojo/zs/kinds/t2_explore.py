"""PlugCharger T2 training round (T039): Opus 5.5 explores the real robot for one 20-minute round, see zs/t2/runner.py."""
MOVES_ARM = True
DESCRIPTION = "插头 T2 训练期：Opus 5.5 在真机上探索 / 测量一轮（20 分钟），产出 skill 包（T039，zs/t2/）"


def run(ctx):
    from ..t2.runner import run_t2_explore
    return run_t2_explore(ctx.link, ctx.gate, ctx.trial, ctx.card, ctx.keys)
