"""PlugCharger read-only check (T039): services, strip lock from the inserting wrist, KPNet readings + overlays."""
MOVES_ARM = False
DESCRIPTION = "插头只读：学生 / KPNet 服务、插入手腕部锁定插排、KPNet 读数和关键点叠加图（T039）"


def run(ctx):
    from ..plug.task import run_plug_kp_check
    return run_plug_kp_check(ctx.link, ctx.gate, ctx.trial, ctx.card, ctx.keys)
