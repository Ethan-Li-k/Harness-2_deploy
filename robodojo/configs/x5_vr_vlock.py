"""x5_vr_steady + 末端垂直锁定(试验方案,2026-11-09)。

末端工具轴与桌面法线夹角 <= vertical_lock_deg(20°,即仰角 70~110°)时,只把"偏离垂直"这一个自由度锁为 0:
工具轴保持竖直,绕垂直轴的转动(航向)和绕工具轴的滚转(J6)照常跟随手柄。
超出该范围后,倾角在 vertical_blend_deg(10°)内按 smoothstep 平稳过渡到手柄的值,没有跳变。
关闭:把 vertical_lock_deg 设为 0,或改用 x5_vr_steady.py。
"""

_base_ = ["x5_vr_steady.py"]

collection = dict(
    teleop=dict(
        client=dict(vertical_lock_deg=20.0, vertical_blend_deg=10.0),
    )
)
