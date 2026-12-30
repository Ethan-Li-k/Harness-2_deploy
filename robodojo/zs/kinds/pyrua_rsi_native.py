MOVES_ARM = True
DESCRIPTION = "PyRUA-RSI 官方完整放蛋程序，目标 4 枚，最多 14 轮"
def consent_text(card):
    return ("双臂空载 HOME，现场急停监护。程序自主定位、选蛋、抓放，可能推蛋、重抓和按压。"
            "即使未放满或没有盖子，也可能执行合盖动作，随后尝试双臂回到起始位。"
            "当前灰色无盖蛋托与官方场景不符，定位偏差和腕关节卡阻未排除前请勿启动。")

def run(ctx):
    from pyrua_arx.station import trial
    return trial(ctx)
