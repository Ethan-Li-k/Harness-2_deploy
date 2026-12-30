"""Entry via the station's normal human-confirmed trial card. No CAN, SDK or hardware startup."""
import subprocess
import sys
import time
import numpy as np
from zs import common as C
from zs.safety import approval_status
from .bridge import Bridge,program,run
from .vision import SAM,require,CAL,BASE

def health():
    require(not int(open('/proc/sys/kernel/tainted').read()) & 128,"kernel oops: no motion")
    require(C.md5_file(CAL)=="8c252f0b25c0ba101b8b39c4831129dd","station calibration changed")
    require(approval_status(C.ZS_DIR)[0],"unapproved safety configuration")
    program()

def connections():
    lines=subprocess.check_output(["ss","-Htn","state","established","( sport = :5556 )"],text=True)
    return len(lines.strip().splitlines())

def idle():
    check_log(True)

def check_log(at_rest=False):
    if at_rest:
        require(connections()==0,"another action client is connected to the hardware node")
        from student_rollout import eva_running
        require(not eva_running(),"EVA is running")
    log=C.ROBODOJO/"logs/hardware.log"
    import re
    latest=[l for l in subprocess.check_output(["tail","-n","12",str(log)],text=True).splitlines() if "Hardware status:" in l]
    require(len(latest)>=2 and time.time()-log.stat().st_mtime<3,"stale node log")
    for line in latest[-2:]:
        require((not at_rest or "actions=0.0Hz" in line) and line.count("=online(")>=5,"node busy or offline")
        vals=re.findall(r"temp_max=([0-9.]+)C",line)
        require(len(vals)==2 and max(map(float,vals))<65,"temperature check failed")

def start(q):
    idx=np.r_[0:6,7:13]
    require(np.max(abs((q-C.home_raw())[idx]))<=np.deg2rad(5),"station not at HOME")

def report(scope,steps):
    # The upstream script catches BaseException, including interrupted runs.
    # Only a returned Home result reports that the closing sequence got this far.
    home=getattr(scope.get("h"),"reached",None)
    details=dict(verdict="unknown",attempts=scope.get("ATT"),native_steps=steps,
                 arm=scope.get("arm"),estimated_cups=sorted(scope.get("seated",())),
                 lid_sequence=scope.get("done"),home_reached=home)
    if not home:
        details["why"]="未确认回到起始位，请查看官方 EXC 或 home 输出。"
        print(details["why"],flush=True)
        return "stopped",details
    return "ok",details

def trial(ctx):
    sam=None
    try:
        require(not ctx.fake and sys.stdin.isatty(),"operator terminal required")
        health()
        require(connections()==1,"action connection not exclusive")
        start(ctx.link.snapshot()[0])
        print("正在加载 SAM3。未发动作。",flush=True)
        sam=SAM()
        require(connections()==1,"control port busy")
        robo=Bridge(ctx.link,sam,ctx.make_world())
        start(robo.q())
        ctx.trial.image("before",ctx.link.image_obs("cam_high")[0])
        scope=run(robo)
        ctx.trial.image("after",ctx.link.image_obs("cam_high")[0])
        return report(scope,robo.steps)
    except (Exception,KeyboardInterrupt) as exc:
        print(f"停止新指令。节点可能持续出力，请现场接管。未自动松爪或回零。{exc}",flush=True)
        ctx.trial.event("rsi_stop",reason=repr(exc))
        return "stopped",{"why":repr(exc),"verdict":"unknown"}
    finally:
        if sam: sam.close()

def main():
    from zs import go
    health()
    if sys.argv[1:]==["--check"]:
        from zs.link import NodeLink
        link=NodeLink(go.OBS_EP,None)
        sam=None
        try:
            link.wait_ready()
            idle()
            require(not go.preflight(False,C.ZS_DIR,True,link),"preflight failed")
            sam=SAM()
            robo=Bridge(link,sam)
            run(robo)
            print("只读检查结束，未发送动作。")
        finally:
            if sam: sam.close()
            link.close()
    elif sys.argv[1:]==["--official"]:
        require(sys.stdin.isatty(),"real operator TTY only")
        from zs.link import Keys
        import fcntl
        lock=open(BASE/".rsi/single.lock","a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle()
        keys=Keys()
        try:
            result=go.run_card(BASE/"pyrua_arx/official.yaml",False,keys)
        finally:
            keys.close()
        if result.get("outcome")!="ok": raise SystemExit(1)
    else: raise SystemExit("choose --check (read-only) or --official (operator only)")

if __name__=="__main__": main()
