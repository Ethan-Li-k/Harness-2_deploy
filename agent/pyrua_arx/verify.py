"""Offline wiring test with a fake node. Never opens a robot socket."""
from types import SimpleNamespace
from zs.fake import FakeLink
from zs.safety import load_config, Gate
from zs.world import World
from .station import report
from .bridge import Bridge, C, program, np, A, B, TASK, PROGRAMS, run
from zs import cards
from pathlib import Path
import pyrua_arx.bridge as module
import time
class Mirror(FakeLink):
    def publish(self,v):
        with self._lock:
            self.cmd[:]=v
            self.q[:]=v
            self.published.append((time.monotonic(),v.copy()))

# An empty synthetic basket exercises the original fallback, lid and home sequence.
class Scene(Bridge):
    def image(self,camera):
        return np.zeros((480,640,3),np.uint8)
    def segment(self,*args):
        return SimpleNamespace(found=False)
    def locate(self,prompt,camera):
        if "basket" in prompt:
            return SimpleNamespace(found=True,center_xyz=(.22646,-.1139,.82))
        if "holder" in prompt:
            return SimpleNamespace(found=True,center_xyz=(.1,-.145,.805))
        return SimpleNamespace(found=False)

if __name__=="__main__":
    source=PROGRAMS/(TASK+".py")
    assert program()==compile(source.read_text(),str(source),"exec",dont_inherit=True)
    card=cards.load(Path(__file__).with_name("official.yaml"))
    assert not cards.validate(card) and cards.moves_arm(card)
    print("Full upstream code and motion card verified")
    link=Mirror(sag_rad=0)
    try:
        module.time=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:None)
        trial=SimpleNamespace(tick=lambda *a:None,event=lambda *a,**kw:None,image=lambda *a:None)
        world=World(link,Gate(load_config(C.ZS_DIR/"safety.yaml")),trial,None)
        r=Bridge(link,None,world)
        for i,n in enumerate(("left","right")):
            expected=r.fk.tip(link.q,i,.145)
            assert np.linalg.norm(A@r.state().arm(n).tcp_pos+B-expected)<.001
        m=r.move_to([.22646,-.0779,.9],arm="right",pitch=90,yaw=0)
        print(m)
        assert m.reached and len(link.published)>0
        assert np.array_equal(link.q[:7],C.home_raw()[:7])
        print(r.set_gripper("right",r.OPEN,opening=.55))
        print(r.set_gripper("right",r.CLOSE))
        # Test a bilateral return independently of IK reachability in the move test.
        offset=C.home_raw().copy()
        offset[[0,7]]+=[.045,-.045]
        link.publish(offset)
        world.last=offset.copy()
        margin=world.gate.margin.copy()
        home=r.home("both")
        print(home)
        assert home.reached and home.steps_used>0 and world.gate.mode=="run"
        assert np.allclose(link.q[[0,7]],C.home_raw()[[0,7]],atol=.01)
        assert np.array_equal(margin,world.gate.margin)
        scene=Scene(link,None,world)
        scope=run(scene)
        assert scope["eggs_left"]==4 and not scope["seated"]
        assert scope["done"] and scope["h"].reached
        assert world.gate.mode=="run" and np.array_equal(margin,world.gate.margin)
        assert report(scope,scene.steps)[1]["verdict"]=="unknown"
        # Even if the official code catches a stop, the trial must not claim completion.
        class Interrupted(Scene):
            def move_to(self,*args,**kwargs):
                raise KeyboardInterrupt("offline stop test")
        count=len(link.published)
        aborted=run(Interrupted(link,None,world))
        assert report(aborted,0)[0]=="stopped" and len(link.published)==count
        print("Offline checks passed, empty basket, no eggs placed. Simulated ticks",count)
    finally:link.close()
