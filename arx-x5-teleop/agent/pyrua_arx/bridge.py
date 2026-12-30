"""RoboDojo tool I/O for the station. The policy and native tools are loaded from upstream."""
import hashlib, time
from types import SimpleNamespace
import cv2
import numpy as np
from PyRUA_RSI.offline_programs import program_for,PROGRAMS
from pyrualean import robodojo as api
from pyrualean.hosts import robodojo_tools as tools, robodojo_kinematics as kin
from pyrualean.hosts.robodojo_native import _Primitives
from zs import common as C
from zs.ik.hg_fk import IkFK
from zs.ik.world_zs import ZsIkWorld
from .vision import A,B,BASE,CAMS,CAL,HEAD,TH,TABLE,camera_meta,require

TASK="fill_egg_holder"
NAMES=("left","right")
IDX=C.ARM_JOINTS
SHIFT=C.J1_OFFSET.copy()
for i,n in enumerate(NAMES):
    SHIFT[IDX[i]]+=C.JOINT_ZERO_OFFSET_RAD[C.ARM_NAMES[i]]
    pos,rot=kin.BASES[n]
    kin.BASES[n]=((*pos[:2],.765-TABLE),np.pi/2)
    kin._BASE_T[n]=kin._homogeneous(kin._rot_z(np.pi/2),kin.BASES[n][0])
# Calibration from the station's measured jaw travel and the native width convention.
def to_opening(x):
    return float(np.clip((.108*x-.020-tools.GRIP_ZERO_M)/tools.GRIP_SPAN_M,0,1))
def to_motor(x):
    if x==0 or x==1:return x
    return float(np.clip((tools.GRIP_ZERO_M+tools.GRIP_SPAN_M*x+.020)/.108,0,1))

def program():
    src=program_for(TASK)
    require(hashlib.sha256(src.encode()).hexdigest()=="15cf7d4200a88efbe8d928ff2580598d525b62eff71af4630e067efdf923f76b","unexpected program revision")
    filename=str(PROGRAMS/(TASK+".py"))
    return compile(src,filename,"exec",dont_inherit=True)

class Bridge:
    ARMS=api.RobodojoRobot.ARMS
    OPEN,CLOSE,KEEP=-1,1,0
    home=api.RobodojoRobot.home
    move_to=api.RobodojoRobot.move_to
    _move=api.RobodojoRobot._move
    set_gripper=api.RobodojoRobot.set_gripper
    def __init__(self,link,sam,world=None):
        self.link,self.sam,self.world=link,sam,world
        self.fk=IkFK(CAL)
        self.primitive=_Primitives(self,sam)
        self.steps=0
        self.frames={}
        self.call=0
        self.initial=self.q().copy()
        self.start={a:(self.initial+SHIFT)[IDX[i]].tolist() for i,a in enumerate(NAMES)}
        self.active=None

    def q(self):
        q,t,fault,ims,ts=self.link.snapshot()
        require(not fault and q is not None and np.isfinite(q).all(),str(fault) or "invalid feedback")
        now=time.monotonic()
        require(0<=now-t<=.2 and all(0<=now-ts.get(k,0)<=.2 for k in C.CAMS),"stale feedback")
        return q

    def get_obs(self):
        raw=self.q()
        state={}
        for i,n in enumerate(NAMES):
            joints=(raw+SHIFT)[IDX[i]]
            t=kin.fk(n,joints)
            state[n+"_arm_joint_state"]=joints.tolist()
            state[n+"_ee_joint_state"]=[to_opening(raw[C.GRIPS[i]])]
            state[n+"_ee_pose"]=[*t[:3,3],*kin.quat_wxyz(t[:3,:3])]
        return dict(state=state)

    def state(self):
        s=self.get_obs()["state"]
        return api.State(self.steps,TASK,api._arm_state(s,"left"),api._arm_state(s,"right"),False)
    _latest_state=state

    def step(self,action):
        if self.world is None:
            raise ReadOnly("read only: first native action reached")
        w=self.world
        a=w.last.copy()
        b=a.copy()
        arms=NAMES if self.active=="both" else (self.active,)
        for n in arms:
            i=NAMES.index(n)
            idx,g=IDX[i],C.GRIPS[i]
            if self.tool in ("move_pose","home"):
                b[idx]=np.asarray(action[n+"_arm_joint_state"])-SHIFT[idx]
            if self.tool in ("grip","home") or self.grip_cmd:
                b[g]=to_motor(action[n+"_ee_joint_state"][0])
        hz=C.PUBLISH_HZ
        speed=float(w.gate.cfg["home_vel_rad_s"]) if self.tool=="home" else .30
        delta=np.abs(b-a)
        count=max(3,int(np.ceil(delta[np.r_[0:6,7:13]].max()*hz/speed)),
                  int(np.ceil(delta[list(C.GRIPS)].max()/.045)))
        # Match zs.ik.router.go_start: the station return filter only applies
        # to the final joint line, never to the preceding native lift.
        returning=self.tool=="home" and all(
            np.array_equal(action[n+"_arm_joint_state"],self.start[n]) for n in arms)
        if returning:
            previous=ZsIkWorld.homing(w,True)
        try:
            for j in range(1,count+1):
                self.q()
                w._send(a+(b-a)*(j/count))
                time.sleep(1/hz)
        finally:
            if returning:
                ZsIkWorld.homing(w,previous)
        self.steps+=1
        return self.get_obs(),0,False,dict(status=dict(step=self.steps))

    def _stateful(self,tool,kwargs,build):
        self.active=kwargs["arm"]
        self.tool=tool
        self.grip_cmd=kwargs.get("gripper",0)
        self.call+=1
        print(tool,kwargs,flush=True)
        if self.world:self.world.trial.event("native",tool=tool,args=kwargs)
        if tool=="move_pose":
            result=tools.move_pose(self.primitive,self.start,**kwargs)
        elif tool=="grip":
            result=tools.grip(self.primitive,**kwargs)
        elif tool=="home":
            if self.world is None:
                raise ReadOnly("read only: native home requested")
            result=tools.home(self.primitive,self.start,**kwargs)
        else: raise NotImplementedError(tool)
        if self.world:self.world.trial.event("result",payload=result)
        return build(result)

    def capture(self,camera):
        key="cam_high" if camera=="cam_head" else camera
        rgb,t,q=self.link.image_obs(key)
        require(0<=time.monotonic()-t<=.2,"stale camera")
        if key=="cam_high":
            c,T=HEAD,TH
        else:
            i=C.WRISTS.index(key)
            c,T=self.fk.camera(i),self.fk.T_station_cam(q,i)
        image=cv2.undistort(rgb,np.asarray(c["K"]),np.asarray(c["dist"]))
        if self.world:self.world.trial.image(f"{self.call:03d}_{key}",rgb)
        self.frames[camera]=(image,camera_meta(c,T))
        return self.frames[camera]

    def image(self,camera):
        return self.capture(camera)[0]
    def camera_meta(self,camera):
        return self.capture(camera)[1]

    def segment(self,prompt,camera):
        im,meta=self.capture(camera)
        match=self.sam.detect(im,[prompt]).get(prompt)
        if match is None:return SimpleNamespace(found=False)
        score,c=match
        m=cv2.moments(c)
        if not m["m00"]:return SimpleNamespace(found=False)
        return SimpleNamespace(found=True,score=score,centroid=(m["m01"]/m["m00"],m["m10"]/m["m00"]),contour=c,meta=meta)

    def locate(self,prompt,camera):
        obj=self.segment(prompt,camera)
        if not obj.found:return obj
        # Project the unmodified SAM3 mask onto the calibrated prop plane.
        m=obj.meta
        K,T=m["intrinsic_matrix"],m["extrinsic_matrix"]
        z=.765+{"woven basket":.0557,"basket":.0557,"white egg holder":.040}.get(prompt,.038)
        rays=np.c_[(obj.contour[:,0]-K[0,2])/K[0,0],(K[1,2]-obj.contour[:,1])/K[1,1],-np.ones(len(obj.contour))]@T[:3,:3].T
        origin=T[:3,3]
        xy=(origin+rays*((z-origin[2])/rays[:,2:]))[:,:2].astype(np.float32)
        center,axes,angle=cv2.minAreaRect(xy)
        obj.center_xyz=(*center,z)
        obj.grasp_yaw=(angle+(90 if axes[1]>axes[0] else 0))%180-90
        return obj

class ReadOnly(BaseException):pass

def run(robo):
    scope={"robo":robo}
    exec(program(),scope)
    return scope

