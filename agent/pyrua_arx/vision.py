"""Calibrated station vision. No SDK, no hardware sockets. SAM3 lives in a separate GPU process."""
import base64
import json
import os
import select
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ENV = BASE / ".rsi"
CAL = BASE.parent / "robodojo/calib/calibration_v3.1.json"
CAMS = json.loads(CAL.read_text())
HEAD = CAMS["cam_high"]
TH = np.array(HEAD["v2_after_20261111"]["T_station_cam"])
TABLE = -0.023                 # T042 fillegg task plane; never changes the station safety plane

A = np.array([[0.,1,0],[-1.,0,0],[0,0,1.]])
B = np.array([.45,0.,TABLE-.765])  # object frame only

def require(cond, why):
    if not cond:
        raise RuntimeError(why)

def worker():
    from pyrualean.hosts.sam3_local import LocalSam3
    sampler=LocalSam3(str(ENV / "assets/sam3.pt"))
    print("READY",flush=True)
    for line in sys.stdin:
        encoded, prompts=json.loads(line)
        im=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
        result=[]
        for text in prompts:
            d=sampler.segment(im,text_prompt=text,min_score=.2)
            if d.found:
                mask=d.mask.astype(np.uint8)
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                c=max(contours,key=cv2.contourArea)
                result.append([text,float(d.score),c.reshape(-1,2).tolist()])
        print(json.dumps(result),flush=True)

class SAM:
    def __init__(self):
        env=dict(os.environ,LD_LIBRARY_PATH=str(ENV/"lib")+":"+os.getenv("LD_LIBRARY_PATH",""),
                 HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
        self.p=subprocess.Popen([str(ENV/"venv/bin/python"),"-I","-u",__file__,"worker"],
                  env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            require(self.read(60)=="READY","SAM3 startup failed")
        except BaseException:
            self.close()
            raise

    def read(self,timeout):
        require(select.select([self.p.stdout],[],[],timeout)[0],"SAM3 timed out")
        s=self.p.stdout.readline()
        require(s,"SAM3 exited")
        return s.strip()

    def detect(self,rgb,prompts):
        # PNG here transports raw RGB channel order to the worker, with no extra swap.
        a=base64.b64encode(cv2.imencode(".png",rgb)[1]).decode()
        self.p.stdin.write(json.dumps([a,prompts])+"\n")
        self.p.stdin.flush()
        return {k:(s,np.array(c,np.float32)) for k,s,c in json.loads(self.read(15))}

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()

def camera_meta(camera,T):
    # PyRUA uses x right, y up, -z forward. Apply only after undistortion.
    M=np.eye(4)
    M[:3,:3]=A.T@T[:3,:3]@np.diag([1.,-1.,-1.])
    M[:3,3]=A.T@(T[:3,3]-B)
    return dict(intrinsic_matrix=np.array(camera["K"]),extrinsic_matrix=M)

if __name__=="__main__" and sys.argv[1:]==["worker"]:
    worker()
