import os, sys, time
from pathlib import Path
import numpy as np
H = Path(os.environ.get("ARX_ROBODOJO", "~/arx-x5-teleop/robodojo")).expanduser().resolve()
for p in (str(H.parent), str(H.parent / "src"), str(H)):
    sys.path.insert(0, p)
import zmq
from transport.zmq import WireObservation, pack_observation
fr = np.load(Path("~/exact_deploy/test/frames.npy").expanduser())
pub = zmq.Context.instance().socket(zmq.PUB); pub.bind("tcp://127.0.0.1:5590")
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist"); t_end = time.time() + float(sys.argv[1]); k = 0
while time.time() < t_end:
    pub.send(pack_observation(WireObservation(t=time.monotonic(), images={f"observation.images.{c}": fr[(k + j) % 6] for j, c in enumerate(CAMS)},
                                              state={"left_arm": np.zeros(7, np.float32), "right_arm": np.zeros(7, np.float32)})))
    k += 1; time.sleep(1 / 30)
print("published", k)
