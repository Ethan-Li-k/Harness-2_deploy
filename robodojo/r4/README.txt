ARX X5 / PICO deployment — implementation by this project, based on EVA-CLIENT 926cdf42ac1e
h1005090 is storage/relay only. Run services on the onsite PC.

On a Linux x86_64 PC (Ubuntu 22.04 compatible, glibc >=2.35):
  scp root@10.5.10.191:/mnt/lizekai/arx-x5-teleop-20261103/deployment/pull_4090.sh .
  bash pull_4090.sh "$HOME/arx-x5-teleop"
The new directory must not exist; use an absolute ASCII path without spaces. Initial SSH authentication is required, because a
private key stored on h1005090 cannot authenticate its own first download.
The script checks transfer integrity of the archive and manifest, relocates bundled Python environments,
runs software tests and an SDK import check, then downloads the explicitly authorized
key into secrets/h1005090 with mode 600. It does not modify ~/.ssh, system Python or CAN.
The verified archive is retained in a staging directory beside the installation.

Start simulation with start_fake_stack.sh; view EVA at http://127.0.0.1:8080/.
Open pico-guide/index.html locally. The guide explains PICO USB/ADB and wireless options.
A system tmux executable, ssh/scp/tar and normal Ubuntu shared libraries are required.
The packaged ADB does not provide system USB/udev permissions.

COLLECT reset: switch ARM OFF, then click 复位 RESET / HOME (or left-controller X).
HOME is the SDK documented folded joint zero: six arm joints are 0 rad, the long black
shoulder-to-elbow link is horizontal and the silver link folds above it.
HOME preserves the measured gripper positions for the entire trajectory and leaves ARM OFF.
COLLECT HOME always targets robot.initial_qpos for arm joints (ignores EVAL INIT), addresses
the connected collection backend regardless of DEBUG SIM selection, and preserves the selected mode.
Reset uses at least 100 half-cosine samples with zero endpoint slope; max 0.01 rad/sample
and max 0.15 rad/s peak velocity. At 30Hz the stricter per-sample budget is 0.005 rad. It is not collision-aware
and the intermediate path is not restricted by the Cartesian teleop workspace.
Limits in bounded_x5_vr.py: each arm's base_link X [0.065,0.1977], Y [-0.1005,0.0995],
Z [0.1365,0.2565] metres. Position scale .5; IK error thresholds .03m/.20rad.
URDF bounds checked by group/joint name before teleop publishing and before HOME.
The asymmetric workspace excludes the commissioning base/shoulder keep-out column
x [-0.05,0.06], abs(y)<=0.05, z<=0.13. This is an end-effector target exclusion,
not full-link self-collision checking. Some box targets are unreachable due to joint limits.
Feedback excursions up to 0.004 rad are projected to a valid command reference; raw
observations stay unchanged. Actual commands keep strict limits (1e-6 roundoff only).
The initial correction must fit the per-tick budget; larger feedback errors refuse motion.
At 30Hz, -0.003 rad feedback can project to zero (within the 0.005 rad reset budget);
-0.008 rad is rejected without publishing for HOME and teleop. Raw feedback stays unchanged.
At higher publish rates, the reset correction budget can be tighter than this tolerance.
HOME exceptions are reported without terminating EVA. ARM ON during HOME is rejected;
VR events received before HOME completes cannot re-arm afterward. Enable ARM anew when done.
Reset/teleop defaults live in robots/safety.py and are independently configurable.
These are software commissioning defaults, not certified limits for a physical setup.

Still unverified: both arm Grip authorization and actual joint-follow trajectories,
real X5 CAN mapping, hardware joint conventions, emergency stop, camera serials and
real robot closed-loop motion. SDK import success is not hardware commissioning.
Do not use the upstream real-hardware launcher unchanged: it contains site-specific
CAN names and camera serials and moves hardware at startup. Its slow_home moves
to the folded zero pose over a fixed 5 seconds via the SDK; it does not use EVA's
0.15 rad/s limit. Do not connect the separate 2-second adapter go_home to the UI.
No real robot is started by installation or verification.

Source review digest covers source code only. build.json additionally records build time,
freeze-file hashes and separate manifests for both environments and runtime/tools binaries.
SHA256 files on the same SSH host detect transfer corruption, not malicious host changes;
authenticity relies on SSH host verification and authorized storage access.
