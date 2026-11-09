"""Real dual X5 PICO teleop, steadier alignment (opt-in): `EVA_CONFIG=robodojo/configs/x5_vr_steady.py bash robodojo/start_real.sh`.

x5_vr.py stays the default (rec-home-v2 behaviour). This preset adds two changes aimed at the
shake while approaching / aligning the plug, one on each layer (2026-11-07, from the recorded
commands of the latest following; numbers are offline, check them on the robot):

ARM layer - joint-space One Euro smoothing of the solved command (robots/smoothing.py).
  min_cutoff_hz 3.0, beta 3.0: jitter (joint acceleration RMS) of the recorded left-arm commands
  -41 % overall, -29 % in the windows where a wrist joint sits at its command limit, for ~34 ms
  of extra delay on top of the arm's own 130-250 ms. Slow, deliberate motion is smoothed most;
  fast motion passes with little delay. It runs before the follow caps and the safety gate.

PICO layer - swing_clamp_deg 150: the hand's pitch / yaw about the grip are unwrapped and limited
  to +-150 deg. Without it a hand swung through a half turn flips the gripper's pitch / yaw
  (offline: pitch +43 -> -26 deg while the hand keeps turning the same way) and the controller's
  noise is amplified up to x7 near that point.

ARM clearance - the left gripper's finger edges may come to 2 cm of the right arm's link6 (wrist):
  safety.clearance.pair_limits_m [{left: edge, right: link6, min_m: 0.02}] (2026-11-08, user). On
  2026-11-08 12:29 the default 8 cm held the left arm for 25 s in a handover with the left finger
  edge 8.4 cm from the right wrist. Only that pair: every other pair keeps 0.08 m (the grippers
  may meet), the right finger edges to the left link6 included, and the automatic startup HOME
  (hardware node) keeps 0.10 m for every pair.

Not changed here: the roll-coupling deadband (2 deg + 0.5 x |roll|) that swallows the yaw while the
hand is rolled - it was added on 2026-11-06 against J5 turning with the roll; see
tools/vr_chain_report.py and the chain log before touching it.
"""

_base_ = ["x5_vr.py"]

collection = dict(
    teleop=dict(
        safety=dict(
            command_smoothing=dict(min_cutoff_hz=3.0, beta=3.0, d_cutoff_hz=3.0),
            clearance=dict(pair_limits_m=[dict(left="edge", right="link6", min_m=0.02)]),
        ),
        client=dict(swing_clamp_deg=150.0),
    )
)
