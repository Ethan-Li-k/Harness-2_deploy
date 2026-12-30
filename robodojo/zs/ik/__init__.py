"""InsertKey real-robot framework (bus T024, win/claude/a4278cfd, 2026-11-12).

The simulator's best pipeline gstkc (lzk5090 harness_2/cases/insert_key/deploy_real.md; router
insertkey-iter-1111/src/grip10/rgb_harness.py, tools harness_tools.py) rebuilt on the real ARX X5 station:

  router.py      fixed stage order + recovery rules of rgb_harness (PERCEIVE, PLAN, settle, A2 + A2.5, A3, CARRY, A4)
  tools.py       one function per simulator tool (perceive_scene, plan_reach, grasp_lift, exchange_pose, handover,
                 carry_to_lock, insert_and_turn), same {status, steps, why} contract
  components.py  replaceable parts + registry (students, KPNet, A1 scene, gripper scale, A2.5, carry, A4)
  impl_*.py      the implementations; configs/insertkey.yaml selects them and holds every gstkc switch
  session.py     episode state, budget, gripper scale, run log
  world.py       real execution: student_rollout NodeLink / TickFilter / clearance / Keys + handover_guard.ArmFK
  fake.py        FakeWorld (no robot) for the offline tests
  frames.py      sim world <-> station, sim / raw joints, simulator constants (A2.5 canonical poses, key / lock CAD)
  geom.py        key_measure on the calibrated real wrist cameras (undistorted rays, OpenCV frame)
  run.py         CLI (--plan / --preflight / --dry-run / run, --stop-after, --start-at carry)

Models now: A2 / A3 = the simulator students (dagr1-w05-3k-s41 / edge0-6k) through the simulator batch_server on
lzk5090 (ik_student.sh); KPNet = placeholder until the real one is trained (T022_insertkey_kpnet_real), then
components.kpnet.impl: http (contract in impl_kpnet.py, server skeleton lzk5090 insertkey-real-20261112/code/kp_server_ik.py).
No existing robodojo file is modified; student_rollout.py and handover_guard.py are imported read-only."""
