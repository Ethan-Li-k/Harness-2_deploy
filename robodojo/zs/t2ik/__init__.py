"""zs T2 (T040): VLM training phase on the real robot -> frozen skill pack; test phase = RGB + frozen pack.

  t2ik/core.py         config, round state (open / close / finish), budget accounting, protocol split (train / test layouts)
  t2ik/agent/SKILL.md  the operating manual for the exploring agent (Opus 5.5, Claude Code)
  t2ik/agent/tools/    agent command-line tools (never move the arm)
  t2ik/judge_opus.py   optional test-time judge via `claude -p` (off by default; needs a logged-in claude CLI)
  kinds/t2_probe.py, kinds/t2_trial.py   the T2 trial-card kinds (run by the human with go.sh)
"""
