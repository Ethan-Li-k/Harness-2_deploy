"""The fixed stage state machine. No robot imports here: the stages do the work, this file only orders them.

Rules (user 2026-11-12):
  * the stages run in a fixed order;
  * ok -> next stage;
  * aborted (operator stop, Ctrl-C) or fault (hardware fault, exception) -> no more stages;
  * failed (the stage's stop rule says it did not reach its milestone) -> the arms hold, a person picks
    retry this stage / continue with the next stage / end the run;
  * the final stages (grading, going home, stopping the recording) always run.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

OK, FAILED, ABORTED, FAULT = "ok", "failed", "aborted", "fault"
STATUSES = (OK, FAILED, ABORTED, FAULT)
RETRY, CONTINUE, END = "retry", "continue", "end"


@dataclass
class StageResult:
    status: str                                   # ok / failed / aborted / fault
    info: dict = field(default_factory=dict)      # anything worth keeping in the run summary
    note: str = ""                                # one line for the operator

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"unknown stage status {self.status!r}")


class Stage:
    """One step of the run. Subclasses set ``key`` (short id in logs: S1, S2, S3, R, S456, ...) and ``title``."""
    key = "?"
    title = "?"
    world: str | None = None      # name of the world the stage acts in (None: no arm motion)

    def run(self, rc) -> StageResult:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.key:<12} {('[' + self.world + ']') if self.world else '':<9} {self.title}"


class StateMachine:
    def __init__(self, stages: list[Stage], final: list[Stage], decide: Callable[[Stage, StageResult], str],
                 log: Callable[..., None], announce: Callable[[str], None] = print):
        keys = [s.key for s in stages]
        if len(set(keys)) != len(keys):
            raise ValueError(f"stage keys must be unique: {keys}")
        self.stages, self.final, self.decide, self.log, self.announce = stages, final, decide, log, announce

    def _one(self, rc, st: Stage, attempt: int) -> StageResult:
        self.log("stage_start", stage=st.key, title=st.title, world=st.world, attempt=attempt)
        self.announce(f"===== [{st.key}] {st.title}" + (f"（第 {attempt} 次）" if attempt > 1 else "") + " =====")
        t0 = time.monotonic()
        try:
            res = st.run(rc)
            if not isinstance(res, StageResult):
                raise TypeError(f"stage {st.key} returned {type(res).__name__}, not StageResult")
        except KeyboardInterrupt:
            res = StageResult(ABORTED, note="Ctrl-C")
            if getattr(rc, "flags", None) is not None:
                rc.flags.request("estop")
        except Exception as e:  # noqa: BLE001  (a bug or a lost service must not leave the run undocumented)
            res = StageResult(FAULT, info=dict(traceback=traceback.format_exc()), note=f"{type(e).__name__}: {e}")
        sec = round(time.monotonic() - t0, 1)
        self.log("stage_end", stage=st.key, status=res.status, note=res.note, seconds=sec, info=res.info)
        self.announce(f"[{st.key}] {res.status}" + (f": {res.note}" if res.note else "") + f"（{sec} s）")
        return res

    def run(self, rc) -> dict:
        trace: list[dict] = []
        outcome, stopped_at = "completed", None
        attempts: dict[str, int] = {}
        i = 0
        while i < len(self.stages):
            st = self.stages[i]
            attempts[st.key] = attempts.get(st.key, 0) + 1
            res = self._one(rc, st, attempts[st.key])
            trace.append(dict(stage=st.key, attempt=attempts[st.key], status=res.status, note=res.note, info=res.info))
            rc.results[st.key] = res
            if res.status == OK:
                i += 1
                continue
            if res.status in (ABORTED, FAULT):
                outcome, stopped_at = res.status, st.key
                break
            choice = self.decide(st, res)
            self.log("decision", stage=st.key, choice=choice)
            if choice == RETRY:
                continue
            if choice == CONTINUE:
                i += 1
                continue
            outcome, stopped_at = "ended", st.key
            break
        rc.outcome, rc.stopped_at = outcome, stopped_at
        self.log("machine_end", outcome=outcome, stopped_at=stopped_at)
        for st in self.final:
            res = self._one(rc, st, 1)
            trace.append(dict(stage=st.key, attempt=1, status=res.status, note=res.note, info=res.info))
            rc.results[st.key] = res
        return dict(outcome=outcome, stopped_at=stopped_at, trace=trace)
