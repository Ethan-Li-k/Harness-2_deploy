"""Per-trial record (T037): zs/trials/<time>_<task>_<card>/

  card.yaml        the trial card as run
  manifest.json    md5 of every zs file, safety.yaml (+ approval), calibration, components; host / python; start time
  events.jsonl     stage start / end, milestones, gate refusals / stops, operator keys, faults, notes
  ticks_NNN.npz    30 Hz: t, measured q14, target q14, published q14, verdict (0 ok, 1 clipped, 2 refused, 3 stop)
  img/*.jpg        snapshots (placement check, student inputs, KPNet frames ...)
  human.json       the operator's verdict at the end
  summary.json     outcome, stages, counts, durations
Only writes (franka: no decoding, no heavy compute). Synced to sh2 by zs/sync.sh.
"""
from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import common as C

VERDICT = {"ok": 0, "clipped": 1, "refused": 2, "stop": 3}


class Trial:
    def __init__(self, root: Path, card: dict, card_path: Path | None = None, extra: dict | None = None):
        self.card = card
        name = f"{C.now_str()}_{card.get('task', 'na')}_{card.get('id', 'na')}"
        self.dir = Path(root) / "trials" / name
        (self.dir / "img").mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        if card_path is not None and Path(card_path).is_file():
            shutil.copyfile(card_path, self.dir / "card.yaml")
        else:
            import yaml
            (self.dir / "card.yaml").write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
        man = {"card": card, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
               "python": sys.executable, "zs_files": C.md5_tree(C.ZS_DIR)}
        sy = C.ZS_DIR / "safety.yaml"
        if sy.is_file():
            man["safety_md5"] = C.md5_file(sy)
        man.update(extra or {})
        (self.dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1, default=C._jsonable), encoding="utf-8")
        self.events = C.JsonlWriter(self.dir / "events.jsonl")
        self._ticks: dict[str, list] = {"t": [], "meas": [], "target": [], "cmd": [], "verdict": []}
        self._chunk = 0
        self.counts = {"ticks": 0, "clipped": 0, "refused": 0, "stop": 0}

    def event(self, kind: str, **kw):
        self.events.write(kind=kind, t=time.monotonic(), **kw)

    def tick(self, t, meas, target, cmd, verdict: str):
        self._ticks["t"].append(float(t))
        self._ticks["meas"].append(np.asarray(meas, np.float32))
        self._ticks["target"].append(np.asarray(target, np.float32))
        self._ticks["cmd"].append(np.asarray(cmd, np.float32))
        self._ticks["verdict"].append(VERDICT[verdict])
        self.counts["ticks"] += 1
        if verdict in self.counts:
            self.counts[verdict] += 1
        if len(self._ticks["t"]) >= 300:
            self.flush()

    def flush(self):
        if not self._ticks["t"]:
            return
        np.savez_compressed(self.dir / f"ticks_{self._chunk:03d}.npz", t=np.array(self._ticks["t"]),
                            meas=np.stack(self._ticks["meas"]), target=np.stack(self._ticks["target"]),
                            cmd=np.stack(self._ticks["cmd"]), verdict=np.array(self._ticks["verdict"], np.int8))
        self._chunk += 1
        for k in self._ticks:
            self._ticks[k] = []

    def image(self, name: str, rgb: np.ndarray, quality: int = 90) -> Path:
        import cv2
        p = self.dir / "img" / f"{name}.jpg"
        cv2.imwrite(str(p), np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return p

    def save_json(self, name: str, obj):
        (self.dir / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=C._jsonable), encoding="utf-8")

    def finish(self, outcome: str, **kw):
        self.flush()
        summ = {"outcome": outcome, "seconds": round(time.time() - self.t0, 1), "counts": self.counts, **kw}
        self.save_json("summary.json", summ)
        self.event("finish", outcome=outcome)
        self.events.close()
        return summ
