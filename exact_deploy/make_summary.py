# read-only on run data: build the real-robot results folder (no videos, no raw blocks) under ~/exact_deploy/runs/summary_1117
import os, json, csv, shutil, statistics as S
H = os.path.expanduser("~/exact_deploy/runs"); OUT = f"{H}/summary_1117"
os.makedirs(f"{OUT}/start_frames", exist_ok=True); os.makedirs(f"{OUT}/events", exist_ok=True)
# (model, trial, run, category, verdict_override, layout_note)
T = []
b0_1114 = dict(p11="000226", p12="000752", p13="001801", p14="002056", p15="003212", p16="004658", p17="005819", p18="010316", p19="011209", p20="011527",
               p21="012745", p22="013115", p23="014634", p24="014833", p25="020005", p26="020747", p27="021248", p28="021629", p29="022835", p30="023127")
b1_1114 = dict(p11="20261113_235903", p12="001018", p13="001439", p14="002501", p15="002914", p16="005008", p17="005413", p18="010631", p19="010931", p20="011914",
               p21="012515", p22="013921", p23="014303", p24="015335", p25="015644", p26="020900", p27="020959", p28="021957", p29="022354", p30="023421")
for m, D in (("B0", b0_1114), ("B1", b1_1114)):
    for t, r in D.items():
        run = r if r.startswith("2026") else "20261114_" + r
        cat = "in-domain" if int(t[1:]) <= 20 else "OOD"
        note = "main table, layout A +- small (11-14, paired B0/B1)" if cat == "in-domain" else "planned generalization layout (11-14, paired B0/B1)"
        T.append((m, t, f"{m.lower()}_rollout/{run}", cat, "f" if (m, t) == ("B0", "p13") else None, note,
                  "operator pressed g by mistake; corrected to f (11-14)" if (m, t) == ("B0", "p13") else ""))
for t, r, note in (("p32", "003633", "same layout as p32_pfr / p32_b1"), ("p33", "003432", "charger ~11 cm toward robot, strip rotated ~20 deg; same as p33_pfr"),
                   ("p34", "004244", "charger shifted ~10 cm toward the table centre; same as p34_pfr"), ("p35", "005341", "same layout as p35_pfr / p35_b1"),
                   ("p36", "004016", "strip at the back edge; no P-FR run (operator label p31_b0)")):
    T.append(("B0", t, f"b0_rollout/20261117_{r}", "OOD", None, note, "label p31_b0 -> p36" if t == "p36" else ""))
for t, r, note in (("p32", "010837", "matches p32_b0"), ("p33", "011039", "differs from p33_b0: strip not rotated, charger ~6 cm further from the robot"),
                   ("p34", "011304", "differs from p34_b0: charger ~4-5 cm further right (toward the usual spot)"), ("p35", "010610", "matches p35_b0"),
                   ("p36", "011611", "differs from p36_b0: strip less far back, charger ~10 cm further left")):
    T.append(("B1", t, f"b1_rollout/20261117_{r}", "OOD", None, note, "label p31_b1 -> p36" if t == "p36" else ""))
PFR = [("p12", "20261116_232154", "in-domain", "near A"), ("p15", "20261116_233446", "in-domain", "near A"), ("p18", "20261116_234019", "in-domain", "near A"),
       ("p19", "20261116_234335", "in-domain", "near A"), ("p20", "20261116_234624", "in-domain", "near A"), ("p21", "20261116_235319", "in-domain", "near A"),
       ("p22", "20261116_235631", "in-domain", "charger ~5 cm toward robot (edge of B0 main range)"), ("p23", "20261116_235816", "in-domain", "near A"),
       ("p28", "20261117_001509", "in-domain", "near A"), ("p31", "20261117_002545", "in-domain", "near A"),
       ("p11", "20261116_231408", "OOD", "clear: strip ~10 cm left"), ("p13", "20261116_232408", "OOD", "mild: strip ~5 cm left, charger ~4 cm toward robot"),
       ("p14", "20261116_233237", "OOD", "near A: charger ~5 cm toward robot (like B0 main p18-p20)"), ("p16", "20261116_233700", "OOD", "near A"),
       ("p17", "20261116_233919", "OOD", "mild: charger ~5 cm lateral, strip slightly rotated"), ("p20b", "20261116_235012", "OOD", "near A"),
       ("p24", "20261117_000055", "OOD", "mild: charger ~5 cm lateral"), ("p25", "20261117_000501", "OOD", "near A"), ("p26", "20261117_000829", "OOD", "near A"),
       ("p27", "20261117_001212", "OOD", "mild: strip ~6 cm left"), ("p29", "20261117_001901", "OOD", "near A"),
       ("p32", "20261117_003103", "OOD", "mild; same layout as p32_b0"), ("p33", "20261117_003327", "OOD", "clear: charger ~11 cm toward robot; same as p33_b0"),
       ("p34", "20261117_004609", "OOD", "clear: charger ~10 cm toward centre; same as p34_b0"), ("p35", "20261117_004926", "OOD", "clear: charger off; same as p35_b0")]
for t, r, cat, note in PFR:
    corr = {"p29": "client verdict g, operator corrected to f", "p20b": "operator label p20_pfr repeated; renamed p20b"}.get(t, "")
    T.append(("P-FR", t, f"pfr_rollout/{r}", cat, "f" if t == "p29" else None, note, corr))
for t, r in (("p11", "231659"), ("p12", "231913"), ("p13", "232657"), ("p14", "232923")):
    T.append(("P-FT", t, f"pft_rollout/20261116_{r}", "pilot (stopped after 4)", None, "B0/B1 p11-p14 layouts re-created", ""))

rows = []
for m, t, run, cat, vo, note, corr in T:
    d = f"{H}/{run}"; ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    r = [e for e in ev if e["kind"] == "result"]; r = r[-1] if r else {}
    bl = [e for e in ev if e["kind"] == "block"]
    stops = [e["stop"] for e in bl if e.get("stop") and e["stop"] != "paused"]
    lat = round(1e3 * S.median([e["latency_s"] for e in bl])) if bl else ""
    v = vo or r.get("verdict", "")
    ts = os.path.basename(run)
    rows.append(dict(model=m, trial=t, category=cat, success=int(v == "g"), verdict=v, client_verdict=r.get("verdict", ""),
                     reached=json.dumps(r.get("reached") or {}), duration_s=round(r.get("steps", 0) * 0.04), latency_ms_p50=lat,
                     safety_stop=stops[0][:120] if stops else "", layout_note=note, correction=corr, run=run, date=ts[:8]))
    shutil.copy(d + "/blocks/0000_cam_high.jpg", f"{OUT}/start_frames/{m}_{t}_{ts}.jpg")
    shutil.copy(d + "/events.jsonl", f"{OUT}/events/{m}_{t}_{ts}.events.jsonl")
with open(f"{OUT}/trials.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
shutil.copy(f"{H}/verdict_corrections.tsv", f"{OUT}/verdict_corrections_1117.tsv")
for m in ("B0", "B1", "P-FR", "P-FT"):
    for c in ("in-domain", "OOD", "pilot (stopped after 4)"):
        x = [r for r in rows if r["model"] == m and r["category"] == c]
        if x: print(m, c, f"{sum(r['success'] for r in x)}/{len(x)}", "median s (success)", S.median([r["duration_s"] for r in x if r["success"]] or [0]))
print("rows", len(rows))
