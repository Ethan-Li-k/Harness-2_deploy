# read-only: draw every tested start layout (charger + strip) per model on one head-camera base frame, green = success, red = fail
# ID = filled, OOD = outline. Frames from other days are aligned to the base by table-plane SIFT homography (layout_check.align).
import os, sys, cv2, numpy as np
sys.path.insert(0, os.path.expanduser("~/exact_deploy"))
from layout_check import white, align
R = os.path.expanduser("~/exact_deploy/runs")
BASE = f"{R}/pfr_rollout/20261116_235816/blocks/0000_cam_high.jpg"
# (label, run dir, verdict, ID?)  verdicts = operator verdicts with corrections (p13_b0 -> f 11-14; p29_pfr -> f 11-17)
B0 = [("p11", "b0_rollout/20261114_000226", "f", 1), ("p12", "b0_rollout/20261114_000752", "f", 1), ("p13", "b0_rollout/20261114_001801", "f", 1),
      ("p14", "b0_rollout/20261114_002056", "f", 1), ("p15", "b0_rollout/20261114_003212", "g", 1), ("p16", "b0_rollout/20261114_004658", "f", 1),
      ("p17", "b0_rollout/20261114_005819", "g", 1), ("p18", "b0_rollout/20261114_010316", "g", 1), ("p19", "b0_rollout/20261114_011209", "g", 1),
      ("p20", "b0_rollout/20261114_011527", "f", 1),
      ("p21", "b0_rollout/20261114_012745", "g", 0), ("p22", "b0_rollout/20261114_013115", "f", 0), ("p23", "b0_rollout/20261114_014634", "f", 0),
      ("p24", "b0_rollout/20261114_014833", "f", 0), ("p25", "b0_rollout/20261114_020005", "f", 0), ("p26", "b0_rollout/20261114_020747", "f", 0),
      ("p27", "b0_rollout/20261114_021248", "f", 0), ("p28", "b0_rollout/20261114_021629", "g", 0), ("p29", "b0_rollout/20261114_022835", "g", 0),
      ("p30", "b0_rollout/20261114_023127", "g", 0),
      ("p32", "b0_rollout/20261117_003633", "f", 0), ("p33", "b0_rollout/20261117_003432", "f", 0), ("p34", "b0_rollout/20261117_004244", "g", 0),
      ("p35", "b0_rollout/20261117_005341", "f", 0), ("p36", "b0_rollout/20261117_004016", "f", 0)]
B1 = [("p11", "b1_rollout/20261113_235903", "g", 1), ("p12", "b1_rollout/20261114_001018", "g", 1), ("p13", "b1_rollout/20261114_001439", "g", 1),
      ("p14", "b1_rollout/20261114_002501", "f", 1), ("p15", "b1_rollout/20261114_002914", "g", 1), ("p16", "b1_rollout/20261114_005008", "g", 1),
      ("p17", "b1_rollout/20261114_005413", "g", 1), ("p18", "b1_rollout/20261114_010631", "g", 1), ("p19", "b1_rollout/20261114_010931", "g", 1),
      ("p20", "b1_rollout/20261114_011914", "g", 1),
      ("p21", "b1_rollout/20261114_012515", "g", 0), ("p22", "b1_rollout/20261114_013921", "f", 0), ("p23", "b1_rollout/20261114_014303", "f", 0),
      ("p24", "b1_rollout/20261114_015335", "g", 0), ("p25", "b1_rollout/20261114_015644", "f", 0), ("p26", "b1_rollout/20261114_020900", "f", 0),
      ("p27", "b1_rollout/20261114_020959", "g", 0), ("p28", "b1_rollout/20261114_021957", "f", 0), ("p29", "b1_rollout/20261114_022354", "g", 0),
      ("p30", "b1_rollout/20261114_023421", "g", 0)]
PFR = [("p12", "20261116_232154", "g", 1), ("p15", "20261116_233446", "g", 1), ("p18", "20261116_234019", "g", 1), ("p19", "20261116_234335", "g", 1),
       ("p20", "20261116_234624", "g", 1), ("p21", "20261116_235319", "g", 1), ("p22", "20261116_235631", "f", 1), ("p23", "20261116_235816", "g", 1),
       ("p28", "20261117_001509", "f", 1), ("p31", "20261117_002545", "g", 1),
       ("p11", "20261116_231408", "g", 0), ("p13", "20261116_232408", "f", 0), ("p14", "20261116_233237", "f", 0), ("p16", "20261116_233700", "g", 0),
       ("p17", "20261116_233919", "f", 0), ("p20b", "20261116_235012", "f", 0), ("p24", "20261117_000055", "f", 0), ("p25", "20261117_000501", "g", 0),
       ("p26", "20261117_000829", "g", 0), ("p27", "20261117_001212", "g", 0), ("p29", "20261117_001901", "f", 0), ("p32", "20261117_003103", "g", 0),
       ("p33", "20261117_003327", "f", 0), ("p34", "20261117_004609", "g", 0), ("p35", "20261117_004926", "f", 0)]
PFR = [(a, "pfr_rollout/" + b, c, d) for a, b, c, d in PFR]
extra = sys.argv[1:]  # optional "label:run:verdict" B1 OOD additions (today)
for x in extra:
    a, b, c = x.split(":"); B1.append((a, "b1_rollout/" + b, c, 0))
base = cv2.imread(BASE)
G, RD = (40, 170, 40), (40, 40, 220)

def white2(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = (hsv[..., i].astype(int) for i in range(3))
    m = ((V > 215) & ((S < 35) | ((H >= 70) & (H <= 120) & (S < 110)))).astype(np.uint8) * 255
    m[:100] = 0; m[330:] = 0   # layout_check cuts at row 130, which drops strips at the back edge of the table
    m[warped_valid == 0] = 0
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

warped_valid = None
def blobs(warped):
    m = white2(warped)
    m[:, :8] = 0  # drop the cord leaving the frame edge
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if st[i][4] > 60]
    keep = sorted(keep, key=lambda i: -st[i][4])
    strip = next((i for i in keep if st[i][4] > 350 and st[i][0] + st[i][2] < 330 and max(st[i][2], st[i][3]) > 60), None)
    chg = next((i for i in keep if i != strip and 10 <= st[i][2] <= 50 and 10 <= st[i][3] <= 50 and st[i][0] > 300), None)
    return lab, strip, chg, cen

def draw(name, L):
    global warped_valid
    g = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(g, 0.55, np.full_like(g, 255), 0.45, 0)
    fill = out.copy(); notes = []
    for lab_, run, v, idd in L:
        f = f"{R}/{run}/blocks/0000_cam_high.jpg"
        if not os.path.exists(f): notes.append(f"{lab_}: no frame"); continue
        cur = cv2.imread(f)
        try:
            h, inl, nm = align(base, cur)
        except SystemExit as e:
            notes.append(f"{lab_}: align fail {e}"); continue
        w = cv2.warpPerspective(cur, h, (base.shape[1], base.shape[0]))
        warped_valid = cv2.warpPerspective(np.full(cur.shape[:2], 255, np.uint8), h, (base.shape[1], base.shape[0]))
        lab, s, c, cen = blobs(w)
        col = G if v == "g" else RD
        for i, tag in ((s, "strip"), (c, "chg")):
            if i is None: notes.append(f"{lab_}: no {tag}"); continue
            mk = (lab == i).astype(np.uint8)
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if idd: cv2.drawContours(fill, cs, -1, col, -1)
            cv2.drawContours(out, cs, -1, col, 1 if not idd else 1, cv2.LINE_AA)
        print(name, lab_, v, "ID" if idd else "OOD", "inl", inl,
              "strip", None if s is None else tuple(int(x) for x in cen[s]), "chg", None if c is None else tuple(int(x) for x in cen[c]))
    out = cv2.addWeighted(fill, 0.45, out, 0.55, 0)
    big = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for lab_, run, v, idd in L:   # labels on the 2x image so text stays sharp
        f = f"{R}/{run}/blocks/0000_cam_high.jpg"
        if not os.path.exists(f): continue
        try: h, _, _ = align(base, cv2.imread(f))
        except SystemExit: continue
        warped_valid = cv2.warpPerspective(np.full(base.shape[:2], 255, np.uint8), h, (base.shape[1], base.shape[0]))
        lab, s_, c, cen = blobs(cv2.warpPerspective(cv2.imread(f), h, (base.shape[1], base.shape[0])))
        col = (20, 120, 20) if v == "g" else (30, 30, 200)
        for i in (s_, c):
            if i is None: continue
            x, y = int(cen[i][0] * 2), int(cen[i][1] * 2)
            cv2.circle(big, (x, y), 3, col, -1, cv2.LINE_AA)
            cv2.putText(big, lab_[1:], (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    nid = [x for x in L if x[3]]; nood = [x for x in L if not x[3]]
    sid = sum(x[2] == "g" for x in nid); sood = sum(x[2] == "g" for x in nood)
    bar = np.full((90, big.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{name}: in-domain {sid}/{len(nid)}   OOD {sood}/{len(nood)}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(bar, "green = success, red = fail; filled = in-domain, outline = OOD; number = trial id", (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    img = np.vstack([bar, big])
    p = f"{R}/layout_check/tested_{name}.jpg"; cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 92]); print("wrote", p, notes)

for name, L in (("B0", B0), ("B1", B1), ("P-FR", PFR)):
    draw(name, L)
