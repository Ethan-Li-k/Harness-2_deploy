"""EXACT 11-14 (decision_log 01:5x advisor): 'o' retrace hang when a sent command is beyond an official joint limit. Our clients only."""
import shutil, sys
OLD_LOOP = '''    for w in waypoints:
        goal = np.asarray(w, np.float64).copy()
        goal[list(GRIPS)] = 1.0
        while np.abs(goal[joints] - last[joints]).max() > 1e-4:
            if keys.pause.is_set():
                last = hold(node, last)
                if keys.ask("paused: c = continue returning, q = stop here", "cq") == "q":
                    run.event("return_end", status="operator_stop")
                    return False
                keys.pause.clear()
            qm, _, fault, _, _ = node.snapshot()
            if fault:
                print(f"hardware fault: {fault}")
                run.event("return_end", status="fault", fault=fault)
                return False
            cmd, _ = back.apply(goal, qm, last)
            viol = kin.violations(cmd, qm, last)
            if viol:
                last = hold(node, last)
                print("return stopped by the clearance check: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol))
                run.event("return_end", status="clearance", why=[list(v) for v in viol])
                return False
            node.publish(cmd)
            last = cmd
            time.sleep(1 / PUBLISH_HZ)
'''
NEW_LOOP = '''    for wi, w in enumerate(waypoints):
        goal = np.asarray(w, np.float64).copy()
        goal[list(GRIPS)] = 1.0
        best, t_best = np.inf, time.monotonic()  # EXACT 11-14: no-progress watchdog
        while np.abs(goal[joints] - last[joints]).max() > 1e-4:
            if keys.pause.is_set():
                last = hold(node, last)
                if keys.ask("paused: c = continue returning, q = stop here", "cq") == "q":
                    run.event("return_end", status="operator_stop")
                    return False
                keys.pause.clear()
                best, t_best = np.inf, time.monotonic()  # EXACT 11-14
            qm, _, fault, _, _ = node.snapshot()
            if fault:
                print(f"hardware fault: {fault}")
                run.event("return_end", status="fault", fault=fault)
                return False
            cmd, notes = back.apply(goal, qm, last)  # EXACT 11-14: notes kept for the no-progress report
            viol = kin.violations(cmd, qm, last)
            if viol:
                last = hold(node, last)
                print("return stopped by the clearance check: " + "; ".join(f"{ARM_NAMES[j]} {why}" for j, why in viol))
                run.event("return_end", status="clearance", why=[list(v) for v in viol])
                return False
            node.publish(cmd)
            last = cmd
            # EXACT 11-14: the command must keep approaching the waypoint; RETURN_STALL_S without progress -> stop (never loop forever)
            d = float(np.abs(goal[joints] - last[joints]).max())
            if d < best - 1e-5:
                best, t_best = d, time.monotonic()
            elif time.monotonic() - t_best > RETURN_STALL_S:
                last = hold(node, last)
                j = int(joints[np.argmax(np.abs(goal[joints] - cmd[joints]))])
                arm, jn = (0, j) if j < 7 else (1, j - 7)
                print(f"retrace made no progress for {RETURN_STALL_S:g} s at waypoint {wi + 1}/{len(waypoints)}: {ARM_NAMES[arm]} J{jn + 1}"
                      f" goal {goal[j]:.4f} command {cmd[j]:.4f} measured {qm[j]:.4f} rad ({', '.join(notes) or 'no filter note'})."
                      " Stopped, the arms hold. HOME with EVA: bash robodojo/student_test.sh home", flush=True)
                run.event("return_end", status="no_progress", waypoint=wi, of=len(waypoints), joint=j, goal=goal, cmd=cmd, meas=qm,
                          notes=notes, stall_s=RETURN_STALL_S)
                return False
            time.sleep(1 / PUBLISH_HZ)
'''
REPS = [
    ('STOP_CHOICES = MILESTONES + ',
     'RETURN_STALL_S = 3.0       # EXACT 11-14: a retrace whose command stops approaching its waypoint for this long is stopped\n'
     'STOP_CHOICES = MILESTONES + '),
    ('''    waypoints.append(start)
    run.event("return_start", waypoints=len(waypoints))
''',
     '''    waypoints.append(start)
    # EXACT 11-14 (decision_log 01:5x): every goal inside the official joint limits. A command sent beyond a limit (left J4 1.571488 >
    # 1.570796, p22_b0) is clipped by the node, and TickFilter caps the command at max(limit, measured), so that goal was never
    # reached and the loop below waited forever (no motion, no fault, no prompt).
    lim = back.limits
    clipped = 0
    for i, w in enumerate(waypoints):
        w = np.asarray(w, np.float64).copy()
        for idx in ARM_JOINTS:
            c = np.clip(w[idx], lim[:, 0], lim[:, 1])
            clipped += int(np.any(c != w[idx]))
            w[idx] = c
        waypoints[i] = w
    start = waypoints[-1]
    run.event("return_start", waypoints=len(waypoints), clipped_to_limits=clipped)
'''),
    (OLD_LOOP, NEW_LOOP),
]
for f in sys.argv[1:]:
    s = open(f).read()
    for a, b in REPS:
        assert s.count(a) == 1, (f, a[:70], s.count(a))
    shutil.copy2(f, f + ".bak-retrace1114")
    for a, b in REPS:
        s = s.replace(a, b)
    open(f, "w").write(s)
    print("patched", f)
