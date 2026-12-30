"""T039 T1 KPNet (zero-shot InsertKey): trained ONLY on simulator frames from successful handovers (official RoboDojo scene and
cameras), for real deployment behind zs camadapt (real wrist image -> official sim wrist camera model).

Data   : receiver-wrist frames recorded after a successful A3 handover in the simulator (key in the receiving hand, <= 4 cm from
         the TCP), carry + A4 phases: lzk5090 insertkey-a4kp-20261107 runs/{a4tframes,lsf,lsf2,rsf} as indexed by
         runs/kpft/v6r/ds/records.jsonl (8 keypoints = sim truth pose x CAD, left receiver mirrored). 326 episodes, 14017 frames.
Split  : episode held out iff crc32(ep) % 8 == 0 (same split as kpft v6r, so a v6r init never saw the held-out episodes).
Subset : --eps N  = N training episodes (stratified by source group, seed 0), --stride k = every k-th frame of an episode.
Aug    : sim2real for camadapt input (--aug real): the real camera's coverage mask in the sim image (points outside -> invisible),
         small affine jitter (calibration / mount error), hue / saturation / grey (prints are grey; sim key white, lock copper),
         brightness / contrast / gamma, blur, noise, JPEG. --aug cj = the simulator recipe (ColorJitter only, ablation).
Eval   : held-out near-lock frames (tip -5..45 mm above the lock top, lateral < 20 mm) twice: clean, and "real-like" (mask + grey
         recolour + blur + noise + JPEG, fixed seed). Best checkpoint = lowest real-like near median px.
  python kpt1.py masks --zs <zs src dir> --calib calibration_v3.1.json --out masks.npz
  python kpt1.py train --recs records.jsonl --root <frames root> --masks masks.npz --out run/kp.pt --init kp8-rw.pt --eps 32 --iters 6000 --gpu 0
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREFIX = "/lizekai/RSIws/experiments/insertkey-a4kp-20261107/runs/"
W, H = 640, 480


def group(ep):
    return "lsf2" if ep.startswith("lsf-2") else "rsf" if ep.startswith("lsf-r") else "lsf" if ep.startswith("lsf") else "a4t"


def near(r):
    return -5 <= r["above_mm"] <= 45 and r["lat_mm"] < 20


def heldout(ep):
    return zlib.crc32(ep.encode()) % 8 == 0


def load(recs, root):
    R = [json.loads(l) for l in open(recs)]
    for r in R:
        r["path"] = str(Path(root) / r["path"][len(PREFIX):]) if r["path"].startswith(PREFIX) else r["path"]
    if os.environ.get("KPT1_EXIST"):          # smoke tests while the frames are still being copied
        R = [r for r in R if os.path.isfile(r["path"])]
    return R


def pick(R, n_eps, stride, seed=0):
    tr = [r for r in R if not heldout(r["ep"])]
    eps = sorted({(group(r["ep"]), r["ep"]) for r in tr})
    if n_eps and n_eps < len(eps):
        rng = random.Random(seed)
        by = {}
        for g, e in eps:
            by.setdefault(g, []).append(e)
        for g in by:
            rng.shuffle(by[g])
        tot = len(eps)
        quota = {g: max(1, round(n_eps * len(v) / tot)) for g, v in by.items()}
        while sum(quota.values()) > n_eps:
            quota[max(quota, key=quota.get)] -= 1
        keep = {e for g, v in by.items() for e in v[:quota[g]]}
        tr = [r for r in tr if r["ep"] in keep]
    if stride > 1:
        out, cnt = [], {}
        for r in sorted(tr, key=lambda r: (r["ep"], r["step"])):
            c = cnt.get(r["ep"], 0)
            if c % stride == 0:
                out.append(r)
            cnt[r["ep"]] = c + 1
        tr = out
    return tr


# ---------------------------------------------------------------- masks (real coverage in the sim wrist image)
def cmd_masks(a):
    sys.path.insert(0, str(Path(a.zs).resolve().parent))
    from zs.camadapt import build_all
    ad = build_all(a.calib)
    mr = ad["cam_right_wrist"].valid.astype(np.uint8)
    ml = ad["cam_left_wrist"].valid.astype(np.uint8)
    # right receiver = native right wrist; left receiver frames are mirrored (look like a right wrist) -> flipped left mask
    np.savez_compressed(a.out, right=mr, left_mirrored=ml[:, ::-1].copy())
    print(json.dumps({"right_cov": float(mr.mean()), "left_cov": float(ml.mean()),
                      "right_rows": [int(np.where(mr.any(1))[0].min()), int(np.where(mr.any(1))[0].max())],
                      "right_cols": [int(np.where(mr.any(0))[0].min()), int(np.where(mr.any(0))[0].max())]}))


# ---------------------------------------------------------------- augmentation
def affine(rng, strength=1.0):
    s = 1 + rng.uniform(-0.08, 0.08) * strength
    th = math.radians(rng.uniform(-3, 3) * strength)
    tx, ty = rng.uniform(-18, 18) * strength, rng.uniform(-18, 18) * strength
    c, si = math.cos(th) * s, math.sin(th) * s
    cx, cy = W / 2, H / 2
    M = np.array([[c, -si, cx - c * cx + si * cy + tx], [si, c, cy - si * cx - c * cy + ty]], np.float32)
    return M


def photometric(img, rng, grey_bias=False):
    """img uint8 RGB -> uint8 RGB."""
    import cv2
    x = img.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    if grey_bias or rng.random() < 0.6:
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(0, 360)) % 360
    sat = rng.uniform(0.0, 0.5) if grey_bias else rng.uniform(0.0, 1.4)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.2:
        x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    x = x * rng.uniform(0.6, 1.4) + rng.uniform(-0.15, 0.15)
    m = x.mean()
    x = (x - m) * rng.uniform(0.6, 1.4) + m
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
    x = x * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)     # white balance
    out = np.clip(x * 255, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.3, 1.5))
    if rng.random() < 0.5:
        out = np.clip(out.astype(np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 6), out.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 95)])
        out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return out


def real_like(img, uv, vis, mask, rng, geo=True, mask_p=1.0, grey_bias=False):
    """The full sim2real view: (affine) -> photometric -> real-coverage mask. Returns img, uv, vis."""
    import cv2
    uv = np.asarray(uv, np.float32).copy()
    vis = np.asarray(vis, np.float32).copy()
    if geo:
        M = affine(rng)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        uv = uv @ M[:, :2].T + M[:, 2]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        vis = vis * inside
    img = photometric(img, rng, grey_bias)
    if mask is not None and rng.random() < mask_p:
        img = img * mask[..., None]
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        vis = vis * mask[vi, ui]
    return img, uv, vis


# ---------------------------------------------------------------- dataset
def make_ds(R, masks, mode, seed=0):
    import cv2
    import torch

    class DS(torch.utils.data.Dataset):
        def __len__(s):
            return len(R)

        def __getitem__(s, i):
            r = R[i]
            img = cv2.cvtColor(cv2.imread(r["path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            uv, vis = np.asarray(r["uv"], np.float32), np.asarray([float(v) for v in r["vis"]], np.float32)
            m = masks["left_mirrored" if r["giver"] == "right" else "right"] if masks is not None else None
            if mode == "real":
                rng = random.Random((seed * 1000003 + i * 7919 + int(time.time() * 1e6)) & 0xFFFFFFFF)
                img, uv, vis = real_like(img, uv, vis, m, rng, geo=True, mask_p=0.85)
            elif mode == "cj":
                rng = random.Random((i * 7919 + int(time.time() * 1e6)) & 0xFFFFFFFF)
                x = img.astype(np.float32) * rng.uniform(0.7, 1.3)
                img = np.clip((x - x.mean()) * rng.uniform(0.7, 1.3) + x.mean(), 0, 255).astype(np.uint8)
            elif mode == "eval_real":          # deterministic real-like view for evaluation
                rng = random.Random(1234 + i)
                img, uv, vis = real_like(img, uv, vis, m, rng, geo=False, mask_p=1.0, grey_bias=True)
            x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
            x = (x - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            return x, torch.from_numpy(uv), torch.from_numpy(vis)
    return DS()


def evaluate(net, dl, dev):
    import torch
    net.eval()
    errs = {k: [] for k in range(8)}
    vacc = []
    with torch.no_grad():
        for x, uv, vis in dl:
            p, vl, _ = net(x.to(dev))
            p, vv = p.cpu().numpy(), torch.sigmoid(vl).cpu().numpy()
            for pp, u, v, q in zip(p, uv.numpy(), vis.numpy(), vv):
                for k in range(8):
                    vacc.append((q[k] >= .5) == bool(v[k] > .5))
                    if v[k] > .5:
                        errs[k].append(float(np.linalg.norm(pp[k] - u[k])))
    net.train()
    allk = [e for k in errs for e in errs[k]]
    f = lambda a, q: round(float(np.percentile(a, q)), 3) if a else None   # noqa: E731
    return dict(px_med=f(allk, 50), px_p90=f(allk, 90), tip_med=f(errs[0], 50), hole_med=f(errs[5], 50),
                key_med=f([e for k in range(5) for e in errs[k]], 50), lock_med=f([e for k in range(5, 8) for e in errs[k]], 50),
                vis_acc=round(float(np.mean(vacc)), 4) if vacc else None, n=len(allk))


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(Path(a.kpnet3).parent))
    import kpnet3
    R = load(a.recs, a.root)
    masks = dict(np.load(a.masks)) if a.masks else None
    tr = pick(R, a.eps, a.stride)
    dv = [r for r in R if heldout(r["ep"]) and near(r)]
    if a.dev_max and len(dv) > a.dev_max:
        dv = sorted(dv, key=lambda r: zlib.crc32((r["ep"] + str(r["step"])).encode()))[:a.dev_max]
    w = [(a.w_near if near(r) else 1.0) for r in tr]
    info = dict(train_frames=len(tr), train_eps=len({r["ep"] for r in tr}), train_near=sum(near(r) for r in tr),
                dev_frames=len(dv), dev_eps=len({r["ep"] for r in dv}), groups={g: len({r["ep"] for r in tr if group(r["ep"]) == g}) for g in ("a4t", "lsf", "lsf2", "rsf")})
    print(json.dumps(dict(setup=info, args=vars(a))), flush=True)
    dev = torch.device(f"cuda:{a.gpu}")
    torch.manual_seed(0)
    random.seed(0)
    net = kpnet3.KPNet(pretrained=False, nk=8).to(dev)
    sd = torch.load(a.init, map_location="cpu")
    net.load_state_dict(sd["state"])
    sampler = torch.utils.data.WeightedRandomSampler(w, a.iters * a.bs, replacement=True)
    dl = torch.utils.data.DataLoader(make_ds(tr, masks, a.aug), batch_size=a.bs, sampler=sampler, num_workers=a.nw, drop_last=True,
                                     persistent_workers=False, prefetch_factor=4)
    mk = lambda mode: torch.utils.data.DataLoader(make_ds(dv, masks, mode), batch_size=32, shuffle=False, num_workers=a.nw)  # noqa: E731
    dl_clean, dl_real = mk("none"), mk("eval_real")
    bb = [p for n, p in net.named_parameters() if n.split(".")[0] in ("stem", "l1", "l2", "l3", "l4")]
    hd = [p for n, p in net.named_parameters() if n.split(".")[0] not in ("stem", "l1", "l2", "l3", "l4")]
    opt = torch.optim.AdamW([dict(params=bb, lr=a.lr_bb), dict(params=hd, lr=a.lr)], weight_decay=1e-4)
    warm = max(1, a.iters // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.iters - warm))))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log, best, it, tl, t0 = [], None, 0, 0.0, time.time()
    ev0 = dict(it=0, clean=evaluate(net, dl_clean, dev), real=evaluate(net, dl_real, dev))
    log.append(ev0)
    print(json.dumps(ev0), flush=True)
    for x, uv, vis in dl:
        x, uv, vis = x.to(dev, non_blocking=True), uv.to(dev), vis.to(dev)
        p, vl, _ = net(x)
        loss = ((p - uv).abs().sum(-1) * vis).sum() / vis.sum().clamp(min=1) + F.binary_cross_entropy_with_logits(vl, vis)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        it += 1
        tl += float(loss)
        if it % a.eval_every == 0 or it == a.iters:
            rec = dict(it=it, loss=round(tl / a.eval_every, 3), s_per_it=round((time.time() - t0) / it, 3),
                       clean=evaluate(net, dl_clean, dev), real=evaluate(net, dl_real, dev))
            tl = 0.0
            log.append(rec)
            print(json.dumps(rec), flush=True)
            score = rec["real"]["px_med"]
            meta = dict(nk=8, log=log, it=it, setup=info, args=vars(a), heldout_rule="crc32(ep)%8==0",
                        train_eps=sorted({r["ep"] for r in tr}), recipe="kpt1 (T039): sim-only frames from successful handovers, sim2real aug for camadapt")
            if best is None or score <= best:
                best = score
                torch.save(dict(state=net.state_dict(), **meta), out)
            torch.save(dict(state=net.state_dict(), **meta), out.with_name(out.stem + "_last.pt"))
        if it >= a.iters:
            break
    print(json.dumps(dict(done=True, best_real_px_med=best, minutes=round((time.time() - t0) / 60, 1))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["masks", "train"])
    ap.add_argument("--zs")
    ap.add_argument("--calib")
    ap.add_argument("--recs")
    ap.add_argument("--root")
    ap.add_argument("--masks", default=None)
    ap.add_argument("--kpnet3", default=str(HERE / "h200" / "kpnet3.py"))
    ap.add_argument("--init")
    ap.add_argument("--out")
    ap.add_argument("--eps", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--aug", default="real", choices=["real", "cj", "none"])
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-bb", type=float, default=1e-4)
    ap.add_argument("--w-near", type=float, default=6.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--dev-max", type=int, default=1500)
    ap.add_argument("--nw", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    {"masks": cmd_masks, "train": cmd_train}[a.cmd](a)
