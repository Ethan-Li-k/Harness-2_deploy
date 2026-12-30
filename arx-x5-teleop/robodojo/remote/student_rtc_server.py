"""Student inference service with real-time chunking (RTC; Black, Galliker, Levine 2025, "Real-Time Execution of
Action Chunking Flow Policies"), openpi venv on lzk5090 (copied next to common.py, deploy/student/).

Plain request (as student_server.py): npz {images (3,224,224,3) uint8 [cam_high, left, right], state (14,)}
  -> npy (50,14) absolute native joint targets + grippers.
RTC request: the same plus
  prev (50,14) float32: the previous chunk (absolute, same frame as the reply) aligned to this one, i.e.
       prev[i] = old_chunk[i + s] for i < 50 - s (the rest is ignored),
  d (int): actions that run while this inference is in flight (frozen to prev, weight 1),
  s (int): actions of the old chunk executed when this inference started (weight 0 from 50 - s on),
  beta (float, optional, default 5): guidance weight cap.
The previous chunk goes through the policy's own input transforms (AlohaInputs, DeltaActions w.r.t. this state,
Normalize, pad) into model space; each of the flow-matching steps adds the PiGDM guidance toward it with the
soft mask of the paper (eq. 5).

    python rtc_server.py --trained <ckpt.npz> --port 26521 --ready <file> [--self-test <blocks dir>]
"""
import argparse
import io
import json
import os
import sys
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import einops
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models.pi0 import make_attn_mask  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402

H = CM.HORIZON
NATIVE = 14


def rtc_weights(d: int, s: int, horizon: int = H) -> np.ndarray:
    """Soft mask (paper eq. 5): 1 for i < d, c_i (e^c_i - 1)/(e - 1) for d <= i < H - s, 0 after;
    c_i = (H - s - i) / (H - s - d + 1)."""
    i = np.arange(horizon, dtype=np.float64)
    w = np.zeros(horizon)
    w[:d] = 1.0
    end = horizon - s
    mid = (i >= d) & (i < end)
    c = (end - i[mid]) / (end - d + 1)
    w[mid] = c * (np.exp(c) - 1) / (np.e - 1)
    return w


def _rtc_sample(self, rng, observation, prev, weights, beta, *, num_steps=10, noise=None):
    """Pi0.sample_actions with RTC guidance. openpi time: t = 1 noise -> t = 0 actions, x_{t+dt} = x_t + dt v,
    v ~ noise - actions; paper time tau = 1 - t, v_paper = -v. Denoised estimate A1 = x_t - t v(x_t);
    guided v' = v - k J^T (W (prev - A1)), k = min(beta, (1 - tau) / (tau r^2)), r^2 = (1-tau)^2/(tau^2+(1-tau)^2).
    prev, weights: (b, ah, ad) in model space (weights 0 on padded dims)."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def velocity(x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size))
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        pmask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([pmask, suffix_attn_mask], axis=-1)
        pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens], mask=full_attn_mask, positions=pos, kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond])
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    def step(carry):
        x_t, time = carry

        def denoised(x):
            v = velocity(x, time)
            return x - time * v, v

        a1, vjp_fn, v_t = jax.vjp(denoised, x_t, has_aux=True)
        err = weights * (prev - a1)
        (g,) = vjp_fn(err.astype(a1.dtype))
        tau = 1.0 - time
        r2 = (1.0 - tau) ** 2 / (tau ** 2 + (1.0 - tau) ** 2)
        k = jnp.where(tau > 1e-6, jnp.minimum(beta, (1.0 - tau) / (jnp.maximum(tau, 1e-6) * r2 + 1e-12)), beta)
        return x_t + dt * (v_t - k * g), time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


class RTCPolicy:
    def __init__(self, trained, num_steps=10):
        self.policy = CM.build_policy(trained or None, num_steps=num_steps)
        self.num_steps = num_steps
        model = self.policy._model
        self.ad = model.action_dim
        self._rtc = nnx_utils.module_jit(types.MethodType(_rtc_sample, model), static_argnames=("num_steps",))
        self._rng = jax.random.key(1)

    def plain(self, images, state):
        act = np.asarray(self.policy.infer(CM.obs_dict(images, state))["actions"])[:, :NATIVE]
        assert np.isfinite(act).all()
        return act

    def to_model(self, images, state, chunk_abs):
        """Absolute native chunk (H, 14) -> model space (H, ad) w.r.t. ``state`` (the training input pipeline)."""
        obs = CM.obs_dict(images, state)
        obs["actions"] = np.asarray(chunk_abs, np.float32).copy()
        return np.asarray(self.policy._input_transform(obs)["actions"])

    def from_model(self, state_model, x):
        return np.asarray(self.policy._output_transform({"state": state_model, "actions": np.asarray(x)})["actions"])[:, :NATIVE]

    def rtc(self, images, state, prev_abs, d, s, beta=5.0, noise=None):
        obs = CM.obs_dict(images, state)
        obs["actions"] = np.asarray(prev_abs, np.float32).copy()
        inputs = self.policy._input_transform(obs)
        prev = inputs.pop("actions")
        w = np.zeros((H, self.ad), np.float32)
        w[:, :NATIVE] = rtc_weights(int(d), int(s))[:, None]
        state_model = inputs["state"]
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        self._rng, rng = jax.random.split(self._rng)
        x0 = self._rtc(rng, _model.Observation.from_dict(batch), jnp.asarray(prev)[None], jnp.asarray(w)[None],
                       jnp.float32(beta), num_steps=self.num_steps,
                       noise=None if noise is None else jnp.asarray(noise)[None])
        act = self.from_model(state_model, np.asarray(x0[0]))
        assert np.isfinite(act).all()
        return act


def self_test(P: RTCPolicy, blocks: Path):
    """Offline checks on recorded real blocks (images224, state, chunk per inference; consecutive blocks are
    5 sim steps apart): transform round trip, RTC with zero weights == plain sampling (same noise), and the
    chunk-to-chunk jump with / without RTC."""
    fs = sorted(blocks.glob("[0-9][0-9][0-9][0-9].npz"))
    z = [dict(np.load(f)) for f in fs]
    im, st = z[0]["images224"], z[0]["state"].astype(np.float32)
    a = P.plain(im, st)
    m = P.to_model(im, st, a)
    sm = P.policy._input_transform(CM.obs_dict(im, st))["state"]   # the transforms work in place: fresh dicts
    back = P.from_model(sm, m)
    print(f"round trip |chunk - from_model(to_model(chunk))| max {np.abs(back - a).max():.2e}")
    noise = np.asarray(jax.random.normal(jax.random.key(7), (H, P.ad)), np.float32)
    p_plain = np.asarray(P.policy.infer(CM.obs_dict(im, st), noise=noise)["actions"])[:, :NATIVE]
    p_rtc0 = P.rtc(im, st, a, d=0, s=H, noise=noise)   # all weights 0
    print(f"RTC with zero weights vs plain, same noise: max diff {np.abs(p_plain - p_rtc0).max():.2e}")
    for f in (P.plain, lambda i, s_: P.rtc(i, s_, a, 0, H)):
        f(im, st)
    t0 = time.monotonic(); [P.plain(im, st) for _ in range(5)]; tp = (time.monotonic() - t0) / 5
    t0 = time.monotonic(); [P.rtc(im, st, a, 3, 5) for _ in range(5)]; tr = (time.monotonic() - t0) / 5
    print(f"latency plain {tp * 1000:.0f} ms, RTC {tr * 1000:.0f} ms")
    S, D = 5, 3
    j = np.r_[0:6, 7:13]
    cases = []
    for n in range(len(z) - 1):
        old = z[n]["chunk"]
        im1, st1 = z[n + 1]["images224"], z[n + 1]["state"].astype(np.float32)
        prev = np.concatenate([old[S:], np.repeat(old[-1:], S, axis=0)])
        cases.append((im1, st1, prev, P.plain(im1, st1)))

    def report(name, news):
        fr = [np.abs(nw[:D][:, j] - pv[:D][:, j]) for (_, _, pv, _), nw in zip(cases, news)]
        sw = [np.abs(nw[D][j] - pv[D][j]) for (_, _, pv, _), nw in zip(cases, news)]
        far = [np.abs(nw[15:25][:, j] - pl[15:25][:, j]).mean() for (_, _, _, pl), nw in zip(cases, news)]
        print(f"  {name:10s} frozen rows |new - prev|: median of max {np.median([f.max() for f in fr]):.3f},"
              f" mean {np.mean([f.mean() for f in fr]):.4f} rad | row d: max {np.median([x.max() for x in sw]):.3f}"
              f" | rows 15-25 vs plain (freedom kept): mean {np.mean(far):.4f}", flush=True)

    print(f"{len(cases)} chunk switches (s={S}, d={D}):")
    report("plain", [c[3] for c in cases])
    for beta in (5.0, 10.0, 20.0, 50.0):
        report(f"RTC b={beta:g}", [P.rtc(im, st, pv, D, S, beta=beta) for im, st, pv, _ in cases])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trained", default="")
    p.add_argument("--port", type=int)
    p.add_argument("--ready")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--self-test", type=Path)
    a = p.parse_args()
    P = RTCPolicy(a.trained, a.num_steps)
    if a.self_test:
        self_test(P, a.self_test)
        return
    w = P.plain(np.zeros((3, 224, 224, 3), np.uint8), np.zeros(14, np.float32))
    P.rtc(np.zeros((3, 224, 224, 3), np.uint8), np.zeros(14, np.float32), w, 3, 5)   # compile

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            b = json.dumps(dict(ready=True, trained=a.trained, inputs=["images3", "state14", "rtc"],
                                horizon=int(w.shape[0]), rtc=True)).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            with np.load(io.BytesIO(self.rfile.read(n)), allow_pickle=False) as z:
                keys = set(z.files)
                im, st = z["images"], z["state"].astype(np.float32)
                assert im.shape == (3, 224, 224, 3) and im.dtype == np.uint8 and st.shape == (14,)
                if keys == {"images", "state"}:
                    act = P.plain(im, st)
                else:
                    assert keys <= {"images", "state", "prev", "d", "s", "beta"} and {"prev", "d", "s"} <= keys, keys
                    assert z["prev"].shape == (H, 14)
                    act = P.rtc(im, st, z["prev"], int(z["d"]), int(z["s"]),
                                float(z["beta"]) if "beta" in keys else 5.0)
            buf = io.BytesIO(); np.save(buf, act.astype(np.float32), allow_pickle=False)
            self.send_response(200); self.end_headers(); self.wfile.write(buf.getvalue())

    Path(a.ready).write_text(json.dumps(dict(port=a.port, pid=os.getpid(), trained=a.trained, rtc=True)))
    print("STUDENT_READY", flush=True)
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
