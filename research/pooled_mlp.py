"""Listwise MLP с агрегацией внутри выдачи"""

import numpy as np
from pathlib import Path
import time
VARIANTS = ('raw', 'quantile', 'spline', 'residual', 'spline_residual')
KNOTS = np.linspace(-1.0, 1.0, 5, dtype='f')


def expand(x, numeric):
    q = x[:, :numeric]
    a = np.empty((len(x), numeric * 5 + x.shape[1] - numeric), 'f')
    for j, k in enumerate(KNOTS):
        a[:, j * numeric:(j + 1) * numeric] = np.maximum(0, 1 - 2 * np.abs(q - k))
    a[:, numeric * 5:] = x[:, numeric:]
    return a


def groups_from_lengths(lengths):
    return (np.repeat(np.arange(len(lengths), dtype='i4'), lengths), np.r_[0, np.cumsum(lengths)[:-1]])


def prior(p, e):
    p = np.asarray(p, dtype='f')
    f = np.where((p >= 0.230555) & (p < 0.279755), 0.51031 - p, p)
    f = np.log(np.maximum(f, 0.005))
    f -= np.add.reduceat(f, e.starts)[e.g] / e.lengths[e.g]
    return np.clip(f, -2, 2).astype('f')


def silu(x):
    s = 1 / (1 + np.exp(-np.clip(x, -30, 30)))
    return (x * s, s)


def forward(theta, x, g, starts, sizes, drop=None):
    a, b, c, d, w = theta
    z = x @ a + b
    h, sh = silu(z)
    mean = np.add.reduceat(h, starts, axis=0) / sizes[:, None].astype('f')
    m = np.concatenate([h, h - mean[g]], axis=1)
    t = m @ c + d
    v, sv = silu(t)
    h2 = v if drop is None else v * drop
    out = (h2 @ w)[:, 0]
    return (out, (z, h, sh, m, t, v, sv, h2))


def grad(theta, x, g, starts, sizes, dy, state, drop):
    a, b, c, d, w = theta
    z, h, sh, m, t, v, sv, h2 = state
    dv = dy[:, None] @ w.T
    if drop is not None:
        dv *= drop
    dt = dv * (sv + t * sv * (1 - sv))
    dh2 = dt @ c.T
    first, second = np.split(dh2, 2, axis=1)
    dh = first + second - (np.add.reduceat(second, starts, axis=0) / sizes[:, None].astype('f'))[g]
    dz = dh * (sh + z * sh * (1 - sh))
    return [x.T @ dz, dz.sum(axis=0), m.T @ dt, dt.sum(axis=0), h2.T @ dy[:, None]]


def objective(score, y, starts, g, sizes):
    r = score - np.maximum.reduceat(score, starts)[g]
    p = np.exp(r)
    den = np.add.reduceat(p, starts)
    mass = np.add.reduceat(y, starts)
    loss = (mass @ np.log(den) - y @ r) / len(starts)
    return (float(loss), (p * mass[g] / den[g] - y) / len(starts))


def predict(theta, x, e, numeric, spline, init):
    ans = np.empty(len(x), 'f')
    for j in range(0, len(e.starts), 128):
        end = min(j + 128, len(e.starts))
        a = e.starts[j]
        b = e.starts[end] if end < len(e.starts) else len(x)
        sizes = e.lengths[j:end]
        g, st = groups_from_lengths(sizes)
        v = expand(x[a:b], numeric) if spline else x[a:b]
        ans[a:b] = forward(theta, v, g, st, sizes)[0] + init[a:b]
    return ans


def train_one(x, z, nd, ev, numeric, variant, train_prior, valid_prior, seed, epochs, width=48):
    rng = np.random.default_rng(seed + 100003)
    ir = np.random.default_rng(seed)
    spline = 'spline' in variant
    resid = 'residual' in variant
    shape = x.shape[1] + 4 * numeric if spline else x.shape[1]

    def weight(a, b):
        return ir.standard_normal((a, b), dtype='f') * np.float32(np.sqrt(2 / (a + b)))
    theta = [weight(shape, width), np.zeros(width, 'f'), weight(width * 2, 24), np.zeros(24, 'f'), weight(24, 1)]
    mom = [np.zeros_like(p) for p in theta]
    sq = [np.zeros_like(p) for p in theta]
    ti = train_prior if resid else np.zeros(len(x), 'f')
    vi = valid_prior if resid else np.zeros(len(z), 'f')
    y = nd.norm.astype('f')
    step = 0
    preds = []
    logs = []
    for epoch in range(epochs):
        start = time.monotonic()
        order = rng.permutation(len(nd.starts))
        ll = 0.0
        for first in range(0, len(order), 128):
            selected = order[first:first + 128]
            sizes = nd.lengths[selected]
            g, st = groups_from_lengths(sizes)
            ix = np.repeat(nd.starts[selected] - st, sizes) + np.arange(sizes.sum())
            v = expand(x[ix], numeric) if spline else x[ix]
            drop = (rng.random((len(ix), 24), dtype='f') > 0.1).astype('f') / np.float32(0.9)
            p, state = forward(theta, v, g, st, sizes, drop)
            loss, dy = objective(p + ti[ix], y[ix], st, g, sizes)
            grads = grad(theta, v, g, st, sizes, dy, state, drop)
            ll += loss * len(selected)
            step += 1
            lr = 0.0025 * min(1.0, step / 30) * (0.4 if epoch >= max(2, epochs * 2 // 3) else 1.0)
            for w, m, s, gg in zip(theta, mom, sq, grads):
                m *= 0.9
                m += 0.1 * gg
                s *= 0.999
                s += 0.001 * gg * gg
                w -= lr * (np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)) * m / (np.sqrt(s) + 1e-07)
                w *= 1 - lr * 0.01
        p = predict(theta, z, ev, numeric, spline, vi)
        assert np.isfinite(p).all()
        if epoch >= epochs - 2:
            preds.append(p)
        row = dict(
            seed=seed,
            variant=variant,
            epoch=epoch + 1,
            loss=ll / len(order),
            ndcg=ev.score(p),
            seconds=round(time.monotonic() - start, 2),
        )
        logs.append(row)
        print('EPOCH', row, flush=True)
    return (np.mean(preds, axis=0), logs)
