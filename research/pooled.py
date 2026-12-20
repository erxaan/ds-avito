"""обучение двух pooled MLP с разными seed"""
import gc
import numpy as np
from neural import KEEP, LOG
from choice import KEYS
from metric import NDCG
from pooled_mlp import prior, train_one
SEEDS = (139, 463)
EPOCHS = 4
WIDTH = 48

def data(root, day):
    c = root / 'cache'
    lab = np.load(c / 'labels.npz')
    d = lab['day']
    train = d <= 4 if day == 'test' else d < int(day)
    valid = d >= 8 if day == 'test' else d == int(day)
    if day == 'test':
        assert np.sum(train) == 1052596 and np.sum(valid) == 979632 and np.all(lab['target'][valid] == -1)
    p = c if day == 'test' else c / 'thin' if int(day) == 4 else c
    assert np.all(lab['target'][train] >= 0)
    N = 349
    X = np.empty((train.sum(), N), dtype='f', order='F')
    V = np.empty((valid.sum(), N), dtype='f', order='F')
    j = 0

    def add(v, flag=False, log=False):
        nonlocal j
        assert len(v) == len(d)
        v = v.astype('f')
        if not flag:
            v[(v <= -990) | ~np.isfinite(v)] = np.nan
            if log:
                v = np.log1p(np.maximum(0, v))
        X[:, j] = v[train]
        V[:, j] = v[valid]
        j += 1

    def file(s):
        f = p / (s + '.npz')
        return np.load(f if f.exists() else c / (s + '.npz'))
    for s, ks in KEEP.items():
        with file(s) as f:
            for k in ks.split():
                add(f[k], log=k in LOG)
    with file('num') as n:
        add(d >= 3, True)
        for k in ['user_item_views_7d', 'user_logcat_views_7d', 'user_views_7d']:
            add(n[k] > 0, True)
        add(n['pmed'] > 0.16, True)
        add(n['prank'] == 1, True)
        for k in [27, 10, 101, 20, 19, 97, 29, 39]:
            add(n['category'] == k, True)
        pctr = n['pctr'].astype('f')
    for s, ks in {'termsplus': None, **KEYS}.items():
        with file(s) as f:
            for k in f.files if ks is None else ks.split():
                add(f[k])
    geo = np.load(c / 'all_geo.npy', mmap_mode='r')
    for k in range(38):
        add(geo[:, k])
    assert j == N
    e = NDCG(lab['s'][train], lab['target'][train])
    v = NDCG(lab['s'][valid], np.zeros(valid.sum(), 'i1') if day == 'test' else lab['target'][valid])
    assert e.ok.all()
    if day != 'test':
        assert v.ok.all()
    else:
        assert len(v.starts) == 29368
    a, b = (prior(pctr[train], e), prior(pctr[valid], v))
    ft = []
    fv = []
    for k in range(N):
        u, w = (X[:, k], V[:, k])
        um = ~np.isfinite(u)
        wm = ~np.isfinite(w)
        known = u[~um]
        if len(known):
            mu = known.mean(dtype='d')
            sd = max(known.std(dtype='d'), 0.0001)
            u[:] = np.where(um, 0, np.clip((u - mu) / sd, -4, 4))
            w[:] = np.where(wm, 0, np.clip((w - mu) / sd, -4, 4))
        else:
            u[:] = 0
            w[:] = 0
        if um.any() and (~um).any():
            ft.append(um)
            fv.append(wm)
    print('Raw 349 fields, missing flags', len(ft), 'rows', len(X), len(V), flush=True)

    def contiguous(A, flags):
        Z = np.empty((len(A), N + len(flags)), 'f', order='C')
        Z[:, :N] = A
        for j, m in enumerate(flags):
            Z[:, N + j] = m
        return Z
    Z = contiguous(X, ft)
    del X, ft
    gc.collect()
    W = contiguous(V, fv)
    del V, fv
    gc.collect()
    return (Z, W, e, v, a, b, valid)

def center(e, x):
    a = x.astype('d') - np.add.reduceat(x.astype('d'), e.starts)[e.g] / e.lengths[e.g]
    sd = np.sqrt(np.add.reduceat(a * a, e.starts)[e.g] / e.lengths[e.g])
    return (a, sd)

def align(e, x, reference):
    u, s = center(e, x)
    r, t = center(e, reference)
    mu = reference.astype('d') - r
    return (mu + u / np.maximum(s, 1e-06) * t).astype('f')

def train(root, out):
    X, V, e, v, a, b, _ = data(root, 'test')
    v.score = lambda p: float('nan')
    predictions = []
    for seed in SEEDS:
        p, _ = train_one(X, V, e, v, 349, 'raw', a, b, seed, EPOCHS, WIDTH)
        predictions.append(p)
    raw = np.mean(predictions, axis=0)
    assert np.isfinite(raw).all()
    np.save(out, raw)
    return raw
