"""поправка по похожим объявлениям из предыдущих дней"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from group_metric import center
K = 48
MIN_QUERY = 0.42
MIN_TITLE = 0.18


def text_read(path, qids, tids):
    result = []
    with path.open(encoding='utf-8', errors='replace') as f:
        for ids in [qids, tids]:
            n = int(f.readline())
            assert ids[-1] < n
            buf = []
            j = 0
            for i in range(n):
                line = f.readline()
                if i == ids[j]:
                    buf.append(line.rstrip('\n'))
                    j += 1
                    if j == len(ids):
                        for _ in range(i + 1, n):
                            f.readline()
                        break
            assert len(buf) == len(ids)
            result.append(buf)
    return result


def groups(keys):
    ix = np.argsort(keys, kind='stable')
    v = keys[ix]
    st = np.r_[0, np.flatnonzero(np.diff(v)) + 1]
    ed = np.r_[st[1:], len(v)]
    return (v[st], {int(k): ix[a:b] for k, a, b in zip(v[st], st, ed)})


def query_matches(curkeys, pastkeys, uq, qv):
    found = {}
    for cat in np.unique(curkeys >> 32):
        ck = curkeys[curkeys >> 32 == cat]
        pk = pastkeys[pastkeys >> 32 == cat]
        if not len(pk):
            continue
        qi = np.searchsorted(uq, ck & 4294967295)
        pi = np.searchsorted(uq, pk & 4294967295)
        for j in range(0, len(ck), 256):
            cc = ck[j:j + 256]
            mat = (qv[qi[j:j + 256]] @ qv[pi].T).toarray()
            for n, k in enumerate(cc):
                x = mat[n]
                good = np.flatnonzero(x >= MIN_QUERY)
                if not len(good):
                    continue
                good = good[np.lexsort((pk[good], -x[good]))][:6]
                found[int(k)] = (pk[good], np.clip(x[good], 0, 1))
    return found


def reduce_knn(quality, title, qsim, y, expected, exact=None):
    """отношение фактической и ожидаемой полезности ближайших соседей"""
    ok = title >= MIN_TITLE
    if exact is not None:
        ok = ok & exact[None, :]
    v = np.where(ok, quality, -np.inf)
    kk = min(K, v.shape[1])
    ix = np.argpartition(v, -kk, axis=1)[:, -kk:]
    s = np.take_along_axis(v, ix, axis=1)
    valid = np.isfinite(s)
    tc = np.take_along_axis(title, ix, axis=1)
    w = np.where(valid, np.exp(np.clip(4 * (s - 1), -20, 0)) * np.maximum(tc, 0) ** 2 * qsim[ix] ** 2, 0.0)
    oy = (w * y[ix]).sum(1)
    ey = (w * expected[ix]).sum(1)
    lift = np.log((oy + 0.35) / (ey + 0.35))
    support = w.sum(1)
    return (lift.astype('f'), support.astype('f'), valid.sum(1))


def corrected(z, base, feat, weight, scope):
    e = z['e']
    b, sd = center(base, e)
    c, _ = center(feat[:, 0], e)
    eligible = np.maximum.reduceat(feat[:, 2] > 0, e.starts)
    if scope == 'well_supported':
        eligible &= np.maximum.reduceat(feat[:, 1], e.starts) >= 1.0
    elif scope == 'no_item_prior':
        eligible &= ~np.maximum.reduceat(np.nan_to_num(z['user_item_views_7d']) > 0, e.starts)
    return b / sd + weight * c * eligible[e.g]


def exact_features(root, history, z):
    pt = {k: np.concatenate([v[k] for v in history]) for k in [
        'key',
        'query',
        'title',
        'lp',
        'pc',
        'lz',
        'budget',
        'budget_known',
        'location_id',
        'expect',
    ]}
    pt['y'] = np.concatenate([v['e'].norm for v in history]).astype('f')
    ck, cmap = groups(z['key'])
    pk, pmap = groups(pt['key'])
    shared = np.intersect1d(ck, pk)
    out = np.zeros((len(z['e'].y), 3), 'f')
    if not len(shared):
        return out
    uq = np.unique(np.r_[pt['query'], z['query']])
    ct = np.concatenate([cmap[int(k)] for k in shared])
    qids = np.unique(np.r_[pt['query'], z['query']])
    dummy = np.array([0], dtype='i8')
    qs, _ = text_read(root / 'cache/words.txt', qids, dummy)
    qv = HashingVectorizer(
        analyzer='char_wb',
        ngram_range=(3, 4),
        n_features=2 ** 16,
        norm='l2',
        alternate_sign=True,
        lowercase=True,
        dtype=np.float32,
    ).transform(qs)
    matches = query_matches(shared, pk, uq, qv)
    eligible = {key: (pkeys, qsim) for key, (pkeys, qsim) in matches.items() if key in pkeys}
    if not eligible:
        return out
    used_keys = np.unique(np.concatenate([v[0] for v in eligible.values()]))
    past = np.concatenate([pmap[int(k)] for k in used_keys])
    ut = np.unique(np.r_[pt['title'][past], z['title'][ct]])
    _, ts = text_read(root / 'cache/words.txt', dummy, ut)
    tv = np.empty((len(ts), 192), 'f')
    ch = HashingVectorizer(
        analyzer='char_wb',
        ngram_range=(3, 4),
        n_features=128,
        norm='l2',
        alternate_sign=True,
        lowercase=True,
        dtype=np.float32,
    )
    wh = HashingVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        n_features=64,
        norm='l2',
        alternate_sign=True,
        lowercase=True,
        dtype=np.float32,
    )
    for i in range(0, len(ts), 16384):
        t = ts[i:i + 16384]
        tv[i:i + len(t), :128] = np.sqrt(0.7) * ch.transform(t).toarray()
        tv[i:i + len(t), 128:] = np.sqrt(0.3) * wh.transform(t).toarray()
    for key, (pkeys, qsim) in eligible.items():
        ci = cmap[key]
        ix = []
        ss = []
        ee = []
        for k, sm in zip(pkeys, qsim):
            q = pmap[int(k)]
            cap = 768 if int(k) == key else 384
            if len(q) > cap:
                q = q[np.linspace(0, len(q) - 1, cap, dtype='i8')]
            ix.append(q)
            ss.append(np.full(len(q), sm, 'f'))
            ee.append(np.full(len(q), int(k) == key, bool))
        ii = np.concatenate(ix)
        qsim = np.concatenate(ss)
        exact = np.concatenate(ee)
        emb = tv[np.searchsorted(ut, pt['title'][ii])]
        yy = pt['y'][ii]
        ey = pt['expect'][ii]
        for j in range(0, len(ci), 192):
            rr = ci[j:j + 192]
            sim = np.clip(tv[np.searchsorted(ut, z['title'][rr])] @ emb.T, -1, 1)
            semantic = 0.72 * sim + 0.28 * qsim[None, :]
            pc = np.abs(z['pc'][rr, None] - pt['pc'][ii][None, :])
            price = np.abs(z['lp'][rr, None] - pt['lp'][ii][None, :])
            lz = np.abs(z['lz'][rr, None] - pt['lz'][ii][None, :])
            budget = np.abs(z['budget'][rr, None] - pt['budget'][ii][None, :])
            bk = z['budget_known'][rr, None] & pt['budget_known'][ii][None, :]
            quality = semantic - 0.085 * np.minimum(price, 3) - 0.045 * np.minimum(pc, 4) - 0.035 * np.minimum(lz, 4) - 0.04 * np.minimum(budget, 4) * bk + 0.02 * (z['location_id'][rr, None] == pt['location_id'][ii][None, :])
            lift, sup, num = reduce_knn(quality, sim, qsim, yy, ey, exact)
            out[rr] = np.column_stack([lift, sup, num])
    print(
        'exact',
        len(shared),
        'keys, title vectors',
        len(ut),
        'supported rows',
        int((out[:, 2] > 0).sum()),
        flush=True,
    )
    return out
