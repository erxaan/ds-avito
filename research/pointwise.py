"""раздельные модели открытий карточки и контактов"""

from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from group_metric import Metric, center
from neighbors_exact import text_read
from slots import SLOTS, parse, compare
from static_features import LEX, build_static, auxiliary_fit, SEED
import json
LEGACY_NAMES = [
    'sim.lcs_dice',
    'sim.match_blend',
    'sim.contrast_lcs',
    'sim.contrast_raw',
    'sim.contrast_text',
    'sim.digitq',
    'sim.digit_overlap',
    'sim.lenfirst',
    'sim.n_competitors',
    'sim.price_neighbors',
    'sim.relative_price_sim',
    'sim.relative_price_top',
    'sim.similar_max',
    'sim.similar_avg',
    'sim.similar_user',
    'sim.relative_ctr_sim',
    'sim.age_sim',
    'sim.relative_ctr_price',
    'sim.user_gain',
    'sim.downside',
    'sim.upside',
    'sim.familiar_text',
    'sim.strong_compete',
    'adjust.price_mix_delta0',
    'adjust.price_mix_delta1',
    'adjust.price_mix0',
    'adjust.price_mix1',
    'adjust.prior_taste',
    'adjust.prior_taste.missing',
    'adjust.user_match',
    'adjust.match_typical',
    'adjust.match_max_gap',
    'adjust.text_rank',
    'adjust.before_last',
    'adjust.cheap_sim',
    'adjust.mean_taste',
    'adjust.max_taste',
    'adjust.p_robust',
    'adjust.p_corr_price',
    'adjust.p_corr_age',
    'adjust.p_corr_match',
    'adjust.p_residual',
    'adjust.seen_relative_price',
    'adjust.seen_relative_price.missing',
    'adjust.seen_max',
    'adjust.evidence',
    'adjust.ctr_ref',
    'adjust.near_market',
    'memory.mem_item_ct',
    'memory.mem_item_rate',
    'memory.mem_item_res',
    'memory.mem_item_contact',
    'memory.mem_name_ct',
    'memory.mem_name_rate',
    'memory.mem_name_res',
    'memory.mem_name_contact',
    'memory.mem_offer_ct',
    'memory.mem_offer_rate',
    'memory.mem_offer_res',
    'memory.mem_offer_contact',
    'memory.mem_item_rate_rel',
    'memory.mem_name_rate_rel',
    'memory.mem_item_ct_rel',
    'memory.mem_name_ct_rel',
]
POINT_SEED = 2828
POINT_SCALE = 0.17740085513449041
FIT_DAYS = {8: [1, 2, 3, 4]}


def ctr(x, e):
    c, sd = center(np.asarray(x, dtype='d'), e)
    return c.astype('f')


def base_z(x, e):
    c, sd = center(np.asarray(x, dtype='d'), e)
    return c / sd


def zs(x, e):
    return np.clip(base_z(x, e), -6, 6).astype('f')


def center_mat(x, e):
    return (x - (np.add.reduceat(x.astype('d'), e.starts, axis=0) / e.lengths[:, None])[e.g]).astype('f')


def control(z, X, cols, p, oldridge):
    e = z['e']
    num = lambda k: X[:, cols.index(k)]
    praw = z['pctr']
    bands = [
        praw < 0.06,
        (praw >= 0.06) & (praw < 0.19),
        (praw >= 0.19) & (praw < 0.23),
        (praw >= 0.23) & (praw < 0.28),
        praw >= 0.28,
    ]
    m = num('match')
    budget = num('budget_abs')
    lp = num('price_z')
    age = num('age_z')
    f = [
        p,
        zs(p, e),
        praw,
        zs(praw, e),
        np.abs(zs(praw, e)),
        *bands,
        lp,
        age,
        m,
        zs(m, e),
        budget,
        num('budget_signed'),
        num('price_vs_matching'),
        num('lex_wcover') == 1,
        num('lex_trif1'),
        num('lex_wprecision'),
        num('user_item_views_7d'),
        num('user_logcat_views_7d'),
        num('user_logcat_view_share_7d'),
        num('user_item_hours_since_view'),
        num('user_item_hours_since_view_missing'),
        num('title_slate_share'),
        num('location_id_slate_share'),
        np.clip(oldridge, -8, 8),
        p * lp,
        p * m,
        p * budget,
    ]
    return center_mat(np.clip(np.column_stack(f), -20, 20).astype('f'), e)


def scope(z, k):
    return np.ones(len(z['e'].starts), bool) if k == 'all' else z['norep'] if k == 'no_history_repeat' else z['nomatch']


def ranklog(b, e):
    order = np.lexsort((-b, e.g))
    r = np.empty(len(b), 'd')
    r[order] = np.arange(len(b)) - e.starts[e.g] + 1
    return base_z(-np.log(r), e)


def reg(iters):
    return HistGradientBoostingRegressor(
        loss='poisson',
        max_iter=iters,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        max_bins=63,
        l2_regularization=4.0,
        learning_rate=0.08,
        early_stopping=False,
        random_state=POINT_SEED,
    )


def hurdle_score(a, p):
    # P(действие) + 2 * P(контакт)
    return a * (1 + 2 * np.clip(p, 0, 1))


def diff(z, a, b):
    return base_z(np.log(np.maximum(a, 1e-10)), z['e']) - base_z(np.log(np.maximum(b, 1e-10)), z['e'])


def prop(z, b, d, w, s):
    e = z['e']
    return ranklog(b, e) + w * ctr(np.clip(d, -5, 5), e) * scope(z, s)[e.g]


def fit_point(ds, held):
    tr = FIT_DAYS[held]
    X = np.concatenate([ds[j]['X'] for j in tr])
    a = np.concatenate([ds[j]['A'] for j in tr])
    c = np.concatenate([ds[j]['C'] for j in tr])
    inv = np.concatenate([ds[j]['inv'] for j in tr])
    models = {}
    for k, t in [('direct', a + 2 * c), ('action', a)]:
        models[k] = reg(80).fit(X, t)
        print('point fit', held, k, flush=True)
    sel = a > 0
    w = inv[sel]
    m = HistGradientBoostingClassifier(
        loss='log_loss',
        max_iter=40,
        max_leaf_nodes=7,
        min_samples_leaf=100,
        max_bins=63,
        l2_regularization=8.0,
        learning_rate=0.07,
        early_stopping=False,
        random_state=POINT_SEED,
    )
    models['conditional'] = m.fit(X[sel], c[sel] > 0, sample_weight=w / w.mean())
    print('point fit', held, 'conditional', flush=True)
    return models


def pred_point(f, z):
    direct = np.maximum(f['direct'].predict(z['X']), 1e-10)
    a = np.maximum(f['action'].predict(z['X']), 1e-10)
    p = f['conditional'].predict_proba(z['X'])[:, 1]
    return dict(direct=direct, hurdle=hurdle_score(a, p))


def zraw(raw, e, choice):
    z = dict(raw)
    z['e'] = e
    z['choice'] = choice
    pc, sd = center(z['pctr'], e)
    z['pc'] = np.clip(pc / sd, -4, 4).astype('f')
    z['lp'] = np.log1p(np.maximum(z['price'], 0)).astype('f')
    lc, ls = center(z['lp'], e)
    z['lz'] = np.clip(lc / ls, -4, 4).astype('f')
    v = z['price_vs_user_logcat_median_7d']
    z['budget'] = np.where(np.isfinite(v), np.clip(v, -5, 5), 0).astype('f')
    z['budget_known'] = np.isfinite(v)
    z['key'] = z['category'].astype('i8') << 32 | z['query'].astype('i8')
    return z


def legacy_block(root, take):
    names = LEGACY_NAMES
    log = {
        'n_competitors',
        'text_rank',
        'user_price_err',
        'seen_num',
        'prank',
        'priceabs_d',
        'price',
        'item_age_days',
        'user_item_views_7d',
        'user_logcat_views_7d',
        'user_views_7d',
        'user_item_hours_since_view',
        'user_logcat_hours_since_view',
    }
    out = []
    for src in ('sim', 'adjust', 'memory'):
        f = np.load(root / 'cache' / f'{src}.npz')
        last = None
        for nm in [k for k in names if k.startswith(src + '.')]:
            key = nm.split('.')[1]
            if key != last:
                v = f[key][take].astype('f')
                miss = ~np.isfinite(v) | (v <= -990)
                if key in log:
                    v = np.log1p(v.clip(0))
                v[miss] = 0
                last = key
            x = miss.astype('f') if nm.endswith('.missing') else v
            out.append(np.nan_to_num(x, nan=0, posinf=0, neginf=0).clip(-1000, 1000).astype('f2'))
    return np.column_stack(out).astype('f')


def typed_counts(root, raw):
    uq = np.unique(raw['query'])
    ut = np.unique(raw['title'])
    qs, ts = text_read(root / 'cache/words.txt', uq, ut)
    q = np.searchsorted(uq, raw['query'])
    t = np.searchsorted(ut, raw['title'])

    @lru_cache(maxsize=40000)
    def pq(k, c):
        return parse(qs[k], c, True)

    @lru_cache(maxsize=100000)
    def pt(k, c):
        return parse(ts[k], c, False)
    counts = np.empty((len(q), 3), 'f')
    for i, (a, b, c) in enumerate(zip(q, t, raw['category'])):
        s = np.asarray(compare(pq(int(a), int(c)), pt(int(b), int(c))), 'i1')
        counts[i] = [(s == k).sum() for k in (1, 2, 3)]
    print('typed counts', counts.shape, flush=True)
    return counts


def point_test(root, raw, take, e, choice, model, out):
    cache = root / 'cache'
    tex = np.load(cache / 'text.npz')
    lex = np.column_stack([tex[k][take] for k in LEX])
    legacy = legacy_block(root, take)
    stats = typed_counts(root, raw)
    old = np.load(cache / 'market.npz')['ridge_resid'][take]
    geo = np.load(cache / 'all_geo.npy', mmap_mode='r')
    off = np.load(cache / 'offers9.npy', mmap_mode='r')
    pos = np.flatnonzero(take)
    prior = np.load(cache / 'num.npz')['user_item_views_7d'][take] > 0
    repeat = np.load(cache / 'broad.npz')['later_gap'][take] > 0
    z = zraw(raw, e, choice)
    z['norep'] = ~np.maximum.reduceat(prior | repeat, e.starts)
    z['nomatch'] = ~np.maximum.reduceat(tex['wcover'][take] == 1, e.starts)
    with np.load(root / 'auxiliary/static4.npz') as prev:
        aux = auxiliary_fit(prev['X'], prev['y'], 'tree', SEED + 500 + 8)
    colref = json.loads((root / 'auxiliary/columns.json').read_text())
    df = np.empty(len(choice), 'd')
    for day in sorted(np.unique(raw['day'])):
        m = raw['day'] == day
        rr = {k: v[m] for k, v in raw.items()}
        st = np.r_[0, np.flatnonzero(np.diff(rr['s'])) + 1]
        ev = Metric(np.diff(np.r_[st, len(rr['s'])]), np.zeros(len(rr['s']), 'i1'))
        zz = zraw(rr, ev, choice[m])
        X, cols, _, _, _ = build_static(rr, lex[m], list(LEX), np.arange(m.sum()))
        assert cols == colref
        p = logit(np.clip(rr['pctr'].astype('d'), 0.005, 0.995)).astype('f')
        exp = aux(X).astype('f')
        core = np.column_stack([
            control(zz, X, cols, p, old[m]),
            base_z(zz['choice'], ev),
            zz['pctr'],
            zz['lp'],
            zz['budget'],
            zz['budget_known'],
            geo[pos[m]],
            off[pos[m]],
            legacy[m],
            exp,
            stats[m],
        ]).astype('f')
        xx = center_mat(np.clip(core, -20, 20), ev)
        extra = np.column_stack([
            base_z(zz['choice'], ev),
            zz['pctr'],
            zz['lp'],
            zz['budget'],
            zz['budget_known'],
            zz['category'],
            np.log1p(ev.lengths)[ev.g],
            np.log1p(np.nan_to_num(zz['item_age_days'], nan=0).clip(0)),
            np.log1p(np.nan_to_num(zz['user_item_views_7d'], nan=0).clip(0)),
            np.log1p(np.nan_to_num(zz['user_logcat_views_7d'], nan=0).clip(0)),
        ]).astype('f')
        zz['X'] = np.column_stack([xx, extra]).astype('f')
        assert zz['X'].shape[1] == 208 and np.isfinite(zz['X']).all()
        p = pred_point(model, zz)
        df[m] = diff(zz, p['hurdle'], p['direct']) / POINT_SCALE
        print('point test day', day, len(df[m]), 'diff rms', float(np.sqrt(np.mean(df[m] ** 2))), flush=True)
    return (z, df)
