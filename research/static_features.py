"""прогноз logit(pCTR) по признакам предыдущего дня"""

from pathlib import Path
import subprocess
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.special import logit
TRAIN_CAP = 130000
SEED = 1823
LEX = (
    'qlen',
    'qtokens',
    'qnums',
    'tlen',
    'ttokens',
    'tnums',
    'tlatshare',
    'tdigitshare',
    'qteq',
    'qins',
    'wcover',
    'wprecision',
    'wlenmatch',
    'wsoft',
    'wsoftmin',
    'nummatch',
    'numfrac',
    'numwrong',
    'trif1',
    'longestpart',
    'qrare',
    'title_common',
    'title_popular',
    'isnew',
    'isused',
    'isbad',
    'ispromo',
)


def groupmean(x, start, n, g):
    return (np.add.reduceat(x.astype('d'), start) / n)[g]


def build_static(a, lex, names, idx):
    s = a['s'][idx]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n = np.diff(np.r_[start, len(idx)])
    g = np.repeat(np.arange(len(n)), n)
    f = {}

    def add(k, v):
        x = np.asarray(v, dtype='f')
        assert len(x) == len(idx)
        f[k] = np.nan_to_num(x, nan=-9.0, posinf=20.0, neginf=-20.0)

    def rel(k, v):
        v = np.asarray(v, dtype='d')
        m = groupmean(v, start, n, g)
        c = v - m
        sd = np.sqrt(groupmean(c * c, start, n, g))
        add(k + '_relative', c)
        add(k + '_z', np.clip(c / np.maximum(sd, 0.05), -6, 6))
    get = lambda k: a[k][idx]
    lp = np.log1p(np.maximum(get('price'), 0))
    age = np.log1p(np.maximum(get('item_age_days'), 0))
    lp = np.nan_to_num(lp, nan=0)
    age = np.nan_to_num(age, nan=0)
    add('category', get('category'))
    add('log_price', lp)
    add('log_age', age)
    add('size', np.log1p(n[g]))
    rel('price', lp)
    rel('age', age)
    for k in (
        'user_known',
        'user_history_present',
        'user_views_7d',
        'user_item_views_7d',
        'user_logcat_views_7d',
        'user_item_hours_since_view',
        'user_logcat_view_share_7d',
        'user_logcat_hours_since_view',
        'user_logcat_median_view_price_7d',
        'price_vs_user_logcat_median_7d',
    ):
        x = get(k)
        add(k + '_missing', ~np.isfinite(x))
        v = x if k in (
            'user_known',
            'user_history_present',
            'user_logcat_view_share_7d',
            'price_vs_user_logcat_median_7d',
        ) else np.log1p(np.maximum(x, 0))
        add(k, np.clip(v, -12, 20))
    budget = np.nan_to_num(np.clip(get('price_vs_user_logcat_median_7d'), -8, 8), nan=0.0)
    add('budget_abs', abs(budget))
    add('budget_signed', budget)
    for k in ('title', 'location_id'):
        _, inv, cnt = np.unique(np.stack([s, get(k)], 1), axis=0, return_inverse=True, return_counts=True)
        add(k + '_slate_share', cnt[inv] / n[g])
    for k in LEX:
        add('lex_' + k, lex[idx, names.index(k)])
    match = 0.5 * f['lex_wlenmatch'] + 0.5 * f['lex_trif1']
    rel('match', match)
    w = np.exp(np.clip(4 * match, 0, 4))
    ref = groupmean(lp * w, start, n, g) / groupmean(w, start, n, g).clip(0.01)
    add('price_vs_matching', lp - ref)
    add('price_vs_matching_abs', abs(lp - ref))
    add('match', match)
    add('slate_match_mean', groupmean(match, start, n, g))
    add('slate_match_max', np.maximum.reduceat(match, start)[g])
    add('slate_match_count', groupmean(f['lex_wcover'] == 1, start, n, g))
    add('price_slate_mean', groupmean(lp, start, n, g))
    add('age_slate_mean', groupmean(age, start, n, g))
    X = np.column_stack(list(f.values())).astype('f')
    assert np.isfinite(X).all()
    assert not any(('pctr' in k for k in f))
    return (X, list(f), start, n, g)


def auxiliary_fit(x, y, kind, seed):
    rng = np.random.default_rng(seed)
    ii = rng.choice(len(y), min(TRAIN_CAP, len(y)), replace=False)
    X = x[ii]
    Y = y[ii]
    if kind == 'tree':
        model = HistGradientBoostingRegressor(
            loss='squared_error',
            max_iter=75,
            max_leaf_nodes=31,
            max_bins=63,
            min_samples_leaf=100,
            learning_rate=0.13,
            l2_regularization=4.0,
            early_stopping=False,
            random_state=seed,
        )
        model.fit(X, Y)
        return model.predict
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
    cat = enc.fit_transform(X[:, :1])
    sc = StandardScaler()
    xs = sc.fit_transform(X[:, 1:])
    model = Ridge(alpha=150.0, fit_intercept=True).fit(np.column_stack([cat, xs]), Y)
    return lambda v: model.predict(np.column_stack([enc.transform(v[:, :1]), sc.transform(v[:, 1:])]))


def get_lex(root, work, ntrain):
    work.mkdir(exist_ok=True, parents=True)
    for k in ('words.txt', 'tokens.bin'):
        p = work / k
        if not p.exists():
            p.symlink_to((root / 'cache' / k).resolve())
    path = work / 'keep.npy'
    np.save(path, np.arange(ntrain, dtype='i8'))
    lp = work / 'lexical.bin'
    exe = work / 'lexical'
    if not lp.exists():
        src = Path(__file__).resolve().parents[1] / 'src/lexical.cpp'
        subprocess.run(['g++', '-std=c++17', '-pthread', '-O3', str(src), '-o', str(exe.resolve())], check=True)
        subprocess.run([str(exe.resolve()), str(ntrain), '6'], cwd=work, check=True)
    names = (work / 'lexical.names').read_text().split()
    assert all((k in names for k in LEX))
    assert lp.stat().st_size == ntrain * len(names) * 4
    return (np.memmap(lp, dtype='f', mode='r', shape=(ntrain, len(names))), names)
