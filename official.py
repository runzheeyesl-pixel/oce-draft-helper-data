"""Turns the counted games into the numbers of the site: strength per champion, role, rank and region, and how pairs of champions do.

python official.py TOTALS_FOLDER OUT_FOLDER

Every estimate is pulled towards what similar cells say, by as much as the counted games ask for (empirical Bayes): a champion with few games
in one rank borrows from its neighbours, one region from the others, a new patch from the one before. Nothing else than the totals is used.
"""
import base64, glob, json, math, os, re, sys
import numpy as np
from scipy.optimize import minimize

REGIONS = ['oc1', 'kr', 'euw1', 'na1']
LANGS = {'en': 'en_US', 'zh-CN': 'zh_CN', 'zh-TW': 'zh_TW', 'ko': 'ko_KR', 'ja': 'ja_JP', 'vi': 'vi_VN', 'es': 'es_ES', 'pt-BR': 'pt_BR', 'fr': 'fr_FR', 'de': 'de_DE'}
STEP = .003
T = np.arange(8)[:, None] - np.arange(8)[None]


def read(folder):
    """The newest patch and the one before: {(patch, region): file}"""
    D = {}
    for f in glob.glob(folder + '/**/*.npz', recursive=True):
        m = re.fullmatch(r'(\d+)\.(\d+)-(\w+)\.npz', os.path.basename(f))
        if m and m[3] in REGIONS:
            D[(int(m[1]), int(m[2])), m[3]] = np.load(f)
    P = sorted({p for p, _ in D})[-2:]
    return {k: v for k, v in D.items() if k[0] in P}, P


def cells(D, ids):
    """games and wins: patch-region, rank, role, champion"""
    keys = sorted(D)
    B = np.zeros((len(keys), 8, 5, len(ids), 2))
    for k, key in enumerate(keys):
        at = [ids.index(i) for i in D[key]['ids'].tolist()]
        B[k][:, :, at] = D[key]['base']
    return keys, B


def cov(th, keys):
    """Prior covariance over (patch-region, rank): shared level and curve, a shift per region, one per patch, a little noise per cell"""
    a, b, l, reg, pat, cell = np.exp(th[:6])
    K = a + b * np.exp(-T ** 2 / (2 * l * l))
    G = len(keys)
    S = np.kron(np.ones((G, G)), K)
    R = np.array([[reg * (x[1] == y[1]) + (pat * (x[0] == y[0]) if len({k[0] for k in keys}) > 1 else 0) for y in keys] for x in keys])
    return S + np.kron(R, np.ones((8, 8))) + cell * np.eye(8 * G), K


def strength(keys, B, pairs):
    """Posterior per (role, champion). x = 4 (win share - 1/2), close to log odds and without bias in small cells; its variance is 4/games."""
    slots = B[..., 0].sum((0, 1, 3))
    obs = []
    for r, c in pairs:
        n, w = B[:, :, r, c, 0].ravel(), B[:, :, r, c, 1].ravel()
        ok = n > 0
        obs.append((ok, 4 * (w[ok] / n[ok] - .5), 4 / n[ok], math.log10(n.sum() / slots[r]) + 2))

    def nll(th):
        S, _ = cov(th, keys)
        s = 0
        for ok, x, v, lp in obs:
            C = S[np.ix_(ok, ok)] + np.diag(v)
            L = np.linalg.cholesky(C)
            z = np.linalg.solve(L, x - th[6] - th[7] * lp)
            s += np.log(np.diag(L)).sum() + .5 * z @ z
        return s + .5 * ((th[2] - 1) / .5) ** 2 + .5 * ((th[4] - math.log(.0009)) / 1) ** 2 + .5 * ((th[5] - math.log(1e-4)) / 1.5) ** 2 + .5 * ((th[3] - math.log(5e-4)) / 1.5) ** 2
    th = minimize(nll, np.array([math.log(v) for v in (.002, .001, 3, 5e-4, 9e-4, 1e-4)] + [0, 0]), method='L-BFGS-B',
                  bounds=[(-12, -2)] * 2 + [(0, 2.5)] + [(-12, -3)] * 3 + [(-1, 1)] * 2, options=dict(maxiter=40)).x
    S, K = cov(th, keys)
    now = max(k[0] for k in keys)
    several = len({k[0] for k in keys}) > 1
    a, b, l, reg, pat, cell = np.exp(th[:6])
    out = {}
    for (r, c), (ok, x, v, lp) in zip(pairs, obs):
        mu = th[6] + th[7] * lp
        Ci = np.linalg.inv(S[np.ix_(ok, ok)] + np.diag(v))
        one = np.ones((8, 8))
        P = np.vstack([np.hstack([K + (pat * one if several and k[0] == now else 0) + (reg * one if k[1] == g else 0) for k in keys])[:, ok] for g in [None] + REGIONS])
        m = mu + P @ Ci @ (x - mu)
        own = np.concatenate([np.diag(K) + (pat if several else 0) + (reg if g else 0) for g in [None] + REGIONS])
        sd = np.sqrt(np.maximum(1e-6, own - np.einsum('ij,jk,ik->i', P, Ci, P)))
        out[r, c] = m.reshape(5, 8), sd.reshape(5, 8)
    return out, th


def effects(D, ids, RL, key):
    """What a pair adds beyond the two champions themselves. The spread of these effects is itself read from the games."""
    A = np.zeros((5, 5, len(ids), len(ids), 2))
    for d in D.values():
        at = np.array([ids.index(i) for i in d['ids'].tolist()])
        A[:, :, at[:, None], at] += d[key]
    out, spread, cell, sign = {}, {}, {}, -1 if key == 'vs' else 1
    for r in range(5):
        for q in range(r if key == 'vs' else r + 1, 5):
            n, w = (A[r, q][np.ix_(RL[r], RL[q])][..., k] for k in (0, 1))
            if key == 'vs' and r == q:
                n = n * ~np.eye(len(RL[r]), dtype=bool)
            x = np.where(n > 0, 4 * (w / np.maximum(n, 1) - .5), 0)
            a, b = np.zeros(len(RL[r])), np.zeros(len(RL[q]))  # what each of the two does on average
            for _ in range(6):
                a = (n * (x - sign * b)).sum(1) / np.maximum(n.sum(1), 1)
                b = sign * (n * (x - a[:, None])).sum(0) / np.maximum(n.sum(0), 1)
            e, v, ok = x - a[:, None] - sign * b, 4 / np.maximum(n, .01), n > 0
            # fitting the two averages takes a little of the scatter away; without this the spread comes out too small
            left = np.maximum(.2 * v, v - 4 / np.maximum(n.sum(1), 1)[:, None] - 4 / np.maximum(n.sum(0), 1) + 4 / n.sum())
            if key == 'vs' and r == q:
                ok &= np.arange(len(RL[r]))[:, None] < np.arange(len(RL[r]))  # the other half are the same games seen from the other side
            cell[r, q] = e, left, n, ok
    for same in (True, False):  # the same lane against each other, and all others: tables of one kind have a similar spread
        T_ = [k for k in cell if (k[0] == k[1]) == same]
        if T_:
            usual = narrow(np.concatenate([cell[k][0][cell[k][3]] for k in T_]), np.concatenate([cell[k][1][cell[k][3]] for k in T_]), .04)[1]
            for k in T_:
                e, left, n, ok = cell[k]
                spread[k] = narrow(e[ok], left[ok], usual, .25)[1]
                out[k] = np.where(n > 0, e * spread[k] ** 2 / (spread[k] ** 2 + 4 / np.maximum(n, .01)), 0)
    return out, spread


def narrow(x, v, guess, loose=1.2):
    """Pulls every x towards 0 by its own error v. How far they really spread is read from all of them together."""
    f = lambda t: .5 * (np.log(v + math.exp(t[0])) + x ** 2 / (v + math.exp(t[0]))).sum() + .5 * ((t[0] - 2 * math.log(guess)) / (2 * loose)) ** 2
    s2 = math.exp(minimize(f, [2 * math.log(guess)], method='Nelder-Mead').x[0])
    return x * s2 / (s2 + v), math.sqrt(s2)


def lines(D, ids, name, *also):
    """The per-game lines of all files, with champions as places in ids; last, whether a line is from the newest patch"""
    out, now = [], max(p for p, _ in D)
    for (p, _), d in D.items():
        if name in d.files and len(d[name]):
            at, X = np.array([ids.index(i) for i in d['ids'].tolist()]), d[name].astype(np.int64)
            k = 3 if name == 'row' else 2
            X[:, k:k + 10] = at[X[:, k:k + 10]]
            out.append([X] + [d[a] for a in also] + [np.full(len(X), p == now)])
    return [np.concatenate(x) for x in zip(*out)] if out else None


def by_length(R, n):
    """Is a champion better in short or in long games? Under 25 minutes, to 30, to 35, to 40, over 40."""
    W, b = np.zeros((5, n, 5, 2)), np.digitize(R[:, 2], [25, 30, 35, 40])
    for s in (0, 1):
        for r in range(5):
            np.add.at(W, (r, R[:, 3 + 5 * s + r], b), np.stack([np.ones(len(R)), R[:, 1] == 1 - s], 1))
    A, t = W.sum(2), np.zeros((5, n, 5))
    for k in range(5):
        ok = (W[..., k, 0] >= 5) & (A[..., 0] > W[..., k, 0])
        t[ok, k], _ = narrow(4 * (W[ok][:, k, 1] / W[ok][:, k, 0] - A[ok][:, 1] / A[ok][:, 0]), 4 * (1 / W[ok][:, k, 0] - 1 / A[ok][:, 0]), .08)
    return t


def mixed(cols, fixed, y, n):
    """Least squares with one group of champions per entry of cols: (blue champion, red champion). Each group has a spread of its own."""
    from scipy.sparse import csr_matrix, hstack
    m = len(y)
    i = np.arange(m)
    X = hstack([csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[i, i], np.r_[a, b])), (m, n)) for a, b in cols] + [csr_matrix(np.column_stack(fixed + [np.ones(m)]))]).tocsr()
    XX, Xy, yy = (X.T @ X).toarray(), X.T @ y, y @ y
    g, s2 = len(cols), y.var()
    tau = np.full(g, .03 * s2)
    for _ in range(40):
        A = np.linalg.inv(XX / s2 + np.diag(np.r_[np.repeat(1 / tau, n), np.full(len(fixed) + 1, 1e-12)]))
        b = A @ Xy / s2
        seen = np.diag(XX)[:g * n].reshape(g, n) > 0
        tau = np.array([((b[k * n:(k + 1) * n] ** 2 + np.diag(A)[k * n:(k + 1) * n])[seen[k]]).mean() for k in range(g)])
        s2 = (yy - 2 * b @ Xy + b @ XX @ b + np.trace(A @ XX)) / m
    return b[:g * n].reshape(g, n), b[g * n:-1], math.sqrt(s2)


def deaths(y, who, n):
    """y = deaths before 15 minutes; who = the champions that may matter. Returns the log of how much each one multiplies them."""
    from scipy.special import gammaln
    u, base = np.zeros((len(who), n)), math.log(y.mean())
    kap = np.full(len(who), 30.)
    for turn in range(15):
        mu = np.exp(base + sum(u[k][w] for k, w in enumerate(who)))
        phi = max(1, ((y - mu) ** 2 / mu).mean())
        for k, w in enumerate(who):
            E, Y = np.bincount(w, mu / np.exp(u[k][w]), n) / phi, np.bincount(w, y, n) / phi
            if turn in (0, 1, 2, 5, 9):
                e, d = E[E > 0], Y[E > 0]
                L = np.exp(np.linspace(1, 7, 25))
                kap[k] = L[np.argmax([(gammaln(d + q) - gammaln(q) + q * math.log(q) - (d + q) * np.log(e + q)).sum() for q in L])]
            new = np.log((Y + kap[k]) / (E + kap[k]))
            mu *= np.exp(new[w] - u[k][w])
            u[k] = new
        base += math.log(y.sum() / mu.sum())
    return u, math.exp(base)


def laning(E, n, vs, RL, share):
    """Per role and champion: gold it wins in its lane, how often it dies early, how often its opponent does, and what a jungler does to each lane."""
    B, R, lead, dead = E[:, 2:7], E[:, 7:12], E[:, 12:17].astype(float), E[:, 17:27].astype(float)
    at = [np.full(n, -1) for _ in range(5)]
    for r in range(5):
        at[r][RL[r]] = np.arange(len(RL[r]))

    def opp(r):
        i, j = at[r][B[:, r]], at[r][R[:, r]]
        return np.where((i >= 0) & (j >= 0), vs[r, r][i, j], 0)
    mid = lambda v, r: v - (v * share[r]).sum()
    G, JG, V, wm, sd = {}, {}, {}, {}, {}
    for r in (0, 2):
        (g, j), (w,), sd[r] = mixed([(B[:, r], R[:, r]), (B[:, 1], R[:, 1])], [opp(r)], lead[:, r], n)
        G[r], JG[r], wm[r] = mid(g, r), mid(j, 1), w
    (g,), (wm[1],), sd[1] = mixed([(B[:, 1], R[:, 1])], [opp(1)], lead[:, 1], n)
    G[1] = mid(g, 1)
    (g, h, j), (wm[3], wm[4]), sd[3] = mixed([(B[:, 3], R[:, 3]), (B[:, 4], R[:, 4]), (B[:, 1], R[:, 1])], [opp(3), opp(4)], lead[:, 3] + lead[:, 4], n)
    G[3], G[4], JG[3] = mid(g, 3), mid(h, 4), mid(j, 1)
    base = {}
    for q in (0, 2, 3, 4):  # both sides of every game: the one who may die, his opponent, the jungler who may come, and the other two of the bottom lane
        us, them = np.r_[B, R], np.r_[R, B]
        who = [us[:, q], them[:, q], them[:, 1]] + ([them[:, 7 - q], us[:, 7 - q]] if q > 2 else [])
        u, base[q] = deaths(np.r_[dead[:, q], dead[:, 5 + q]], who, n)
        V[q] = [mid(u[0], q), mid(u[1], q), mid(u[2], 1)] + ([mid(u[3], 7 - q), mid(u[4], 7 - q)] if q > 2 else [])
    num = np.array([np.bincount(np.r_[B[:, r], R[:, r]], minlength=n) for r in range(5)])
    k = lambda x: round(1000 * float(x))
    out = []
    for r in range(5):
        for c in RL[r]:
            o = dict(r=r, id=c, n=int(num[r, c]), g=round(float(G[r][c])))
            if r == 1:
                o.update(jg=[round(float(JG[q][c])) for q in (0, 2, 3)], jd=[k(V[q][2][c]) for q in (0, 2, 3, 4)])
            else:
                o.update(v=k(V[r][0][c]), p=k(V[r][1][c]))
            if r > 2:
                o.update(o=k(V[7 - r][3][c]), m=k(V[7 - r][4][c]))
            out.append(o)
    return out, dict(gsd=[round(sd[r]) for r in (0, 1, 2, 3)], gwm=[round(float(wm[r])) for r in range(5)], dbase=[round(base[3], 3), round(base[4], 3)], gbot=1)


BOOT = {3006, 3008, 3009, 3020, 3047, 3111, 3158}
UP = {3040: 3003, 3042: 3004, 3121: 3119, 2530: 2526}  # what an item turns into by itself
REACT = {3156, 3139, 3033, 3165, 6609, 6695, 3102, 3091, 4401, 3135}  # bought in answer to the other team
SITU = REACT | {3075, 3143, 3110, 2504, 3065, 6664, 3157, 3036, 3153, 6653, 3071, 6694, 3814, 3026, 6333, 3053}


def fact(i, x, F):
    """Kind of an item and what it is good against: from the list, or for a new item from its stats and text"""
    if str(i) in F['items']:
        return F['items'][str(i)]
    s, d, g = x.get('stats', {}), re.sub('<[^>]+>', ' ', x.get('description', '')), x['gold']['total']
    ar, mr, w = s.get('FlatArmorMod', 0), s.get('FlatSpellBlockMod', 0), {}
    pct = lambda what: next((int(m) / 100 for m in re.findall(r'(\d+)\s*%\s+' + what, d)), 0)
    flat = lambda what: next((int(m) for m in re.findall(r'(\d+)\s+' + what, d)), 0)
    if ar: w['ar'] = round(20 * ar / g, 2)
    if mr: w['mr'] = round(20 * mr / g, 2)
    if pct('Armor Penetration'): w['ap'] = pct('Armor Penetration')
    if pct('Magic Penetration'): w['mp'] = pct('Magic Penetration')
    if flat('Lethality') or flat('Magic Penetration'): w['fl'] = round(flat('Lethality') / 18 + flat('Magic Penetration') / 15, 2)
    if 'Wounds' in d: w['gw'] = 1
    if 'Tenacity' in d: w['tn'] = 1
    if s.get('FlatCritChanceMod') or 'Critical Strike Chance' in d: w['cr'] = 1
    ad, ap = s.get('FlatPhysicalDamageMod') or s.get('PercentAttackSpeedMod') or w.get('cr'), s.get('FlatMagicDamageMod')
    k = 's' if 'Heal and Shield Power' in d else 'x' if ad and ap else 'm' if ap else 'd' if ad else 't'
    return dict(k=k, **({'w': w} if w else {}))


def builds(E, W, D, ids, RL, share, item, champ, F):
    """What is finished first, second and third, what comes later or instead, and what kind of opponent each champion is"""
    n = len(ids)
    role, who = np.tile(np.r_[np.arange(5), np.arange(5)], len(E)), E[:, 2:12].ravel()
    won = np.where(np.tile(np.repeat([0, 1], 5), len(E)) == 0, np.repeat(E[:, 1], 10), 1 - np.repeat(E[:, 1], 10))
    X = W.reshape(-1, 7).copy()
    for a, b in UP.items():
        X[X == a] = b
    gone = [i for i in np.unique(X).tolist() if i and not (i in item and item[i]['gold']['purchasable'] and item[i].get('inStore') is not False)]
    if gone:  # no longer in the shop: the items after it move up
        X[np.isin(X, gone)] = 0
        X[:, 1:] = np.take_along_axis(X[:, 1:], np.argsort(X[:, 1:] == 0, axis=1, kind='stable'), 1)
    kind = {i: fact(i, x, F) for i, x in item.items()}
    kit = np.zeros((5, n, 11))
    for d in D.values():
        if 'kit' in d.files:
            kit[:, [ids.index(i) for i in d['ids'].tolist()]] += d['kit']
    raw = []
    for r in range(5):
        for c in RL[r]:
            m = (role == r) & (who == c)
            Y, y = X[m], won[m]
            if len(Y) < 40 or (Y[:, 3] > 0).sum() < 8:
                continue
            one, two = np.zeros(10000), np.zeros(10000)  # how often as first item, and anywhere in the first three
            np.add.at(one, Y[Y[:, 1] > 0, 1], 1)
            for s in (1, 2, 3):
                np.add.at(two, Y[Y[:, s] > 0, s], 1)
            top = np.argsort(-two)[:9]
            top = top[two[top] > 0]
            best = None
            for i in top:
                A = Y[Y[:, 1] == i]
                for j in top:
                    if j == i or best and one[i] / one.sum() < .02:
                        continue
                    C = A[A[:, 2] == j]
                    p2 = (len(C) + 8 * two[j] / two.sum()) / ((A[:, 2] > 0).sum() + 8)
                    for k in top:
                        if k in (i, j):
                            continue
                        p3 = ((C[:, 3] == k).sum() + 8 * two[k] / two.sum()) / ((C[:, 3] > 0).sum() + 8)
                        p = one[i] / one.sum() * p2 * p3
                        if not best or p > best[0]:
                            best = p, [int(i), int(j), int(k)]
            b = np.bincount(Y[Y[:, 0] > 0, 0], minlength=10000)
            late = {}
            for s in (4, 5, 6):
                ok = Y[:, s] > 0
                g = ok.sum()
                if g < 5:
                    continue
                mean = y[ok].mean()
                for i in np.unique(Y[ok, s]).tolist():
                    q = ok & (Y[:, s] == i)
                    a = late.setdefault(i, [0., 0., 0., 0.])
                    a[0] += q.sum(); a[1] += y[q].sum() - mean * q.sum(); a[2] += s * q.sum(); a[3] += q.sum() / g * min(g, 60)
            tot = sum(a[3] for a in late.values()) or 1
            raw.append(dict(id=c, r=r, g=len(Y), c=best[1], b=int(b.argmax()) if b.any() else 0, late={i: (100 * a[1] / a[0], a[0], 100 * a[3] / tot, a[2] / a[0]) for i, a in late.items() if a[0] >= 3}))
    # an item that everybody buys when ahead looks good on every champion: keep a quarter of that shared part
    M = {}
    for L in raw:
        for i, (d, g, s, _) in L['late'].items():
            q = M.setdefault(i, [0, 0]); q[0] += g; q[1] += g * d
    M = {i: x / (w + 400) for i, (w, x) in M.items()}
    all_ = sorted({i for L in raw for i in L['c']} | {i for L in raw for i in L['late']})
    ix = {i: k for k, i in enumerate(all_)}
    V, Sh = np.zeros((len(raw), len(all_))), np.zeros((len(raw), len(all_)))
    for k, L in enumerate(raw):
        for i in L['c']: V[k, ix[i]] += 1
        for i, (_, _, s, _) in L['late'].items(): V[k, ix[i]] += s / 100; Sh[k, ix[i]] = s
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    K = np.maximum(0, U @ U.T) ** 3
    np.fill_diagonal(K, 0)
    G = np.array([L['g'] for L in raw]) ** .25
    K = K * G
    near = (K @ Sh) / (K.sum(1, keepdims=True) + .15 * np.median(G))
    # what an opponent is like: magic share, basic attacks, healing, control, shields, and how tough it is at level 13
    w = np.array([share[L['r']][L['id']] for L in raw])
    per = lambda f: np.array([f(kit[L['r'], L['id']]) for L in raw])
    rate = lambda k: per(lambda x: (x[k] + 0) / max(1, x[1]))
    roles_ = np.array([L['r'] for L in raw])

    def index(v):
        o = np.zeros(len(v))
        for r in range(5):
            q = roles_ == r
            o[q] = np.clip(100 * v[q] / max(1e-9, (w[q] * v[q]).sum() / w[q].sum()), 0, 400)
        return o
    magic = per(lambda x: 100 * x[2] / max(1, x[2] + x[3] + x[4]))
    st = lambda i: np.array([item.get(i, {}).get('stats', {}).get(k, 0) for k in ('FlatHPPoolMod', 'FlatArmorMod', 'FlatSpellBlockMod')], float)
    grow = 13 * (.7025 + .0175 * 13)
    body = []
    for L in raw:
        s = champ[ids[L['id']]]['stats']
        body.append(np.array([s['hp'] + grow * s['hpperlevel'], s['armor'] + grow * s['armorperlevel'], s['spellblock'] + grow * s['spellblockperlevel']]) + .85 * sum(st(i) for i in L['c']) + st(L['b']))
    body = np.array(body)
    mean = (w[:, None] * body).sum(0) / w.sum()
    shot = np.array([100 * np.mean([bool((item.get(i, {}).get('stats', {})).get('PercentAttackSpeedMod') or kind.get(i, {}).get('w', {}).get('cr')) for i in L['c']]) for L in raw])
    P = np.column_stack([magic, shot, index(rate(8)), index(rate(7)), np.clip(rate(6) / 100, 0, 1), body - mean])
    avg = sum((w[roles_ == r, None] * P[roles_ == r]).sum(0) / w[roles_ == r].sum() for r in range(5))
    out, used = [], set(BOOT)
    for k, L in enumerate(raw):
        own, pick = set(L['c']), {}
        letters = {kind.get(i, {}).get('k', '')[:1] for i in own | {i for i, x in L['late'].items() if x[2] >= 8}} - {''}
        for i, (d, g, s, sl) in L['late'].items():
            if s >= 1.5 and kind.get(i, {}).get('k'):
                v = (.4 if i in REACT else .8) * (d - M.get(i, 0)) * g / (g + 1500) + .25 * M.get(i, 0)
                pick[i] = [round(v + .8 * math.log((s + 2) / 18) - (.8 if i in REACT else 0), 1), round(s), round(sl, 1)]
        for i in SITU:
            if i in pick or i in own or i not in kind:
                continue
            s = near[k, ix[i]] if i in ix else 0
            if s >= 1.5 or s >= .5 and set(kind[i].get('k', '')) & letters:
                pick[i] = [round(max(-2.4, -1.7 + .35 * math.log((s + .3) / 3) - (.4 if i in REACT else 0)), 1), -1 - round(float(s)), 4.5]
        e = P[k]
        out.append(dict(id=ids[L['id']], r=L['r'], g=L['g'], c=[L['c']], b=[L['b'] or 3047], i={str(i): v for i, v in sorted(pick.items(), key=lambda z: -z[1][0])},
                        e=[round(e[0]), round(e[1]), round(e[2]), round(e[3]), round(float(e[4]), 2)] + [round(float(x)) for x in e[5:]]))
        used |= own | set(pick) | {L['b'] or 3047}
    used |= {3033, 3165, 3075, 6609} & set(item)
    its = [dict(id=i, g=item[i]['gold']['total'], **kind[i]) for i in sorted(used) if i in item]
    ok = lambda q: [i for i in q if i in used]
    return dict(avg=[round(avg[0] / 500, 3), round(avg[1] / 100, 2), round(avg[4], 2), round(float(mean[1]), 1), round(float(mean[2]), 1), round(float(mean[0]))],
                one=[ok(g) for g in F['one'] if len(ok(g)) > 1], alike=[q for q in F['alike'] if len(ok(q)) == 2], items=its, lanes=out)


def model(D, P):
    ids = sorted({i for d in D.values() for i in d['ids'].tolist()})
    keys, B = cells(D, ids)
    tot = B[..., 0].sum((0, 1))
    pairs = [(r, c) for r in range(5) for c in range(len(ids)) if tot[r, c] >= max(25, .0003 * tot[r].sum())]
    post, th = strength(keys, B, pairs)
    RL = [[c for q, c in pairs if q == r] for r in range(5)]
    vs, sv = effects(D, ids, RL, 'vs')
    duo, sw = effects(D, ids, RL, 'duo')
    return dict(ids=ids, keys=keys, B=B, tot=tot, pairs=pairs, post=post, th=th, RL=RL, vs=vs, sv=sv, duo=duo, sw=sw, share=tot / tot.sum(1, keepdims=True))


def main(folder, dest, shelf=None):
    """shelf: a folder with Data Dragon's item.json and champion.json; from the web if not given"""
    import time, urllib.request
    D, P = read(folder)
    E, R = lines(D, sorted({i for d in D.values() for i in d['ids'].tolist()}), 'early', 'build'), lines(D, sorted({i for d in D.values() for i in d['ids'].tolist()}), 'row')
    if not E or len(E[0]) < 8000:
        return print(f'Only {len(E[0]) if E else 0} games with a timeline so far: too few to publish.')
    use = E[2] if E[2].sum() >= 6000 else np.ones(len(E[0]), bool)  # builds follow the newest patch as soon as it has enough games
    dd = 'https://ddragon.leagueoflegends.com'
    get = (lambda f: json.load(open(f'{shelf}/{f}.json', encoding='utf-8'))) if shelf else (lambda f: json.load(urllib.request.urlopen(f'{dd}/cdn/{ver}/data/en_US/{f}.json', timeout=30)))
    ver = None if shelf else json.load(urllib.request.urlopen(dd + '/api/versions.json', timeout=30))[0]
    item = {int(i): x for i, x in get('item')['data'].items() if int(i) < 10000}
    champ = {int(x['key']): x for x in get('champion')['data'].values()}
    F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'facts.json')))
    M = model(D, P)
    ids, RL, n = M['ids'], M['RL'], len(M['ids'])
    lan, k = laning(E[0], n, M['vs'], RL, M['share'])
    t = by_length(R[0], n)
    now, m3 = P[-1], lambda x: [round(1000 * float(v)) for v in x]
    S = []
    for r, c in M['pairs']:
        m, sd = M['post'][r, c]
        S.append(dict(r=r, id=ids[c], g=int(M['tot'][r, c]), pk=round(100 * float(M['share'][r, c]), 2), t=m3(t[r, c]), th=[m3(x) for x in m], sd=[m3(sd[0]), m3(sd[1:].mean(0))]))
    Q = []
    for name, T_ in (('vs', M['vs']), ('with', M['duo'])):
        for (a, b), X in sorted(T_.items()):
            Q.append(dict(type=name, a=a, b=b, rows=X.shape[0], cols=X.shape[1], q=base64.b64encode(np.clip(np.round(X / STEP), -127, 127).astype(np.int8).tobytes()).decode()))
    for o in lan:
        o['id'] = ids[o['id']]
    games = {g: int(sum(int(d['games']) for (p, q), d in D.items() if q == g and p == now)) for g in REGIONS}
    k.update(scale=[1] * 8, sv={f'{a}{b}': round(v, 4) for (a, b), v in M['sv'].items()}, sw={f'{a}{b}': round(v, 4) for (a, b), v in M['sw'].items()}, pool=int(2 * M['tot'].sum() / 10))
    about = dict(patch=f'{now[0] + 10}.{now[1]}', v=f'{now[0]}.{now[1]}', at=time.strftime('%Y-%m-%d', time.gmtime()), games=games, early=len(E[0]), seq=int(M['B'][..., 0].sum() / 10))
    B = builds(E[0][use], E[1][use], D, ids, RL, M['share'], item, champ, F)
    fresh = dict(i={x['id']: {} for x in B['items'] if x['id'] not in F['icons']}, c={c: dict(key=champ[c]['id']) for c in ids if c not in F['champions']})
    if fresh['i'] or fresh['c']:  # younger than the site's own pictures and names: send their names along
        for lang, code in LANGS.items():
            for f in ('item', 'champion'):
                x = get(f) if code == 'en_US' or shelf else json.load(urllib.request.urlopen(f'{dd}/cdn/{ver}/data/{code}/{f}.json', timeout=30))
                N = {int(v['key']): v['title'].split(' · ')[0] if lang == 'zh-CN' else v['name'] for v in x['data'].values()} if f == 'champion' else {int(k): re.sub('<[^>]+>', '', v['name']) for k, v in x['data'].items()}
                for i, o in fresh[f[0]].items():
                    o[lang] = N.get(i, '')
    os.makedirs(dest, exist_ok=True)
    js = lambda o: json.dumps(o, separators=(',', ':'))
    out = dict(about=about, k=k, strength=S, pairs=Q, laning=lan, items=B)
    if fresh['i'] or fresh['c']:
        out['new'] = dict(v=ver or '16.24.1', **fresh)
    open(dest + '/rift.json', 'w').write(js(out))
    open(dest + '/about.json', 'w').write(js(about))
    print(js(about), 'bytes', os.path.getsize(dest + '/rift.json'))
    return M, out


if __name__ == '__main__':
    main(*sys.argv[1:])
