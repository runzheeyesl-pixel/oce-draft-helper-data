"""Makes up games with known answers, runs official.py on them and checks that it finds those answers again.
python test_official.py REAL_TOTALS_FOLDER DATA_DRAGON_FOLDER [games per region]"""
import json, math, os, sys, tempfile, time
import numpy as np, official as O
real, shelf = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 50000
rng = np.random.default_rng(5); D, P = O.read(real); d0 = next(iter(D.values())); ids = d0['ids'].tolist(); n = len(ids)
pick = sum(d['base'][..., 0].sum(0) for d in D.values()).astype(float); pick[pick < 20] = 0; pick /= pick.sum(1, keepdims=True)
item = {int(i): x for i, x in json.load(open(shelf + '/item.json'))['data'].items()}; F = json.load(open('facts.json'))
gp = lambda v, l: rng.multivariate_normal(np.zeros(8), v * np.exp(-O.T ** 2 / (2 * l * l)) + 1e-9 * np.eye(8), (5, n))
strong = rng.normal(0, .045, (5, n, 1)) + gp(.035 ** 2, 3); reg = rng.normal(0, .02, (4, 5, n)); old = rng.normal(0, .03, (5, n))
VS = {(r, q): rng.normal(0, .06 if r == q else .03, (n, n)) for r in range(5) for q in range(r, 5)}; DUO = {(r, q): rng.normal(0, .025, (n, n)) for r in range(5) for q in range(r + 1, 5)}
for r in range(5): VS[r, r] = (VS[r, r] - VS[r, r].T) / math.sqrt(2)
mean = np.array([sum((VS[r, q] if r <= q else -VS[q, r].T) @ pick[q] for q in range(5)) + sum((DUO[r, q] if r < q else DUO[q, r].T) @ pick[q] for q in range(5) if q != r) for r in range(5)])  # what the usual company adds
late = rng.normal(0, .1, (5, n)); gold = rng.normal(0, 350, (5, n)); jg = rng.normal(0, 150, (5, n)); base = [1.6, 0, 1.5, 1.7, 1.9]
die, kill, come, hurt, mate = (rng.normal(0, s, (5, n)) for s in (.15, .12, .1, .08, .08))
legend = [i for i, x in item.items() if i < 10000 and x['gold']['purchasable'] and x['gold']['total'] >= 2200 and str(i) in F['items'] and 'Boots' not in x.get('tags', [])]
core = {(r, c): rng.choice(legend, 7, replace=False) for r in range(5) for c in range(n)}
folder = tempfile.mkdtemp(); minutes = lambda m: np.clip(rng.normal(30, 6, m).round(), 15, 60).astype(int)


def games(m, g, shift=0):
    C = np.column_stack([rng.choice(n, int(m * 1.6), p=pick[k % 5]) for k in range(10)]); s = np.sort(C, 1); C = C[(s[:, 1:] != s[:, :-1]).all(1)][:m]
    t, L = rng.integers(0, 8, len(C)), minutes(len(C)); z = np.zeros(len(C))
    for r in range(5):
        for s in (0, 1): c = C[:, 5 * s + r]; z += (1 - 2 * s) * (strong[r, c, t] + reg[g, r, c] + shift * old[r, c] + late[r, c] * (L - 30) / 10)
        for q in range(5): a, b = C[:, r], C[:, 5 + q]; z += VS[r, q][a, b] if r <= q else -VS[q, r][b, a]
        for q in range(r + 1, 5): z += DUO[r, q][C[:, r], C[:, q]] - DUO[r, q][C[:, 5 + r], C[:, 5 + q]]
    return C, t, L, (rng.random(len(C)) < 1 / (1 + np.exp(-z))).astype(int)


def store(path, m, g, shift=0):
    C, t, L, w = games(m, g, shift); m = len(C); T = dict(ids=np.array(ids), base=np.zeros((8, 5, n, 2), np.int32), vs=np.zeros((5, 5, n, n, 2), np.int32), duo=np.zeros((5, 5, n, n, 2), np.int32), games=m, kit=np.zeros((5, n, 11)))
    for s in (0, 1):
        won = w == 1 - s; add = np.stack([np.ones(m, int), won], 1)
        for r in range(5):
            np.add.at(T['base'], (t, r, C[:, 5 * s + r]), add); np.add.at(T['kit'], (r, C[:, 5 * s + r]), np.column_stack([np.ones(m), L, *[np.full(m, 1. + k) for k in range(9)]]))
            for q in range(5): np.add.at(T['vs'], (r, q, C[:, 5 * s + r], C[:, 5 * (1 - s) + q]), add)
            for q in range(r + 1, 5): np.add.at(T['duo'], (r, q, C[:, 5 * s + r], C[:, 5 * s + q]), add)
    e = np.arange(0, m, 5); c, M = C[e], len(e); lead, dead, bags = np.zeros((M, 5)), np.zeros((M, 10), int), np.zeros((M, 10, 7), int)
    for r in range(5): lead[:, r] = gold[r, c[:, r]] - gold[r, c[:, 5 + r]] + (jg[r, c[:, 1]] - jg[r, c[:, 6]]) * (r != 1) + 900 * VS[r, r][c[:, r], c[:, 5 + r]] + rng.normal(0, 1500, M)
    for s in (0, 1):
        us, them = c[:, 5 * s:5 * s + 5], c[:, 5 - 5 * s:10 - 5 * s]
        for q in (0, 2, 3, 4): dead[:, 5 * s + q] = rng.poisson(base[q] * np.exp(die[q, us[:, q]] + kill[q, them[:, q]] + come[q, them[:, 1]] + (hurt[q, them[:, 7 - q]] + mate[q, us[:, 7 - q]] if q > 2 else 0)))
        for r in range(5):
            for k in range(M):
                L7 = core[r, us[k, r]]; o = list(L7[:3]) + list(rng.permutation(L7[3:]))[:3]; f = min(6, max(0, (L[e[k]] - 8) // 6)); b = [3006, *(o if rng.random() < .55 else rng.permutation(L7)[:6])]; bags[k, 5 * s + r, :1 + f] = b[:1 + f]
    np.savez_compressed(path, **T, row=np.column_stack([t, w, L, C]).astype(np.int16), early=np.column_stack([t[e], w[e], c, lead.round().clip(-32000, 32000), dead, dead * 0]).astype(np.int16), build=bags)


t0 = time.time()
for g, k in enumerate(O.REGIONS): store(f'{folder}/16.24-{k}.npz', N, g)
for g, k in enumerate(O.REGIONS[:2]): store(f'{folder}/16.23-{k}.npz', N, g, 1)
print('made up in %.0fs' % (time.time() - t0)); t0 = time.time(); M, out = O.main(folder, folder + '/out', shelf); print('worked out in %.0fs' % (time.time() - t0))


def like(name, est, true, w, least):
    est, true, w = map(np.asarray, (est, true, w)); w = w / w.sum(); a, b = est - (w * est).sum(), true - (w * true).sum(); r = (w * a * b).sum() / math.sqrt((w * a * a).sum() * (w * b * b).sum()); k = (w * a * b).sum() / (w * a * a).sum()
    print('  ok ' if r >= least and .8 < k < 1.25 else '  WRONG', f'{name}: agreement {r:.2f}, scale {k:.2f}')
S = out['strength']; at = {(o['r'], ids.index(o['id'])): o for o in S}; K = list(at); W = [pick[k] for k in K]
like('strength, all regions', [at[k]['th'][0][t] / 1000 for k in K for t in range(8)], [strong[k][t] + mean[k] for k in K for t in range(8)], np.repeat(W, 8), .75)
like('strength, Oceania', [at[k]['th'][1][t] / 1000 for k in K for t in range(8)], [strong[k][t] + mean[k] + reg[0][k] for k in K for t in range(8)], np.repeat(W, 8), .75)
z = np.array([(at[k]['th'][1][t] / 1000 - strong[k][t] - mean[k] - reg[0][k]) / (at[k]['sd'][1][t] / 1000) for k in K for t in range(8)]); W8 = np.repeat(W, 8); W8 = W8 / W8.sum(); print('   stated error against real error: %.2f (1 = right)' % math.sqrt((W8 * (z - (W8 * z).sum()) ** 2).sum()))
like('later in the game', [at[k]['t'][4] / 1000 for k in K], [late[k] * 1.25 for k in K], W, .45)
RL = M['RL']; pw = lambda r, q: np.outer(pick[r][RL[r]], pick[q][RL[q]]).ravel()
J = lambda T, G, R_: (np.concatenate([T[k].ravel() for k in R_]), np.concatenate([G[k][np.ix_(RL[k[0]], RL[k[1]])].ravel() for k in R_]), np.concatenate([pw(*k) for k in R_]))
like('pairs in the same lane', *J(M['vs'], VS, [(r, r) for r in range(5)]), .35); like('pairs across lanes', *J(M['vs'], VS, [k for k in VS if k[0] != k[1]]), .2); like('team-mates', *J(M['duo'], DUO, list(DUO)), .2)
print('   spread of pairs found:', {f'{a}{b}': round(v, 3) for (a, b), v in M['sv'].items() if a == b or a == 0}, 'made: .06 same lane, .03 others')
Ln = {(o['r'], ids.index(o['id'])): o for o in out['laning']}; pickr = lambda r: [k for k in K if k[0] == r]; v = lambda r, f: [f(Ln[k]) for k in pickr(r)]; ww = lambda r: [pick[k] for k in pickr(r)]
like('gold, top', v(0, lambda o: o['g']), [gold[k] for k in pickr(0)], ww(0), .8); like('gold, jungle', v(1, lambda o: o['g']), [gold[k] for k in pickr(1)], ww(1), .8); like('gold, bottom', v(3, lambda o: o['g']), [gold[k] for k in pickr(3)], ww(3), .7)
like('jungler on mid', v(1, lambda o: o['jg'][1]), [jg[2, k[1]] for k in pickr(1)], ww(1), .55)
like('dies early, mid', v(2, lambda o: o['v'] / 1000), [die[k] for k in pickr(2)], ww(2), .8); like('kills early, top', v(0, lambda o: o['p'] / 1000), [kill[k] for k in pickr(0)], ww(0), .75); like('jungler ganks bottom', v(1, lambda o: o['jd'][2] / 1000), [come[3, k[1]] for k in pickr(1)], ww(1), .7)
like('support on enemy carry', v(4, lambda o: o['o'] / 1000), [hurt[3, k[1]] for k in pickr(4)], ww(4), .6); like('support on own carry', v(4, lambda o: o['m'] / 1000), [mate[3, k[1]] for k in pickr(4)], ww(4), .6)
print('  ', out['k']['gsd'], 'made: 1500 and 2121 for two;', out['k']['gwm'], 'made: 900;', out['k']['dbase'])
L = out['items']['lanes']; hit = [L_['c'][0] == [int(x) for x in core[L_['r'], ids.index(L_['id'])][:3]] for L_ in L]; print('  ok ' if np.mean(hit) > .9 else '  WRONG', f'first three items right for {100 * np.mean(hit):.0f}% of {len(L)} champion-roles'); later = [len({int(i) for i, v in L_['i'].items() if v[1] > 0} & {int(x) for x in core[L_['r'], ids.index(L_['id'])][3:]}) for L_ in L]; print('   of the four later items found:', round(np.mean(later), 2))
I = {int(i): x for i, x in json.load(open(shelf + '/item.json'))['data'].items() if int(i) < 10000}; out1 = L[0]['c'][0][0]; I[out1] = dict(I[out1], inStore=False); E = O.lines(D2 := O.read(folder)[0], ids, 'early', 'build'); new = E[2]
B2 = O.builds(E[0][new], E[1][new], D2, ids, RL, M['share'], I, {int(x['key']): x for x in json.load(open(shelf + '/champion.json'))['data'].values()}, F)
print('  ok ' if not any(out1 in q['c'][0] or str(out1) in q['i'] for q in B2['lanes']) and B2['lanes'][0]['c'][0][:2] == L[0]['c'][0][1:] else '  WRONG', 'an item taken out of the game is taken out of the builds, the next ones move up;', int(new.sum()), 'of', len(new), 'lines are from the newest patch')
print(folder)
