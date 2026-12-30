import os, random, subprocess, sys, time, tempfile, collections
import numpy as np, fake_riot as F
F.start()
E = dict(os.environ, RIOT_HOST='http://127.0.0.1:8199/{}', DDRAGON='http://127.0.0.1:8199/dd', RIOT_KEY='RGAPI-test', NO_PROXY='127.0.0.1', no_proxy='127.0.0.1')
for k in ('HTTP_PROXY', 'http_proxy', 'ALL_PROXY'): E.pop(k, None)
d = tempfile.mkdtemp()
go = lambda **e: subprocess.run([sys.executable, 'collect.py', 'oc1', '--hours', str(18 / 3600), '--out', d], env={**E, **e}, capture_output=True, text=True)
ok = lambda t, v, x='': print('  ok ' if v else '  WRONG', t, '' if v else x)
r = go(); print('  ', (r.stdout + r.stderr).strip()[-200:])
z = np.load(d + '/16.24-oc1.npz'); ids = z['ids'].tolist(); seen = z['seen'].tolist()
want = collections.Counter(); games = 0; vs = collections.Counter()
for n in seen:
    m = F.match(n, 'OC1')['info']
    if n % 29 == 0 or n % 17 == 0 or n % 13 == 0 or n % 11 == 0: continue
    games += 1
    for p in m['participants']:
        want[F.POS.index(p['teamPosition']), p['championId'], p['win']] += 1
        for q in m['participants']:
            if q['teamId'] != p['teamId']: vs[F.POS.index(p['teamPosition']), F.POS.index(q['teamPosition']), p['championId'], q['championId']] += 1
b = z['base'].sum(0); got = collections.Counter({(r, ids[c], w): int(b[r, c, 1] if w else b[r, c, 0] - b[r, c, 1]) for r in range(5) for c in range(len(ids)) for w in (True, False)})
ok('games counted: %d of %d looked at' % (z['games'], len(seen)), abs(int(z['games']) - games) <= 1, games)
ok('champion totals match', sum(abs(got[k] - want[k]) for k in set(got) | set(want)) <= 10)
V = z['vs'][..., 0]; ok('pair totals match', sum(abs(int(V[k[0], k[1], ids.index(k[2]), ids.index(k[3])]) - n) for k, n in vs.items()) <= 50)
g = ids.index(86); ok('the stronger champion wins more', b[:, g, 1].sum() / b[:, g, 0].sum() > .55, b[:, g].sum(0))
ok('each rank gets its share', z['base'][..., 0].sum((1, 2)).min() > .7 * z['base'][..., 0].sum((1, 2)).mean(), z['base'][..., 0].sum((1, 2)))
ok('no player id on disk', not any(x in open(d + '/16.24-oc1.npz', 'rb').read() for x in (b'puuid', b'p1-', b'top1')) and set(z.files) == {'ids', 'base', 'vs', 'duo', 'gold', 'games', 'item_k', 'item_n', 'seen'})
ok('gold at 15 counted', z['gold'][..., 0].sum() > 0 and abs(z['gold'][..., 1].sum()) < 1e-6)
ok('never over the limit', F.bad['over'] <= 2, F.bad)
r = go(); y = np.load(d + '/16.24-oc1.npz'); ok('second run goes on from the first: %d → %d' % (z['games'], y['games']), y['games'] > z['games'] and set(seen) <= set(y['seen'].tolist()))
F.IDS.insert(3, 60); r = go(); y2 = np.load(d + '/16.24-oc1.npz'); i, j = y['ids'].tolist().index(157), y2['ids'].tolist().index(157)
ok('a new champion does not mix up the others', (y2['base'][:, :, j, 0] >= y['base'][:, :, i, 0]).all() and len(y2['ids']) == len(y['ids']) + 1, (r.stdout + r.stderr)[-300:])
r = go(RIOT_KEY='RGAPI-secret-wrong'); ok('a wrong key: says so and does not print it', r.returncode != 0 and 'RIOT_KEY' in r.stderr and 'secret-wrong' not in r.stdout + r.stderr, r.stderr[-300:])
r = go(RIOT_KEY='* RGAPI-test\n'); ok('a key pasted with a bullet in front still works', r.returncode == 0, r.stderr[-200:])
print('   file size', os.path.getsize(d + '/16.24-oc1.npz'))
