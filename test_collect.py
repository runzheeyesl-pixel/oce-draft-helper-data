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
ok('no player id on disk', not any(x in open(d + '/16.24-oc1.npz', 'rb').read() for x in (b'puuid', b'p1-', b'top1')) and set(z.files) == {'ids', 'base', 'vs', 'duo', 'gold', 'games', 'kit', 'row', 'early', 'build', 'habit', 'flow', 'item_k', 'item_n', 'seen'})
ok('gold at 15 counted', z['gold'][..., 0].sum() > 0 and abs(z['gold'][..., 1].sum()) < 1e-6)
# the lines kept per game
R, Y, W = z['row'], z['early'], z['build']
good = [n for n in seen if n % 29 and n % 17 and n % 13 and n % 11]
def drafts(n):
    P = F.match(n, 'OC1')['info']['participants']; return tuple([int(P[0]['win'])] + [ids.index(p['championId']) for p in P])
have = collections.Counter(tuple(x) for x in np.delete(R, [0, 2], 1).tolist())
ok('one line per game, %d lines, right champions and winner' % len(R), len(R) == z['games'] and sum((have - collections.Counter(map(drafts, good))).values()) == 0 and set(R[:, 2]) == {28} and np.bincount(R[:, 0], minlength=8).tolist() == (z['base'][..., 0].sum((1, 2)) // 10).tolist())
want = collections.Counter()
for n in good:
    if n % 5 == 0:
        _, v, w, s = F.timeline(n); g = drafts(n); k = n % 7
        want[(g[0], *g[1:], *[-50 * k] * 5, *[int(i == v - 1) for i in range(10)], *[int(i == v - 1 and (n % 2 or v in (2, 7))) for i in range(10)], *sum([[3006, 6655, 3157, 3031, 0, 0, 0] if i == s - 1 else [0] * 7 for i in range(10)], []))] += 1
have = collections.Counter(tuple(a[1:]) + tuple(b) for a, b in zip(Y.tolist(), W.reshape(-1, 70).tolist()))
ok('longer lines: %d games, leads, deaths, ganks and item order (one taken back)' % len(Y), len(Y) == len(W) > 20 and sum((have - want).values()) == 0 and sum((want - have).values()) <= 1)
L = z['flow']; want = collections.Counter()
for n in good:
    if n % 5 == 0:
        _, v, w, _ = F.timeline(n)
        for i in range(8, 20, 2):
            k = [0, 0]
            for at, who in ((13, v), (15, w)):
                if at <= i: k[(who - 1) // 5 ^ 1] += 1
            want[(i, F.match(n, 'OC1')['info']['participants'][0]['win'], -250 * (n % 7), *k)] += 1
have = collections.Counter((a[1], bool(a[3]), a[4], a[6], a[17]) for a in L.tolist()); ok('every two minutes: %d lines, lead and kills' % len(L), len(L) == 6 * len(Y) and sum((have - want).values()) == 0 and sorted(set(L[:, 0])) == list(range(len(Y))))
T = __import__('collect').Totals(F.IDS); ev = lambda t, **k: dict(timestamp=t, type=t and k.pop('type'), **k); one = {i + 1: i for i in range(10)}
Fr = [dict(participantFrames={str(i + 1): dict(totalGold=1000 + (i < 5) * 100, xp=500 + (i > 4) * 20) for i in range(10)}, events=[]) for _ in range(11)]
Fr[3]['events'] = [ev(1, type='BUILDING_KILL', teamId=100, buildingType='TOWER_BUILDING', towerType='OUTER_TURRET', killerId=7), ev(1, type='ELITE_MONSTER_KILL', monsterType='DRAGON', monsterSubType='FIRE_DRAGON', killerId=2, killerTeamId=100)]
Fr[9]['events'] = [ev(1, type='BUILDING_KILL', teamId=200, buildingType='INHIBITOR_BUILDING', killerId=0), ev(1, type='ELITE_MONSTER_KILL', monsterType='BARON_NASHOR', killerId=8), ev(1, type='ELITE_MONSTER_KILL', monsterType='DRAGON', monsterSubType='ELDER_DRAGON', killerId=1, killerTeamId=100), ev(1, type='CHAMPION_KILL', killerId=1, victimId=9, shutdownBounty=450)]
T.flows(Fr, one, 3, True); ok('towers, dragons, elder, baron, inhibitor and shutdown go to the right side', T.flow == [[0, 8, 3, True, 500, -100] + [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0] + [0, 1] + [0] * 9, [0, 10, 3, True, 500, -100] + [1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 45] + [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0]], T.flow)
K = z['kit'].sum((0, 1)); ok('damage and length summed', K[0] == 10 * z['games'] and abs(K[1] / K[0] - 1700 / 60) < 1e-6 and K[2] == 4500 * z['games'] and K[3] == 7 * K[0])
ok('never over the limit', F.bad['over'] <= 2, F.bad)
r = go(); y = np.load(d + '/16.24-oc1.npz'); ok('second run goes on from the first: %d → %d' % (z['games'], y['games']), y['games'] > z['games'] and set(seen) <= set(y['seen'].tolist()))
ok('the lines of the first run are still there', (y['row'][:len(R)] == R).all() and (y['build'][:len(W)] == W).all() and len(y['row']) == y['games'])
F.IDS.insert(3, 60); r = go(); y2 = np.load(d + '/16.24-oc1.npz'); i, j = y['ids'].tolist().index(157), y2['ids'].tolist().index(157)
ok('a new champion does not mix up the others', (y2['base'][:, :, j, 0] >= y['base'][:, :, i, 0]).all() and len(y2['ids']) == len(y['ids']) + 1, (r.stdout + r.stderr)[-300:])
ok('and the kept lines follow', (np.array(y2['ids'])[y2['row'][:len(y['row']), 3:]] == np.array(y['ids'])[y['row'][:, 3:]]).all() and (np.array(y2['ids'])[y2['early'][:len(y['early']), 2:12]] == np.array(y['ids'])[y['early'][:, 2:12]]).all())
F.EMPTY.add('GOLD'); F.FEW[0] = 9; F.asked.clear(); os.remove(d + '/16.24-oc1.npz'); r = go(); q = np.load(d + '/16.24-oc1.npz')['base'][..., 0].sum((1, 2)) // 10
ok('a rank with nobody and one with nine games do not hold up the rest: %s' % q.tolist(), q[3] == 0 and q[7] <= 9 and min(q[i] for i in (0, 1, 2, 4, 5, 6)) > 20 and F.asked['TOP'] <= 40 and 'nothing new in GOLD' in r.stdout and 'nothing new in MASTER' in r.stdout, (F.asked, r.stdout[-300:], r.stderr[-300:]))
F.EMPTY |= {'IRON', 'BRONZE', 'SILVER', 'GOLD', 'PLATINUM', 'EMERALD', 'DIAMOND'}; t0 = time.time(); r = go(); ok('nobody anywhere: stops early without an error', r.returncode == 0 and time.time() - t0 < 15, (r.returncode, r.stderr[-300:]))
F.EMPTY.clear(); F.FEW[0] = 0
r = go(RIOT_KEY='RGAPI-secret-wrong'); ok('a wrong key: says so and does not print it', r.returncode != 0 and 'RIOT_KEY' in r.stderr and 'secret-wrong' not in r.stdout + r.stderr, r.stderr[-300:])
r = go(RIOT_KEY='* RGAPI-test\n'); ok('a key pasted with a bullet in front still works', r.returncode == 0, r.stderr[-200:])
# how often one plays: a player with known times. Hours before "now" of each start, 0.5 h long; won; champion
import collect as C
H = 3.6e6; now = 2e12; G = [(1, 1, 22), (2, 0, 22), (2.8, 0, 54), (30, 1, 22), (31, 1, 22), (200, 1, 22), (201, 0, 22), (400, 1, 54)]
chain = [(now - h * H, now - h * H + .5 * H, bool(w), c) for h, w, c in G]; T = C.Totals(F.IDS); T.habits(chain, 4)
ok('gap, sitting, week and run', T.habit == [[4, 1, 0, 3, -1, 4, -2], [4, 0, 0, 2, -1, 3, -1], [4, 0, 27, 1, -1, 2, 3], [4, 1, 0, 2, -1, 1, 2], [4, 1, 168, 1, -1, 0, 1], [4, 1, 0, 2, -1, 1, -1], [4, 0, 198, 1, -1, 0, 99]], T.habit)
T = C.Totals(F.IDS); T.habits(chain[:3] + [None] + chain[4:6], 1); ok('a missing game cuts the row', T.habit == [[1, 1, 0, -1, -1, -1, 99], [1, 0, 0, -1, -1, -1, 99], [1, 1, 168, 1, -1, 0, 99]], T.habit)
T = C.Totals(F.IDS); T.habits([(now - 3 * k * H, now - 3 * k * H + H, True, 22 if k % 3 else 54) for k in range(20)], 1); ok('how many of the last 15 on this champion', [x[4] for x in T.habit] == [5, 10, 10, 5, 10] + [-1] * 14, [x[4] for x in T.habit])


class One:  # an API with one player and four games
    until, calls, n = 1e18, 0, 0
    def now(self): self.n += 1; return self.n if self.n < 400 else 2e18
    def get(self, host, path):
        self.calls += 1
        if self.n > 390: raise TimeoutError
        if '/league/' in path: return [dict(puuid='me')] if 'entries' in path else dict(entries=[])
        if path.endswith('count=40'): return ['OC1_1', 'OC1_2', 'OC1_3', 'OC1_4']
        m = F.match(int(path.split('_')[1].split('/')[0]) + 100, 'OC1'); k = int(path.split('_')[1].split('/')[0]); i = m['info']; i.update(gameVersion='16.24.1', gameDuration=1800, gameStartTimestamp=int(now - 5 * k * H), gameEndTimestamp=int(now - 5 * k * H + .5 * H)); i['participants'][k]['puuid'] = 'me'; return m
T = C.Totals(F.IDS); C.run(One(), 'oc1', T, '16.24', 0, d + '/one.npz', random.Random(1), log=lambda *a: None); z1 = np.load(d + '/one.npz')
ok('found in real answers too, and no player id kept', [x[2] for x in z1['habit'].tolist()] == [4, 4, 4] and b'me' not in open(d + '/one.npz', 'rb').read().replace(b'games', b'').replace(b'.npy', b'') or z1['habit'].tolist(), z1['habit'].tolist())
print('   file size', os.path.getsize(d + '/16.24-oc1.npz'))
