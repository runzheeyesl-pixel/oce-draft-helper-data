"""Counts ranked solo games from Riot's official API for one region. Keeps champions and results, never players.

python collect.py oc1 --hours 5.5        the key is read from the environment variable RIOT_KEY

What is kept, per patch and region: games and wins per rank, role and champion; per pair of champions (opponents and team-mates);
finished items per champion and role; damage, healing and control per champion and role; and gold at 15 minutes. Each game also leaves one
line without its number: rank, winner, length, the ten champions. One game in five leaves a longer line: gold leads and deaths by 15 minutes,
and the order of finished items. The numbers of counted games are kept apart, sorted, so that none is counted twice. Player ids are used to
find games and are never written to disk.
"""
import argparse, collections, json, os, random, re, sys, time, urllib.error, urllib.request
import numpy as np

CLUSTER = dict(oc1='sea', sg2='sea', tw2='sea', vn2='sea', kr='asia', jp1='asia', na1='americas', br1='americas', la1='americas', la2='americas',
               euw1='europe', eun1='europe', tr1='europe', me1='europe', ru='europe')
TIERS = ['IRON', 'BRONZE', 'SILVER', 'GOLD', 'PLATINUM', 'EMERALD', 'DIAMOND', 'MASTER']  # the last one holds Master and above
ROLES = dict(TOP=0, JUNGLE=1, MIDDLE=2, BOTTOM=3, UTILITY=4)
KIT = ['magicDamageDealtToChampions', 'physicalDamageDealtToChampions', 'trueDamageDealtToChampions', 'totalHealsOnTeammates',
       'totalDamageShieldedOnTeammates', 'timeCCingOthers', 'totalHeal', 'damageSelfMitigated', 'totalDamageTaken']
HOST = os.environ.get('RIOT_HOST', 'https://{}.api.riotgames.com')


class Gone(Exception):
    """The answer will not change by asking again."""


class Api:
    """One key, two hosts with a limit of their own. Stays under the limits that the answers themselves state."""

    def __init__(self, key, until, now=time.time, sleep=time.sleep):
        self.key, self.until, self.now, self.sleep = key, until, now, sleep
        self.sent, self.limits, self.calls = collections.defaultdict(list), collections.defaultdict(lambda: [(20, 1), (100, 120)]), 0

    def wait(self, host):
        while True:
            t, L = self.now(), self.sent[host]
            L[:] = [x for x in L if t - x < max(s for _, s in self.limits[host]) + 1]
            need = max([0] + [L[-n] + s + .05 - t for n, s in self.limits[host] if len(L) >= n])
            if need <= 0:
                L.append(t)
                return
            self.sleep(need)

    def get(self, host, path):
        for attempt in range(7):
            if self.now() > self.until:
                raise TimeoutError
            self.wait(host)
            self.calls += 1
            q = urllib.request.Request(HOST.format(host) + path, headers={'X-Riot-Token': self.key, 'User-Agent': 'oce-draft-helper/1'})
            try:
                with urllib.request.urlopen(q, timeout=20) as r:
                    said = r.headers.get('X-App-Rate-Limit')
                    if said:
                        self.limits[host] = [(max(1, int(int(a) * .95)), int(b)) for a, b in (x.split(':') for x in said.split(','))]
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    self.sleep(float(e.headers.get('Retry-After') or 10) + 1)
                elif e.code in (401, 403):
                    sys.exit(f'The key was refused ({e.code}). Check the secret RIOT_KEY.')  # never prints the key
                elif e.code < 500:
                    raise Gone(e.code)
                else:
                    self.sleep(2 ** attempt)
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                self.sleep(2 ** attempt)
        raise Gone('no answer')


class Totals:
    def __init__(self, ids, finished=(), boots=()):
        self.ids, self.at, self.finished, self.boots = list(ids), {c: i for i, c in enumerate(ids)}, set(finished), set(boots)
        n = len(self.ids)
        self.base = np.zeros((8, 5, n, 2), np.int32)       # rank, role, champion: games, wins
        self.vs = np.zeros((5, 5, n, n, 2), np.int32)      # role and champion on the winning-count side, then the opponent's
        self.duo = np.zeros((5, 5, n, n, 2), np.int32)     # role a < role b on the same team
        self.item = collections.Counter()                  # (role, champion, item, won)
        self.gold = np.zeros((5, n, 3))                    # role, champion: games, sum and sum of squares of the lead at 15 minutes
        self.kit = np.zeros((5, n, 2 + len(KIT)))          # role, champion: games, minutes, then the sums named in KIT
        self.row = []                                      # a game: rank, blue won, minutes, ten champions (blue top to support, then red)
        self.early = []                                    # rank, blue won, ten champions, blue's five leads at 15, ten times deaths, ten times ganked
        self.build = []                                    # the same games: for each of the ten, boots and up to six finished items in order
        self.flow = []                                     # the same games every two minutes: see flows()
        self.habit = []                                    # does it matter how often one plays? see habits()
        self.seen, self.games = set(), 0

    def add(self, match, tier):
        """Counts one game. False if it is not a full five-against-five on known champions."""
        P, side = match['info']['participants'], {100: [0] * 5, 200: [0] * 5}
        for p in P:
            r, c = ROLES.get(p.get('teamPosition')), self.at.get(p['championId'])
            if r is None or c is None or p['teamId'] not in side or side[p['teamId']][r]:
                return False
            side[p['teamId']][r] = (c + 1, bool(p['win']), [p.get(f'item{i}', 0) for i in range(6)], p)
        if not all(all(s) for s in side.values()):
            return False
        A, B, minutes = side[100], side[200], match['info'].get('gameDuration', 0) / 60
        for us, them in ((A, B), (B, A)):
            for r, (c, won, items, p) in enumerate(us):
                self.base[tier, r, c - 1] += (1, won)
                self.kit[r, c - 1] += [1, minutes] + [p.get(k) or 0 for k in KIT]
                for i in {x for x in items if x}:
                    self.item[r, self.ids[c - 1], i, won] += 1
                for q, (d, *_) in enumerate(them):
                    self.vs[r, q, c - 1, d - 1] += (1, won)
                for q in range(r + 1, 5):
                    self.duo[r, q, c - 1, us[q][0] - 1] += (1, won)
        self.games += 1
        self.row.append([tier, A[0][1], min(250, round(minutes))] + [x[0] - 1 for x in A + B])
        return True

    def early_game(self, match, timeline, tier):
        """Gold leads over the player in the same role at 15 minutes, deaths before that, and what was finished in which order."""
        F, P = timeline['info']['frames'], match['info']['participants']
        if len(F) < 16:
            return
        seat = {p['participantId']: (p['teamId'] == 200) * 5 + ROLES[p['teamPosition']] for p in P}  # 0-4 blue, 5-9 red
        champ, gold = [0] * 10, [0] * 10
        for p in P:
            champ[seat[p['participantId']]] = self.at[p['championId']]
        for k, v in F[15]['participantFrames'].items():
            gold[seat[int(k)]] = v['totalGold']
        dead, ganked, bag, shoe = [0] * 10, [0] * 10, [[] for _ in range(10)], [0] * 10
        for e in (e for f in F for e in f.get('events') or []):
            kind = e.get('type')
            if kind == 'CHAMPION_KILL' and e['timestamp'] < 900000 and e.get('victimId') in seat:
                v = seat[e['victimId']]
                dead[v] += 1
                ganked[v] += (6 if v < 5 else 1) in [seat.get(q) for q in [e.get('killerId'), *(e.get('assistingParticipantIds') or [])]]
            elif kind == 'ITEM_PURCHASED' and e.get('participantId') in seat:
                s, i = seat[e['participantId']], e['itemId']
                if i in self.boots:
                    shoe[s] = shoe[s] or i
                elif i in self.finished:
                    bag[s].append(i)
            elif kind == 'ITEM_UNDO' and e.get('beforeId') and e.get('participantId') in seat:
                s, i = seat[e['participantId']], e['beforeId']
                if i in bag[s]:
                    del bag[s][len(bag[s]) - 1 - bag[s][::-1].index(i)]
                elif i == shoe[s]:
                    shoe[s] = 0
        for r in range(5):
            x = gold[r] - gold[5 + r]
            self.gold[r, champ[r]] += (1, x, x * x)
            self.gold[r, champ[5 + r]] += (1, -x, x * x)
        blue = next(bool(p['win']) for p in P if p['teamId'] == 100)
        self.flows(F, seat, tier, blue)
        self.early.append([tier, blue] + champ + [max(-32000, min(32000, gold[r] - gold[5 + r])) for r in range(5)] + dead + ganked)
        self.build.append([[shoe[s]] + (bag[s] + [0] * 6)[:6] for s in range(10)])

    def flows(self, F, seat, tier, blue):
        """One line every two minutes from minute 8: place of the game in early, minute, rank, blue won, blue's lead in gold and experience, then for
        blue and red: kills, outer, inner, base and nexus towers, inhibitors taken, dragons, elders, barons, heralds and grubs, gold from shutdowns / 10"""
        n, tower = np.zeros((2, 11), int), {'OUTER_TURRET': 1, 'INNER_TURRET': 2, 'BASE_TURRET': 3, 'NEXUS_TURRET': 4}
        for i, f in enumerate(F):
            for e in f.get('events') or []:
                kind = e.get('type')
                if kind == 'CHAMPION_KILL':
                    if e.get('killerId') in seat:
                        s = seat[e['killerId']] // 5
                        n[s, 0] += 1
                        n[s, 10] += (e.get('shutdownBounty') or 0) // 10
                elif kind == 'BUILDING_KILL' and e.get('teamId') in (100, 200):  # teamId is the side that lost it
                    n[int(e['teamId'] == 100), 5 if 'INHIB' in str(e.get('buildingType')) else tower.get(e.get('towerType'), 1)] += 1
                elif kind == 'ELITE_MONSTER_KILL':
                    s = {100: 0, 200: 1}.get(e.get('killerTeamId'), seat.get(e.get('killerId'), -5) // 5)
                    if s in (0, 1):
                        m = e.get('monsterType')
                        n[s, (7 if 'ELDER' in str(e.get('monsterSubType')) else 6) if m == 'DRAGON' else 8 if m == 'BARON_NASHOR' else 9] += 1
            if i >= 8 and i % 2 == 0:
                lead = [0, 0]
                for k, v in f['participantFrames'].items():
                    g = 1 if seat[int(k)] < 5 else -1
                    lead[0] += g * v['totalGold']
                    lead[1] += g * v.get('xp', 0)
                self.flow.append([len(self.early), i, tier, blue] + [max(-32000, min(32000, x)) for x in lead] + n[0].tolist() + n[1].tolist())

    def habits(self, chain, tier):
        """chain: one player's ranked games in a row, newest first: (start, end, won, champion) in ms, None where one is missing. Each game leaves
        one line without the player: rank, won, hours since the game before, which game of the sitting it was, how many of the 15 games before
        were on this champion, how many games in the 7 days before, and the run of wins (+) or losses (-) before it. -1 = not known (run: 99)."""
        part = []
        for x in chain + [None]:
            if x:
                part.append(x)
                continue
            for j in range(len(part) - 1):
                start, _, won, champ = part[j]
                old = part[j + 1:]
                gap = [(a[0] - b[1]) / 3.6e6 for a, b in zip(part[j:], old)]
                sit = next((i + 1 for i, g in enumerate(gap) if g >= 1), -1)
                week = sum(o[0] > start - 7 * 864e5 for o in old) if old[-1][0] <= start - 7 * 864e5 else -1
                run = next((i for i, o in enumerate(old) if o[2] != old[0][2]), None)
                self.habit.append([tier, won, max(0, min(999, round(gap[0]))), min(sit, 20), sum(o[3] == champ for o in old[:15]) if len(old) >= 15 else -1,
                                   week, 99 if run is None else run if old[0][2] else -run])
            part = []

    def save(self, path):
        K = list(self.item)
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, ids=np.array(self.ids), base=self.base, vs=self.vs, duo=self.duo, gold=self.gold, games=self.games, kit=self.kit,
                            row=np.array(self.row, np.int16).reshape(-1, 13), early=np.array(self.early, np.int16).reshape(-1, 37),
                            build=np.array(self.build, np.int32).reshape(-1, 10, 7), habit=np.array(self.habit, np.int16).reshape(-1, 7),
                            flow=np.array(self.flow, np.int32).reshape(-1, 28),
                            item_k=np.array(K, np.int32).reshape(-1, 4), item_n=np.array([self.item[k] for k in K], np.int64), seen=np.array(sorted(self.seen), np.int64))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, ids, *shop):
        z = np.load(path)
        old, t = z['ids'].tolist(), cls(ids, *shop)
        if [i for i in old if i not in t.at]:
            raise ValueError('a champion id has gone')
        m = np.array([t.at[i] for i in old])  # a new champion shifts the places
        t.base[:, :, m], t.gold[:, m] = z['base'], z['gold']
        t.vs[:, :, m[:, None], m], t.duo[:, :, m[:, None], m] = z['vs'], z['duo']
        t.item.update({(int(a), int(b), int(c), bool(d)): int(n) for (a, b, c, d), n in zip(z['item_k'], z['item_n'])})
        if 'row' in z.files:  # files from before this was kept do not have it
            t.kit[:, m] = z['kit']
            row, early = z['row'], z['early']
            row[:, 3:], early[:, 2:12] = m[row[:, 3:]], m[early[:, 2:12]]
            t.row, t.early, t.build, t.habit = row.tolist(), early.tolist(), z['build'].tolist(), z['habit'].tolist()
        if 'flow' in z.files:
            t.flow = z['flow'].tolist()
        t.seen, t.games = set(z['seen'].tolist()), int(z['games'])
        return t


def players(api, region, tier, rng):
    """Player ids of one rank, from a random page of its list. They live in memory only."""
    q = 'RANKED_SOLO_5x5'
    if tier == 7:
        L = []
        for league in ('master', 'grandmaster', 'challenger'):
            L += api.get(region, f'/lol/league/v4/{league}leagues/by-queue/{q}').get('entries', [])
    else:
        div, L = rng.choice(['I', 'II', 'III', 'IV']), []
        top = players.pages.get((region, tier, div), 200)
        while not L and top > 0:
            page = rng.randint(1, top)
            L = api.get(region, f'/lol/league/v4/entries/{q}/{TIERS[tier]}/{div}?page={page}')
            if not L:
                top = players.pages[region, tier, div] = page - 1  # that far there is nobody
    L = [x['puuid'] for x in L if x.get('puuid') and not x.get('inactive')]
    rng.shuffle(L)
    return L


players.pages = {}


def run(api, region, totals, patch, since, path, rng, save_every=900, log=print):
    cluster, queue, last = CLUSTER[region], {t: [] for t in range(8)}, api.now()
    now_at, empty, dry, rest = tuple(map(int, patch.split('.'))), [0] * 8, [0] * 8, [0.] * 8

    def pause(t):  # nobody there (a new season), or every game of theirs is counted: ask again in an hour, stop if that is so in all ranks
        empty[t], dry[t], queue[t], rest[t] = 0, 0, [], api.now() + 3600
        log(f'{region}: nothing new in {TIERS[t]}, back in an hour')

    try:
        while True:
            open_ = [t for t in range(8) if rest[t] <= api.now()]
            if not open_:
                break
            n = totals.base[:, :, :, 0].sum((1, 2))
            t = min(open_, key=lambda i: n[i] + rng.random())  # the rank with the fewest games is next
            if not queue[t]:
                queue[t] = players(api, region, t, rng)[:60]
                if not queue[t]:
                    empty[t] += 1
                    if empty[t] >= 8:
                        pause(t)
                    continue
                empty[t] = 0
            who, chain = queue[t].pop(), []
            try:
                L = api.get(cluster, f'/lol/match/v5/matches/by-puuid/{who}/ids?queue=420&startTime={since}&count=40')
            except Gone:
                continue
            new = 0
            for m in L:  # newest first
                if not m.startswith(region.upper() + '_'):
                    continue
                k = int(m.split('_')[1])
                if k in totals.seen:
                    chain.append(None)
                    continue
                totals.seen.add(k)
                try:
                    g = api.get(cluster, f'/lol/match/v5/matches/{m}')
                except Gone:
                    chain.append(None)
                    continue
                i = g['info']
                me = next((p for p in i['participants'] if p.get('puuid') == who), None)
                if me and i.get('gameDuration', 0) >= 300:
                    at = i.get('gameStartTimestamp') or i.get('gameCreation') or 0
                    chain.append((at, i.get('gameEndTimestamp') or at + 1000 * i['gameDuration'], bool(me['win']), me['championId']))
                try:
                    v = tuple(map(int, i.get('gameVersion', '').split('.')[:2]))
                except ValueError:
                    continue
                if v < now_at:
                    break  # all that follow are older still
                if v > now_at or i.get('queueId') != 420 or i.get('gameDuration', 0) < 300:
                    continue
                if totals.add(g, t):
                    new += 1
                    if k % 5 == 0:
                        try:
                            totals.early_game(g, api.get(cluster, f'/lol/match/v5/matches/{m}/timeline'), t)
                        except (Gone, KeyError):
                            pass
                if api.now() - last > save_every:
                    totals.save(path)
                    last = api.now()
                    log(f'{region}: {totals.games} games, {api.calls} questions')
            totals.habits(chain, t)
            dry[t] = 0 if new else dry[t] + 1
            if dry[t] >= 25:
                pause(t)
    except TimeoutError:
        pass
    finally:
        totals.save(path)
        log(f'{region}: {totals.games} games in all, {api.calls} questions this time')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('region', choices=sorted(CLUSTER))
    a.add_argument('--hours', type=float, default=5.5)
    a.add_argument('--out', default='totals')
    o = a.parse_args()
    key = re.search(r'RGAPI-[\w-]+', os.environ.get('RIOT_KEY', ''))  # whatever was pasted around it
    if not key:
        sys.exit('RIOT_KEY is not set, or holds no key.')
    key = key[0]
    dd = os.environ.get('DDRAGON', 'https://ddragon.leagueoflegends.com')
    read = lambda u: json.load(urllib.request.urlopen(u, timeout=30))
    version = read(dd + '/api/versions.json')[0]
    ids = sorted(int(c['key']) for c in read(f'{dd}/cdn/{version}/data/en_US/champion.json')['data'].values())
    patch = '.'.join(version.split('.')[:2])
    os.makedirs(o.out, exist_ok=True)
    path = f'{o.out}/{patch}-{o.region}.npz'
    shop = [set(), set()]  # finished items, finished boots
    for i, x in read(f'{dd}/cdn/{version}/data/en_US/item.json')['data'].items():
        if x['gold']['purchasable'] and x.get('inStore') is not False and x.get('maps', {}).get('11') and int(i) < 10000:
            shoe = 'Boots' in x.get('tags', [])
            if x['gold']['total'] >= (900 if shoe else 2000):
                shop[shoe].add(int(i))
    totals = Totals.load(path, ids, *shop) if os.path.exists(path) else Totals(ids, *shop)
    run(Api(key, time.time() + o.hours * 3600), o.region, totals, patch, int(time.time()) - 30 * 86400, path, random.Random())


if __name__ == '__main__':
    main()
