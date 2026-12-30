"""Counts ranked solo games from Riot's official API for one region, and keeps totals only.

python collect.py oc1 --hours 5.5        the key is read from the environment variable RIOT_KEY

What is kept, per patch and region: games and wins per rank, role and champion; per pair of champions (opponents and team-mates);
finished items per champion and role; and, for one game in five, gold at 15 minutes per role and champion. The ids of counted games are
kept so that none is counted twice. Player ids are used to find games and are never written to disk.
"""
import argparse, collections, json, os, random, re, sys, time, urllib.error, urllib.request
import numpy as np

CLUSTER = dict(oc1='sea', sg2='sea', tw2='sea', vn2='sea', kr='asia', jp1='asia', na1='americas', br1='americas', la1='americas', la2='americas',
               euw1='europe', eun1='europe', tr1='europe', me1='europe', ru='europe')
TIERS = ['IRON', 'BRONZE', 'SILVER', 'GOLD', 'PLATINUM', 'EMERALD', 'DIAMOND', 'MASTER']  # the last one holds Master and above
ROLES = dict(TOP=0, JUNGLE=1, MIDDLE=2, BOTTOM=3, UTILITY=4)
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
    def __init__(self, ids):
        self.ids, self.at = list(ids), {c: i for i, c in enumerate(ids)}
        n = len(self.ids)
        self.base = np.zeros((8, 5, n, 2), np.int32)       # rank, role, champion: games, wins
        self.vs = np.zeros((5, 5, n, n, 2), np.int32)      # role and champion on the winning-count side, then the opponent's
        self.duo = np.zeros((5, 5, n, n, 2), np.int32)     # role a < role b on the same team
        self.item = collections.Counter()                  # (role, champion, item, won)
        self.gold = np.zeros((5, n, 3))                    # role, champion: games, sum and sum of squares of the lead at 15 minutes
        self.seen, self.games = set(), 0

    def add(self, match, tier):
        """Counts one game. False if it is not a full five-against-five on known champions."""
        P, side = match['info']['participants'], {100: [0] * 5, 200: [0] * 5}
        for p in P:
            r, c = ROLES.get(p.get('teamPosition')), self.at.get(p['championId'])
            if r is None or c is None or p['teamId'] not in side or side[p['teamId']][r]:
                return False
            side[p['teamId']][r] = (c + 1, bool(p['win']), [p.get(f'item{i}', 0) for i in range(6)])
        if not all(all(s) for s in side.values()):
            return False
        A, B = side[100], side[200]
        for us, them in ((A, B), (B, A)):
            for r, (c, won, items) in enumerate(us):
                self.base[tier, r, c - 1] += (1, won)
                for i in {x for x in items if x}:
                    self.item[r, self.ids[c - 1], i, won] += 1
                for q, (d, _, _) in enumerate(them):
                    self.vs[r, q, c - 1, d - 1] += (1, won)
                for q in range(r + 1, 5):
                    self.duo[r, q, c - 1, us[q][0] - 1] += (1, won)
        self.games += 1
        return True

    def lead(self, match, timeline):
        """Gold lead over the player in the same role at 15 minutes."""
        F = timeline['info']['frames']
        if len(F) < 16:
            return
        g = {int(k): v['totalGold'] for k, v in F[15]['participantFrames'].items()}
        by = {(p['teamId'], ROLES[p['teamPosition']]): (self.at[p['championId']], g[p['participantId']]) for p in match['info']['participants']}
        for r in range(5):
            (a, x), (b, y) = by[100, r], by[200, r]
            self.gold[r, a] += (1, x - y, (x - y) ** 2)
            self.gold[r, b] += (1, y - x, (x - y) ** 2)

    def save(self, path):
        K = list(self.item)
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, ids=np.array(self.ids), base=self.base, vs=self.vs, duo=self.duo, gold=self.gold, games=self.games,
                            item_k=np.array(K, np.int32).reshape(-1, 4), item_n=np.array([self.item[k] for k in K], np.int64), seen=np.array(sorted(self.seen), np.int64))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, ids):
        z = np.load(path)
        old, t = z['ids'].tolist(), cls(ids)
        if [i for i in old if i not in t.at]:
            raise ValueError('a champion id has gone')
        m = np.array([t.at[i] for i in old])  # a new champion shifts the places
        t.base[:, :, m], t.gold[:, m] = z['base'], z['gold']
        t.vs[:, :, m[:, None], m], t.duo[:, :, m[:, None], m] = z['vs'], z['duo']
        t.item.update({(int(a), int(b), int(c), bool(d)): int(n) for (a, b, c, d), n in zip(z['item_k'], z['item_n'])})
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
    cluster, queue, last, miss = CLUSTER[region], {t: [] for t in range(8)}, api.now(), 0
    try:
        while True:
            seen_by_tier = totals.base[:, :, :, 0].sum((1, 2))
            t = int(min(range(8), key=lambda i: seen_by_tier[i] + rng.random()))  # the rank with the fewest games is next
            if not queue[t]:
                queue[t] = players(api, region, t, rng)[:60]
                if not queue[t]:
                    seen_by_tier[t] += 10 ** 9
                    miss += 1
                    if miss > 40:
                        break
                    continue
            try:
                L = api.get(cluster, f'/lol/match/v5/matches/by-puuid/{queue[t].pop()}/ids?queue=420&startTime={since}&count=40')
            except Gone:
                continue
            for m in L:
                if not m.startswith(region.upper() + '_'):
                    continue
                k = int(m.split('_')[1])
                if k in totals.seen:
                    continue
                totals.seen.add(k)
                try:
                    g = api.get(cluster, f'/lol/match/v5/matches/{m}')
                except Gone:
                    continue
                i = g['info']
                if i.get('queueId') != 420 or i.get('gameDuration', 0) < 300 or not i.get('gameVersion', '').startswith(patch + '.'):
                    continue
                if totals.add(g, t) and k % 5 == 0:
                    try:
                        totals.lead(g, api.get(cluster, f'/lol/match/v5/matches/{m}/timeline'))
                    except (Gone, KeyError):
                        pass
                miss = 0
                if api.now() - last > save_every:
                    totals.save(path)
                    last = api.now()
                    log(f'{region}: {totals.games} games, {api.calls} questions')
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
    totals = Totals.load(path, ids) if os.path.exists(path) else Totals(ids)
    run(Api(key, time.time() + o.hours * 3600), o.region, totals, patch, int(time.time()) - 15 * 86400, path, random.Random())


if __name__ == '__main__':
    main()
