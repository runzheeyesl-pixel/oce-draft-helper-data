"""A pretend Riot API with known answers, to test collect.py without a key: limits, missing games, remakes, old patches, bad positions."""
import http.server, json, random, re, threading, time, urllib.parse
IDS = [1, 22, 54, 64, 86, 99, 103, 157, 222, 412, 11, 51, 145, 115, 904, 887]
POS = ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY']
log, bad, EMPTY, FEW, asked = [], dict(over=0, key=0), set(), [0], {}
recent = {}


def match(n, region):
    r = random.Random(n)
    c = r.sample(IDS, 10)
    strong = sum(x == 86 for x in c[:5]) - sum(x == 86 for x in c[5:])  # Garen wins more
    first = r.random() < .5 + .2 * strong
    P = [dict(participantId=i + 1, puuid=f'p{r.randrange(4000)}', championId=c[i], teamId=100 if i < 5 else 200, teamPosition=POS[i % 5], win=(i < 5) == first, **{f'item{k}': r.choice([0, 3031, 3006, 6655]) for k in range(6)}, magicDamageDealtToChampions=100 * i, physicalDamageDealtToChampions=7) for i in range(10)]
    if n % 17 == 0:
        P[3]['teamPosition'] = ''
    return dict(metadata=dict(matchId=f'{region}_{n}'), info=dict(queueId=420, gameDuration=120 if n % 13 == 0 else 1700, gameVersion='16.23.1.1' if n % 11 == 0 else '16.24.728.1', participants=P))


def timeline(n):
    """Gold rises by 10 a place; one death per game before 15 minutes, and one after; one item bought and taken back."""
    r = random.Random(-n)
    v, w, s = r.randrange(1, 11), r.randrange(1, 11), r.randrange(1, 11)
    foe = lambda k: 7 if k <= 5 else 2  # the jungler on the other side
    lane = lambda k: k + 5 if k <= 5 else k - 5
    buy = lambda t, k, i: dict(type='ITEM_PURCHASED', timestamp=t, participantId=k, itemId=i)
    E = [buy(600000, s, 3006), buy(700000, s, 1038), dict(type='CHAMPION_KILL', timestamp=800000, victimId=v, killerId=lane(v), assistingParticipantIds=[foe(v)] if n % 2 else []),
         dict(type='CHAMPION_KILL', timestamp=950000, victimId=w, killerId=foe(w)), buy(960000, s, 6655), buy(961000, s, 3031),
         dict(type='ITEM_UNDO', timestamp=962000, participantId=s, beforeId=3031, afterId=0), buy(1000000, s, 3157), buy(1100000, s, 3031)]
    F = [dict(participantFrames={str(i + 1): dict(totalGold=5000 + 10 * i * (n % 7)) for i in range(10)}, events=[e for e in E if e['timestamp'] // 60000 == m]) for m in range(20)]
    return dict(info=dict(frames=F)), v, w, s


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def say(self, code, o, **h):
        b = json.dumps(o).encode()
        self.send_response(code)
        for k, v in h.items(): self.send_header(k.replace('_', '-'), v)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        host, path = u.path.split('/', 2)[1], '/' + u.path.split('/', 2)[2]
        if path == '/api/versions.json': return self.say(200, ['16.24.1', '16.23.1'])
        if path.endswith('champion.json'): return self.say(200, dict(data={str(i): dict(key=str(i)) for i in IDS}))
        if path.endswith('item.json'): return self.say(200, dict(data={str(i): dict(gold=dict(total=g, purchasable=True), maps={'11': m}, tags=t) for i, g, m, t in ((3031, 3500, True, []), (6655, 2850, True, []), (3157, 3250, True, []), (1038, 1300, True, []), (3006, 1100, True, ['Boots']), (3084, 3000, False, []))}))
        if self.headers.get('X-Riot-Token') != 'RGAPI-test': bad['key'] += 1; return self.say(403, {})
        t, L = time.time(), recent.setdefault(host, [])
        L[:] = [x for x in L if t - x < 2]
        lim = dict(X_App_Rate_Limit='50:1,120:2')
        if len([x for x in L if t - x < 1]) >= 50 or len(L) >= 120: bad['over'] += 1; return self.say(429, {}, Retry_After='1', **lim)
        L.append(t); log.append(path)
        if len(log) % 97 == 0: return self.say(503, {}, **lim)
        m = re.fullmatch(r'/lol/league/v4/entries/RANKED_SOLO_5x5/(\w+)/(\w+)', path)
        if m:
            page = int(urllib.parse.parse_qs(u.query)['page'][0])
            return self.say(200, [dict(puuid=f'p{page}-{i}-{m[1]}', inactive=i % 9 == 0) for i in range(20)] if page <= 3 and m[1] not in EMPTY else [], **lim)
        if 'leagues/by-queue' in path: return self.say(200, dict(entries=[dict(puuid=f'top{i}') for i in range(30)]), **lim)
        m = re.fullmatch(r'/lol/match/v5/matches/by-puuid/(.+)/ids', path)
        if m:
            tier = m[1].split('-')[-1] if '-' in m[1] else 'TOP'; asked[tier] = asked.get(tier, 0) + 1
            if FEW[0] and tier == 'TOP': return self.say(200, [f'OC1_{x}' for x in range(1001, 1001 + FEW[0])], **lim)
            r = random.Random(m[1]); return self.say(200, [f'OC1_{r.randrange(1000, 9000)}' for _ in range(12)] + ['SG2_5'], **lim)
        m = re.fullmatch(r'/lol/match/v5/matches/OC1_(\d+)(/timeline)?', path)
        n = int(m[1])
        if n % 29 == 0: return self.say(404, {}, **lim)
        if m[2]: return self.say(200, timeline(n)[0], **lim)
        self.say(200, match(n, 'OC1'), **lim)


def start(port=8199):
    s = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s
