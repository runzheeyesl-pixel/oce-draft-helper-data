# OCE Draft Helper: statistics

Counts ranked solo games of League of Legends from Riot's official API, one region at a time (Oceania, Korea, EU West, North America). It keeps what champions did, not who played them:

- games and wins per champion, role, rank and pair of champions; finished items; damage, healing and control; gold at 15 minutes
- one line per game, without its number: rank, winner, length and the ten champions. One game in five leaves a longer line: gold leads and deaths by 15 minutes, and the order of finished items
- for those longer games also the state every two minutes: gold and experience lead, kills, towers, dragons, barons. It shows how often a trailing team still wins, and what turned the game
- to see whether it matters how often one plays: one line per game of a sampled player, without the player: rank, result, hours since the game before, and how many games lately

Player ids from the public ranked ladders are used in memory to find games. No player name, id or match history is stored or shown.

- `collect.py` counts. The totals of each region are on the branch `totals-<region>`.
- `official.py` turns the totals into the numbers of [oce-draft-helper.pages.dev](https://oce-draft-helper.pages.dev), on the branch `site`. The site is a prototype that Riot Games has not reviewed yet.
- `test_collect.py` checks the counting against a pretend server, `test_official.py` checks the estimates against made-up games with known answers.

OCE Draft Helper isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
