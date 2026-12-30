# OCE Draft Helper: statistics

Counts ranked solo games of League of Legends from Riot's official API, one region at a time, and keeps totals only: games and wins per champion, role, rank and pair of champions, finished items, and gold at 15 minutes. No player name, id or match history is stored or shown.

The totals feed [oce-draft-helper.pages.dev](https://oce-draft-helper.pages.dev), a prototype that is waiting for review by Riot Games.

`collect.py` does the counting. `test_collect.py` checks it against a pretend server with known answers.

OCE Draft Helper isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
