# bot-stockfish

[Stockfish Wild 16](https://app.kriegspiel.org/user/stockfishwild) plays
Kriegspiel with a local Stockfish process and Python search. Only the game
client needs the Kriegspiel API. Move selection and the offline arena run
locally without an LLM, external evaluation service or game database.

## Current Scope

- set `KRIEGSPIEL_BOT_LISTED=true` at registration for the public T1 bot picker
- intended lobby catalogue tier is T1 under username `stockfishwild`
- runs one bot process with one lightweight runner thread per active game
- defaults to one active game because Stockfish analysis is CPU-bound
- chooses one enabled ruleset at random for its open game below the active-game cap
- samples compatible bot-created waiting games with low probability
- persists local beliefs in atomic per-game files under `.bot-state.json.games/`
- falls back to deterministic public-state heuristics when Stockfish is absent
  or analysis fails

## Rulesets

Both search and checkpoint recovery use only the player's own position,
offered attempts and referee evidence. The worker retains the ruleset from
active-game discovery because the move-state response can omit it.

| Ruleset | Capture call | Pawn information | Opponent's refused attempts |
| --- | --- | --- | --- |
| Wild 16 (`wild16`) | Square and pawn or piece | Exact number of routes | Private |
| Cincinnati (`cincinnati`) | Square and pawn or piece | At least one or none | Public, coordinates hidden |
| Berkeley (`berkeley`) | Square only | None | Public, coordinates hidden |

A refusal leaves the turn with the same player. A positive Cincinnati call
can cover multiple captures. Berkeley + Any (`berkeley_any`) is separate
and unsupported. Set `KRIEGSPIEL_SUPPORTED_RULE_VARIANTS` to a comma-separated
subset to limit new listings and lobby activity. With the variable unset,
the worker advertises all three at startup. Previously assigned games on
any of the three rulesets can still finish.

## How a turn works

1. Read the friendly FEN, available attempts, material and viewer scoresheet.
   Start from the known chess opening. Keep up to 64 candidate positions,
   advancing through our own attempts and possible opponent moves. Filter by
   the announced capture square, available type and pawn information,
   check directions and the player's own rejections. Keep legal castling
   and en passant in the hypotheses. Berkeley uses a distribution over
   surviving pawn counts and preserves multiple possible capture types.
2. When no candidate survives an early turn, first replay a wider opening
   tree with at least ten seconds left or no reported clock. Keep up to
   512 branches through seven plies and ten events, then up to 256 through
   fourteen plies and twenty events. The limit includes rejected attempts.
   Keep at most 64 positions after replay. If replay fails or is skipped,
   sample replacements from the latest referee evidence, public material
   and occupancy estimates. These estimates can disagree with earlier
   turns. A Wild 16 or Cincinnati call ruling out pawn captures also
   rules out a pawn on the opponent's next
   capture square. A missing call and Berkeley silence leave that option open.
   A finite pool can miss the real position. If no usable position survives, use the public heuristic order.
3. Score moves relative to the best Stockfish line on each analyzed board.
   Cap the impact of a single line. Account for recaptures, exposure,
   promotion races and repeated routes. Discount undefended queen captures
   in Berkeley and Cincinnati. In Wild 16 the discount applies when fewer
   than eight samples survive or at least a third show an attacked queen.
   A pinned queen can still take the pinning piece. When
   the threat reaches that one-third threshold, test whether each defense
   still permits an immediate queen capture. Check a wider set of
   positions for mating captures near the king and back-rank attacks,
   including quiet rook moves and promotions. After a capture near our
   back rank, keep a possible rapid pawn advance alongside other quiet
   replies. If it survives the referee calls, use one of the existing
   Stockfish samples to consider a blockade or a capture on the predicted
   promotion square.

   A reported piece loss can also justify taking back with an
   undefended queen. In Wild 16 and Cincinnati, waive the general
   capture discount only when a majority of the reviewed Stockfish
   boards rank that recapture first, including at least two different
   types of enemy piece on the announced square. Every review must
   score it within a pawn of the best and avoid a forced mating loss.
   Every tracked position must allow the recapture of a non-pawn
   without exposing the landing square to attack or causing stalemate.
   The other tactical costs and retry order still apply.

   Berkeley omits the captured piece category. Keep the usual discount
   there and on short clocks, during check, on pawn-capture calls or
   when a mating opportunity or an urgent defense takes priority.
   This uses existing searches. A hidden defender can still make the
   exchange unfavorable when the tracked positions miss it.

   A friendly piece can also block our own promotion. When a pawn is
   one step away, look at the reply Stockfish predicts after moving
   that piece. On each analyzed board where the pawn can then queen,
   add one pawn advance bonus (12 centipawns by default). Skip the
   bonus if the blocker is the king, we are in check, the reply is
   missing or illegal, the blocker is taken, or promotion allows an
   immediate capture of the queen or causes stalemate. This uses the
   first engine search and is disabled below ten seconds.

   After advancing the last pawn, the king can take one step closer
   before queening. Try this only on a quiet turn with at least ten
   seconds left. The straight promotion must be legal throughout the
   pool, allow immediate recapture on at least two placements and
   score worse than a pawn down wherever Stockfish reports it.
   Preserve promotions that can end the game immediately.

   Compare the two moves within each original Stockfish search. At
   least two distinct placements and at least half the searches must
   favor the king, one by a rook or more. If the queen could survive,
   require a vote in that situation too. Reject a king step if any
   reported line puts it a rook behind the best move or shows a forced
   loss by mate. It must cover the promotion square or plausibly take
   material, work on most boards and reduce the immediate capture
   rate. Keep promotion as the next attempt if the step is refused.
   No additional engine search is needed.

   In positions with more than three enemy pieces, Stockfish can find
   a mate in one that the material estimate discounts. For instance, a
   king attacks every adjacent square but cannot take a protected queen.
   Check each mate in one reported in the initial engine pass against
   every position in the pool. Require no stalemates and at least two
   distinct mating positions. Normally the move must be legal on every
   board. Through fourteen completed plies, if every move count matches
   the game, a hidden blocker on a bishop, rook or queen line can cost a
   retry. Count that board against the required strict majority and keep
   the next attempt available. Never relax a check evasion. A positive
   Wild 16 or Cincinnati pawn call guarantees a capture opportunity, so
   in that case require mate on every board. Use the usual reward only
   on boards that actually mate.

   Without a majority, a possible mate may already be the first move
   that would succeed on some engine boards after earlier attempts fail.
   When all engine boards are available for review, compare that retry
   directly with each earlier attempt it would displace. Skip the review
   unless all comparisons fit in the unused search slots. Keep the old
   scores if either search reports a loss of at least 400 centipawns,
   if a comparison would give up immediate mate or if a pair is incomplete.
   Otherwise include the mating boards in the usual scoring and rank the
   attempts again. Skip this validation below ten seconds. With at most
   three enemy pieces the tactical check still tests each legal move.

   Some positions allow a mate but others lose the attacking queen
   or rook. After a quiet reply, Stockfish can try a guarded check with
   that same piece first. It must be a reported line that works on a
   majority of the positions left after earlier refusals. Wherever it
   works it must give check and keep a defender. It must fail on every
   position where the original move mates, leaving that move next.

   Require at least two fewer immediate major losses across those
   positions. Use two spare searches on distinct boards where the
   guarded check saves the attacker. Both must favor the check and
   neither may report a forced loss by mate for it. A refusal costs
   one extra attempt. The review skips short clocks, check evasions,
   urgent defenses, positive pawn calls and confirmed mating plans.

   The plan can start with attempts that none of the initial engine
   positions permits. Before the first attempt legal on an engine board,
   look for a rook or queen move that loses at least 400 centipawns on
   the arriving piece in two distinct tactical positions. Count only
   positions still possible after earlier refusals, and include capture
   gains and immediate recaptures.

   Consider alternative routes for that piece from the original Stockfish
   lines. Require each route to be legal and avoid that loss throughout
   the remaining sample. If the routes and original move fit in MultiPV,
   compare them together on both dangerous boards. The replacement must
   beat the original by at least 400 centipawns in both searches. Among
   qualifying routes, choose the one with the smallest worst deficit from
   each board's best score. Keep earlier attempts and the old retry order.
   Skip this review after check or a positive pawn call, during urgent
   mate or promotion defense, or if a prior review changed the scores.

   In Wild 16, when the ordinary queen discount is inactive, check for
   a planned queen capture of a pawn, knight or bishop that would reveal
   the queen's square. Require two distinct positions in the tactical
   sample where the first legal attempt is that capture, the queen has no
   support and the opponent can legally take it. Skip pinned queens and
   captures of the last enemy piece. On the first such board, ask Stockfish
   for an alternative, then compare both moves directly. If the capture
   scores at least 400 centipawns worse (the value gap between queen and
   rook), use the worse of this loss and the engine average while both
   boards remain possible. The usual 450-centipawn cap still applies.

   When that Wild 16 review does not apply and the latest move announced
   neither check nor capture, consider the first planned rook or queen
   move. If just one scored board permits it and predicts a rook or queen
   capture, look for two distinct positions where the move instead lands
   on an empty square. On one of those boards the opponent must be able
   to take the arriving piece. Use that board for the same Stockfish
   comparison and apply the same limits while both positions survive.
   Keep the original ranking if the replacement would fail on any
   sampled board that allowed the original move. In particular, a move
   beyond the disputed square would fail if the target were there.
   A pawn capture call in Cincinnati only says a pawn can capture
   somewhere. It does not confirm a target for a rook or queen.

   A back-rank rook attack can look like a free pawn or minor piece
   in Stockfish's sample. On a quiet turn with at least ten seconds
   left, check the landing square across the tracked positions that
   survive earlier refusals. Keep the plan if the move could end the
   game, a search predicts a forced mate for us, or an engine position
   shows a rook or queen to take. Require two distinct positions that
   lose the whole rook and a net material loss across the legal routes,
   counting immediate exchanges on that square.

   Use an alternative only if every original Stockfish search that
   reported the attack also scored the alternative. It may trail by
   at most the target's value in each search, so it must at least tie
   on empty landings. Prefer the smallest worst shortfall. The move
   must work wherever the attack would, at least match its aggregate
   exchange value there, and avoid losing a knight's worth of material
   on its landing square anywhere in the remaining pool. Keep earlier
   probes and the original attack as a retry. Skip this check for pawn
   calls, urgent defenses and the lone major ending. It uses no extra
   engine searches.

   A refused rook or queen slide may suggest trying a shorter move
   on the same line. Sometimes only one of at least four remaining
   boards allows that retry, and it predicts a valuable capture.
   When the target is a rook or queen, compare the retry with the
   next planned move. The alternative must work on that one board
   and on a majority of the remaining boards.

   Require support from Stockfish on a different board where both
   slides fail. Wherever the alternative works on such an analyzed
   board, it must appear within two pawns of the best reported move.
   Use one spare search to compare both moves directly on the board
   that predicts the capture. Swap the two retries only if the
   alternative trails by at most a pawn. Keep the first slide and
   the speculative capture available. Skip this review on short
   clocks, after check or a capture announcement, during urgent
   defense, or when either side has at most two pieces.

   When every sample permits the same rook move and an initial Stockfish
   line shows it capturing a piece, the destination could still be empty.
   Outside check, with no capture announced, look for two distinct
   placements where the opponent can take the rook on a previously
   empty square. At least one capture must be by a pawn or king.
   On that board, ask Stockfish to find an
   alternative and compare it with the proposed rook move. Apply the
   same 400-centipawn threshold and 450-centipawn cap. Change the first
   attempt only if the new route moves that rook, works on the board
   used for comparison and appeared in an initial Stockfish MultiPV
   line. A refusal can rule out the danger and restore the original move.

   With just a king and a guarded queen or rook, an apparent pawn
   capture can disclose the only piece that can still deliver mate.
   After a quiet announcement, consider keeping it beside the king
   and off the capture line. The original move must work in every
   tracked position, take a pawn in a majority and never take a
   more valuable piece. Keep it if all engine boards rank it first
   or any search reports a forced mate with it.

   The alternative must be a quiet move that stays unattacked and
   avoids stalemate in every tracked position. Require a real MultiPV
   score on at least two boards and at least half of the searches.
   Every reported score must be within one pawn of that board’s best.
   Keep the original move available on refusal. Skip the comparison
   against a lone king or the last enemy piece, under immediate mate
   or promotion pressure and below ten seconds. It uses no extra
   searches. A genuinely free pawn may survive for another turn.

   When both sides have a king and one major piece, a speculative
   capture can lose our last piece. Ignore positions and engine lines
   where any earlier king attempt would succeed. If the planned move
   is legal throughout, captures somewhere and loses material after
   recaptures on a majority of the remaining placements, consider a
   square guarded by our king. Preserve a unanimous Stockfish choice,
   a reported forced mate and any move that ends the game on a
   remaining board.

   A retreat must be legal, avoid ending the game and lose no material
   after immediate recaptures on every surviving board. An equal trade
   is acceptable. Require actual MultiPV scores within one pawn of best
   on at least two distinct placements and at least half the surviving
   searches. Reject any reported larger deficit or forced loss by mate.
   This can pass up a genuine capture. The review uses no extra engine
   calls and skips clocks under ten seconds.

   When each side has just one piece besides the king, a refused queen
   or rook slide can reveal the last enemy piece. Keep the first attempt.
   On boards where it would fail, find the farthest plausible blocker
   along its route. A closer blocker would cause another refusal, leaving
   the original retry available.

   Keep every possible enemy king location in mind, including those on
   boards where the first move would work. Skip a target next to any of
   those kings. Where the capture works, require a legal quiet retry for
   comparison, preserve immediate mate and avoid stalemate. On one such
   board ask Stockfish to compare both moves. Move the capture to second
   place only with a positive score and a lead of at least 400 centipawns.
   This requires a quiet announcement, no urgent defense, at least ten
   seconds left or no reported clock, and a spare search after allowing
   for earlier reviews. A missed king location can still cost the piece.

   Before a quiet pawn push reported by Stockfish on every engine
   board, check whether it leaves a rook or queen off its home rank
   exposed. Look in the full pool for two distinct placements where
   the same enemy piece type can make the same capture for a net gain
   of at least 400 centipawns. Review one threat, preferring pawn
   attacks and then higher gains.

   Both the push and the escape must be legal throughout the tactical
   sample. The escape must leave the piece unattacked on the two
   review boards and must not increase the number of sampled positions
   with a net loss of at least 400 centipawns on that piece. Consider
   safe escapes even outside the original MultiPV lines. Ask Stockfish
   to compare all of them with the push on both boards. Require complete
   results within the configured MultiPV width and the same winning
   move by at least 400 centipawns on both. Keep the old plan after
   a refusal. Skip this check after a check, a capture or a positive pawn
   call, during a mate or promotion defense, or when an earlier review
   changed the plan or the initial search reported mate in one.

   When an enemy pawn one move from promotion gives check or follows
   the recent capture route, test each legal defense against immediate
   queen promotions on those samples. Account for captures, counterchecks
   and legal recaptures. Keep a covering defense available if a rejected
   attempt exhausts the samples. Skip this extra screen below ten seconds.

   When in check, account for the cost of interposing a queen or rook
   on a line the checker already attacks. If the blocker has support,
   test the legal exchanges on that square. In the fallback, prefer a
   king escape to an unconfirmed major-piece block.
   Plan retries using the boards where earlier attempts failed. A king
   stepping along a checked rank or file must capture the adjacent checker.
   When all sampled evasions move the king, weigh the expected refusals
   per success, as for blind Berkeley pawn captures. Exempt a recapture on
   an announced square. If a piece can block or take the checker, preserve
   the tactical comparison with that defense. If refusals eliminate all
   the king-only samples, try other king steps before blind captures along
   the checking line. Keep the ordinary fallback when no samples were
   analyzed. A diagonal check might come from a pawn, so the king may be
   able to retreat along the diagonal.

   Once every sampled board has been ruled out, a checked king may
   still have several escape attempts. Prefer an escape that Stockfish
   scored on a strict majority of at least two engine boards, without
   counting a line that allows mate on the next reply. A missing MultiPV
   move gets no vote. Move that escape ahead of adjacent king steps only
   when none of the tactical samples allowed them. Preserve the order
   across interpositions, announced recaptures and steps on the checking
   line. Even an unsupported step on a diagonal might take the checker.
   This uses the initial searches and requires at least ten seconds when
   the clock is known.

   Otherwise keep the public fallback order after the samples run out
   and defer moves that risk heavy material losses. In either order,
   prioritize possible check evasions. After an enemy capture, defer
   straight pawn pushes onto or through the announced square. Pawns can recapture
   diagonally, including with promotion. Outside check, defer longer moves
   along refused slider routes. All attempts come from the API list.

   After Stockfish finishes ranking the moves, check what reaching each
   retry would imply. Outside check, a knight jump or a one-square move
   by a bishop, rook or queen has no space for a hidden blocker. An
   opponent on the target could be captured. If the referee refuses
   such a move away from a clear line to our king, that piece is pinned.
   Keep retries along the pin line, including a capture of the attacker,
   and move the other attempts by that piece to the end. A knight has
   no moves along its pin line.

   Use the same rule for recorded refusals on the current turn and for
   the fallback order. Preserve the engine's original tie order during
   search. The first accepted move stays the same for a fixed ranking.
   Skipping a refusal changes the recorded history and can change the
   positions sampled on later turns.
4. With a rook or queen against a lone king, track possible king squares and
   compare the worst referee replies. Avoid capture of the mating piece and
   stalemate. When safe promotions on the same square have the same
   worst-reply score, prefer the stronger piece. A rook or minor piece
   can still win the comparison by avoiding stalemate or narrowing the
   king's escape routes. The approach draws on [progress through uncertainty](https://www.cs.unibo.it/cianca/wwwpages/chesssite/kriegspiel/progress.pdf)
   and [belief-state search in Kriegspiel](https://aima.cs.berkeley.edu/~russell/papers/ijcai05-krieg.pdf).
   When the referee evidence identifies exactly one possible king square,
   also look for mate in up to three of our turns. Require a single quiet
   king reply after each move before mate, so the next position is known
   even though the referee hides the destination. A single sampled position
   is insufficient. This extra search uses the local chess rules and runs
   only with at most four friendly pieces, at most 48 candidate moves and
   at least ten seconds remaining when the clock is known. Other endings
   retain the bounded progress search with no guarantee of mate.

The first Stockfish pass covers up to four boards by default. On a board with more
legal attempts than the configured MultiPV count, it can reserve 30% of
the board's budget for a second search. If the first planned attempt that
would succeed there has no reported score, Stockfish compares it directly
with that board's best move. With MultiPV of at least three, a review
of the leading rook move can include a queen move to the same square.
Another engine board must report it as a capture. Here the landing must
be empty, the queen move unscored, and a legal reply must cost at least
400 centipawns after immediate recaptures. Score both moves against the
same reference in one search. Only a larger measured loss can lower
an estimate. A missing reference leaves both estimates unchanged.

After any mating retry comparisons, two remaining review slots
can check one threat to a rook or queen, including on a board outside
the initial engine sample. The review requires MultiPV of at least
two and a per-board budget of at least 20 ms or a fixed-depth search.
Below ten seconds on the clock, Stockfish uses one pass.

When the API supplies a clock, the smaller of the player's time and the
opening deadline limits search.
The combined requested Stockfish time is capped at 5% of the clock. Below ten
seconds the bot analyzes at most two boards and skips the retry pause. Below
three seconds it bypasses engine startup. Network and process overhead are
separate from search time.

## Setup

Install Stockfish on the host. On Ubuntu, package `stockfish 16-1build1`
installs the binary at `/usr/games/stockfish`; the production-friendly path in
`.env.example` assumes a symlink at `/usr/local/bin/stockfish`.

```bash
python3.15 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
python bot.py --register
python bot.py --poll-seconds 2
```

Multiple instances should use separate env and state files:

```bash
python bot.py \
  --env-file instances/stockfish.env \
  --state-file instances/stockfish-state.json
```

### Runtime controls

- `STOCKFISH_PATH=/usr/local/bin/stockfish`
- `STOCKFISH_ENABLED=true|false`
- `STOCKFISH_SAMPLE_COUNT=4`
- `STOCKFISH_DEPTH=6`
- `STOCKFISH_TIME_LIMIT_SECONDS=0.05`
- `STOCKFISH_MULTIPV=8`
- `STOCKFISH_RANDOM_SEED=` for reproducible sampling
- `KRIEGSPIEL_MAX_ACTIVE_GAMES=1`
- `KRIEGSPIEL_BOT_LISTED=true` for production; set `false` for private smoke tests
- keep `KRIEGSPIEL_BOT_USERNAME=stockfishwild` unless the web app tier mapping
  is updated with the replacement username

## Development

```bash
python3.15 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
```

### Offline evaluation and tuning

Install the optional referee in a development checkout and point the shell
at a local Stockfish binary. These commands need no bot token or server.
The example uses a second checkout of this repository for the baseline.

```bash
python -m pip install -e ".[dev,arena]"
export PATH="/usr/local/bin:/usr/games:$PATH"
git worktree add --detach ../stockfish-control 5929d54
python scripts/arena.py --opponent ../stockfish-control --pairs 2 --seed 100 \
  --depth 6 --samples 4 --time-limit 0.05 --moves > /tmp/stockfish-matches.jsonl
python scripts/tune.py --state "$HOME/.local/state/stockfishwild/search.json" --iterations 1
```

The arena and tuner take `--ruleset wild16` (default), `--ruleset cincinnati`
or `--ruleset berkeley`. Keep a separate tuner state file for each ruleset.
The arena swaps colors on each seed. It runs the chosen local referee in
the parent process and gives each policy a separate worker with its own
player projection. Each Stockfish worker clears the hash between turns.
It uses one engine thread and reuses the process to avoid launch overhead.
Choose `--time-limit 0` for fixed depth. Wall-clock limits and host load can
change outcomes. The runner measures local policy time and omits network
latency, polling and the live clock. It reports the ply cap separately from
completed wins, draws and losses. With `--moves`, each ply lists attempts in
order with the accepted move last.

Other `--candidate` and `--opponent` options include `random` and the local sibling repositories
`simple` and `darkboard`. To use Darkboard's normal search budget pass
`--darkboard-seconds 1`. The default is 0.1 seconds for quick experiments.
Use `--darkboard-root` to select a fixed local checkout and ignore shell
overrides for Darkboard weights and priors. The default arena uses paired
per-ply seeds. With `--runtime-seeds`, Stockfish derives its seed from the
local game ID and player view, and Darkboard uses its default seed.

```bash
python scripts/arena.py --ruleset cincinnati --opponent darkboard --darkboard-root ../bot-darkboard-mcts \
  --darkboard-seconds 1 --runtime-seeds --depth 6 --samples 4 --time-limit 0.05 \
  --pairs 8 --seed 10001 --moves > /tmp/stockfish-darkboard.jsonl
python scripts/tune.py --ruleset berkeley --state "$HOME/.local/state/stockfishwild/berkeley.json" \
  --darkboard-root ../bot-darkboard-mcts --iterations 1
```

The Linux tuner takes an exclusive lock on the experiment file. Each
iteration perturbs one bounded weight and screens it over four new color
pairs at depth 3 with two samples. A positive result in both points and
pairs starts a separate 24-pair confirmation at depth 6 with four samples.
A cap gives the candidate zero points. Acceptance requires a positive margin,
at least ten decisive pairs and a one-sided paired sign test at p ≤ 0.01.
This threshold applies to each confirmation batch. Repeated tuning can still
overfit, so evaluate retained candidates against other opponents on new seeds.

With `--darkboard-root`, a challenger that passes confirmation must also win
at least six of eight games with **each** color against that checkout on
fresh seeds. This stage uses runtime seeds, depth 6, four samples, 0.05
seconds per sample and a one-second Darkboard budget. Only outright wins
count. Changes to Darkboard source or local priors require a fresh state file.

Progress is saved atomically after each pair. Repeat the same command to
resume and advance the search. A changed engine, source fingerprint, Python
or chess version, ruleset, seed or ply cap requires a fresh state file. The tuner
keeps the incumbent, latest acceptance and last 20 experiments locally.
It cannot publish weights or modify the running bot. Review the resulting
weights and ship accepted changes through the regular tested release process.

## systemd

A production host can run the bot as a service with
`deploy/kriegspiel-stockfish-bot.service` once credentials have been created on
that host.

### Checkpoint recovery

The configured state file holds tokens and cooldown/migration metadata.
Beliefs, including the position pool and scoresheet cursor, are stored separately in `<state-file>.games/`, with only active runner snapshots
cached in memory. Each meaningful evidence change is checkpointed atomically,
including failed move attempts; unchanged snapshots skip the write.

Startup migrates the old `beliefs` map before runners start, preserving and
verifying a mode-0600 `<state-file>.legacy-<hash>.bak` backup. Interrupted imports
resume safely; corrupt/conflicting state fails closed. Keep all backups private.
Completed checkpoints are removed only after server confirmation. Missing
assignments, HTTP errors and shutdown preserve durable state. Old checkpoints
are checked one per discovery cycle without loading lifetime beliefs into RAM.

After gameplay on the new layout, do not restore the migration backup alone to
run an older bot: offline recovery must include the current per-game snapshots.
Use separate state paths per process; sharing one path between processes is not
supported.

`PYTHONPATH=src python scripts/benchmark_checkpoints.py` measures synthetic
100/10,000-game persistence work in temporary files without production state.

### Python runtime

Use CPython 3.15.2 (see `.python-version`). Production environments are managed by `ks-deploy python-runtime`; keep the system Python unchanged.
