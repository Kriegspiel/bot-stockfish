# Release Notes

## 1.27.0 — Reconsider a queen recapture after a piece loss

- In Cincinnati and Wild 16, use existing Stockfish lines to
  reconsider a queen recapture which the usual exposure penalty
  would discourage. Require first-place support against several
  possible captor types and a safe landing across the tracked pool.
- Preserve the penalty when evidence is missing, the referee reports
  a pawn loss, or a sampled defender can attack the queen. A defender
  missing from all positions can still turn the exchange against us.
- No new searches, clock allowances, dependencies or settings.

## 1.26.0 — Keep the last major safe after a refused king move

- With one major per side, reconsider an apparent capture that loses
  material in most remaining positions. Exclude positions and engine
  lines contradicted by earlier king refusals.
- Prefer a king-guarded route only if actual Stockfish lines support it
  and every remaining position allows it without an immediate net
  loss. Keep the earlier king attempts and the original fallback.
- A real capture can be missed. No extra searches, clock changes,
  dependency changes or new settings.

## 1.25.0 — Preserve a mating retry behind a guarded check

- Before an uncertain queen or rook mate, try a safer check when
  every sampled mate blocks that route. On a refusal, the original
  mating move is next.
- Require fewer immediate losses and two favorable Stockfish
  comparisons on distinct threatened boards. Use spare search slots
  only, with at least ten seconds remaining when the clock is known.
- A blocked probe adds one attempt. No configuration, dependency
  or search limit changes.

## 1.24.0 — Check both attackers on a disputed square

- When Stockfish reviews a rook move to an empty square, include an
  exposed queen move to that square if another position supports a
  queen capture there. This can prevent a rook downgrade from sending
  the queen into the same attack.
- Use the same search slot with MultiPV of at least three. Retain
  missing estimates unless the engine reports both the move and the
  reference score. Short-clock play and search limits are unchanged.

## 1.23.0 — Skip retries that would expose our king

- Use a refused knight jump or one-square slider move to recognize an
  absolute pin outside check. Defer later attempts that cannot keep
  the king protected. Preserve moves along the pin line.
- Check Stockfish's completed plan and the fallback order, including
  refusals recovered on the current turn. Keep the first accepted move
  for that turn. Later sampling can change with fewer recorded refusals.
- No extra engine searches, configuration or dependency changes.

## 1.22.0 — Check the landing square before a back-rank rook capture

- After accounting for earlier refusals, compare a speculative capture
  with empty landings where an unseen defender can take the rook.
  Require two outright losses and a negative balance across the legal
  positions before changing the plan.
- Use a safer move from the same Stockfish searches and retain the
  attack as a retry. A real capture can still be delayed if the
  reconstructed positions overstate the risk.
- Reuse existing engine scores on quiet turns with at least ten
  seconds left. No new searches, settings or dependencies.

## 1.21.0 — Check a speculative capture after a blocked slide

- Keep the first rook or queen attempt. If just one of several
  remaining positions predicts a valuable capture on the shorter
  route, check whether the next planned move works more often.
- Require a favorable Stockfish line on a different position and
  compare both retries directly where the capture works. A hidden
  defender may otherwise turn the apparent prize into a lost rook.
- Spend at most one spare comparison within the existing time
  allowance. A favorable capture can still be delayed. No new
  dependency, configuration or deployment changes.

## 1.20.0 — Give the last pawn king support before a risky promotion

- After pushing the last pawn, use Stockfish's existing comparisons
  to decide whether a king step should come before queening. Keep
  the original promotion next if the referee refuses the king move.
- Require lower exposure across the tracked positions and engine
  support even where a queen could survive. A wrong guess can still
  delay a safe promotion or cost a refusal.
- Skip the change during check, an urgent defense, a capture call
  or below ten seconds. No additional search, dependency or
  deployment changes.

## 1.19.0 — Follow a refused slide to the last enemy piece

- When both sides have one piece besides the king, prepare a different
  retry if a long queen or rook move meets an unseen blocker. Keep the
  first attempt and the original fallback.
- Check the target against every tracked enemy king location. Ask
  Stockfish to compare the capture with the existing quiet retry and
  require a clear advantage before changing the order.
- Use at most one spare search within the existing time allowance. A
  nearer blocker can cost another attempt. Skip the extra comparison
  on short clocks. No dependency or deployment changes.

## 1.18.0 — Recover opening evidence for a possible mate

- If all tracked positions disappear, replay up to fourteen opening plies
  and twenty events before estimating the missing pieces. Use a smaller
  search for the extra turns and skip replay below ten seconds. A failed
  extra search leaves the original fallback sampling sequence intact.
- When Stockfish finds mate in one on an opening board, a hidden blocker
  can force a retry. Count that possibility against the majority needed
  to try the mate. Keep the stricter checks for pawn calls, check evasions,
  stalemate and positions whose move counts disagree with the opening.
- Replay can take extra time and change later estimates. The stored pool
  stays capped at 64 boards. Engine limits and deployment are unchanged.

## 1.17.0 — Keep the last queen or rook guarded

- When an apparent pawn capture takes the last major piece away from
  its king, prefer a nearby move that several Stockfish lines support.
  Check the alternative against every tracked position for attacks and
  stalemate. A hidden defender can otherwise take all our mating material.
- Preserve unanimous first choices, mating moves, urgent defenses and
  the original attempt after a refusal. A safe alternative can delay a
  pawn capture even when the pawn was undefended.
- Reuse the existing MultiPV results. Search limits, dependencies and
  the checkpoint format are unchanged. Use fresh tuning state for this version.

## 1.16.0 — Review major moves missing from the engine sample

- Check an early queen or rook attempt that none of the engine boards
  allows. Require two different remaining positions where a legal
  reply wins at least 400 centipawns on the arriving piece.
- Try another route for the same piece only if an original Stockfish
  line supports it and it avoids that loss on every remaining sample.
  Require a 400-centipawn improvement on each of two direct searches.
- Preserve earlier probes, reuse existing review slots and skip the
  comparison below ten seconds. The clock caps, dependencies and
  checkpoint format are unchanged. Use fresh tuning state for this version.

## 1.15.0 — Check for an exposed rook or queen before pushing a pawn

- Look for the same legal capture on two distinct positions in the
  player’s pool. Review only a rook or queen off its home rank and a
  quiet pawn push reported on every engine board.
- Require a safe route on both review boards and no increase in the
  frequency of major losses in the tactical sample. Change the first
  attempt only when Stockfish favors the same escape on both boards
  by at least 400 centipawns. Keep the existing plan for retries.
- Use at most two unused review slots. The clock limits, fallback,
  dependencies and checkpoint format are unchanged. Use fresh tuning
  state for this version.

## 1.14.0 — Check rook moves against pawn and king captures

- When all samples allow a rook move and a Stockfish line predicts a
  capture, check for two distinct positions where the rook would land
  on an empty square and the opponent could take it.
  Ask Stockfish to compare moves on a board with a legal pawn or king
  capture. Skip this review after an announced check or capture.
- Require a loss of at least 400 centipawns. The replacement must move
  the same rook, work on the board used for comparison and appear in
  the initial Stockfish analysis. A hidden blocker can still force a retry.
- Spend only two unused review slots. The time limit, short-clock
  fallback, dependencies and checkpoint format are unchanged. Use fresh
  tuning state for this version.

## 1.13.0 — Order king escapes after refusals

- When refusals in check rule out every sampled position, prefer a
  king step that Stockfish scored on a majority of the analyzed boards.
  Require at least two engine boards. Ignore missing scores and lines
  that allow mate on the next reply.
- Pass only adjacent king steps that none of the samples allowed.
  Preserve the original plan through the last supported attempt, along
  with interpositions, announced recaptures and moves along the checking
  line. A diagonal step can take a checker missed by every sample.
- Reuse existing Stockfish results. The short-clock fallback, search
  budget, dependencies and checkpoint format are unchanged. Use fresh
  tuning state for this version.

## 1.12.0 — Clear a friendly piece from a promotion square

- When our pawn is one step from promoting, use the reply in each
  Stockfish line to check whether moving the blocker leaves the pawn
  a safe promotion on the next turn. Credit one pawn advance on
  qualifying boards. The bonus can break a close decision.
- Skip checks and king moves. A missing or illegal reply, capture of
  the blocker, illegal promotion, stalemate or immediate recapture
  of the new queen earns no bonus.
- Reuse the first search. A different proposed move can trigger the
  existing review within the same time limit. The short-clock path,
  dependencies and checkpoint format are unchanged. Use fresh tuning
  state for this version.

## 1.11.0 — Compare a possible mating retry with earlier attempts

- Review a Stockfish mate in one already planned after a refusal when
  it lacks majority support. Keep the full-pool legality, stalemate,
  distinct placement and announced pawn capture safeguards.
- Spend only unused review slots. Compare each displaced attempt on
  its own engine board. Keep the original scores if either search finds
  a deficit of at least 400 centipawns, the retry gives up immediate
  mate or a pair is incomplete. Credit only boards where the retry mates.
- The clock limits, short-clock fallback, dependencies and checkpoint
  format are unchanged. Use fresh tuning state for this version.

## 1.10.0 — Check Stockfish mates against the full position pool

- Credit a mate in one found by the initial Stockfish search even when
  more than three enemy pieces remain. A king cannot take a protected
  queen, even if the material estimate counts the king as an attacker.
- Require the move to be legal everywhere, with no stalemates, mate
  on a strict majority of boards and at least two distinct mating
  positions. When a pawn capture is announced, require mate on every
  board. Keep the original score on each nonmating board.
- Reuse the existing engine results and skip this check below ten
  seconds. The fallback, small-ending search, clock limits, dependencies
  and checkpoint format are unchanged. Use fresh tuning state for this
  version.

## 1.9.0 — Review speculative captures of rooks and queens

- If the only scored board that permits a planned rook or queen move
  predicts a major capture, check whether the target could be empty.
  Require two distinct positions with an empty target and a legal reply
  taking the arriving piece on at least one of them. Compare the move
  with a Stockfish alternative on that board. A loss of at least 400
  centipawns can lower its ranking while both positions remain possible.
  The replacement must be legal on every sampled board where the
  original move was legal.
- Keep the existing Wild 16 queen review first. Skip the new comparison
  after an announced check or capture, below ten seconds or without
  two unused review slots. The time limit, fallback, dependencies,
  settings and checkpoint format are unchanged. Use a fresh tuning
  state for this version.

## 1.8.0 — Check exposed queen captures with Stockfish

- In Wild 16, when the usual queen discount is inactive, look for two
  possible boards where an unguarded queen could take a pawn or minor
  piece and immediately be taken. Account for earlier refusals in the
  attempt plan. Compare the capture with a Stockfish alternative on the
  same board. A loss of at least 400 centipawns affects the ranking only
  while both supporting positions survive.
- Use two unused review slots for this comparison and keep the normal
  search time limit. Skip it below ten seconds, in small or threatened
  pools and against the last enemy piece. The fallback, dependencies,
  configuration and checkpoint format are unchanged. Use a fresh tuning
  state for this version.

## 1.7.2 — Promotion ties against a lone king

- When safe promotions on the same route tie on the worst referee reply,
  prefer the stronger piece. Previously the order of UCI suffixes could
  favor a bishop or knight. Keep underpromotions that avoid stalemate or
  leave the king fewer escapes.
- Search limits, dependencies, settings and checkpoint formats are
  unchanged. Use a fresh tuning state for this version.

## 1.7.1 — Skip impossible pawn recaptures

- Defer straight pawn pushes onto or through the square of the latest
  enemy capture. A push cannot recapture or block check there. Keep
  diagonal captures available and preserve the full list of offered moves.
- Apply the same rule after Stockfish analysis and in the fallback, including
  on short clocks. Search limits, dependencies and checkpoints are unchanged.
  Use a fresh tuning state for this version.

## 1.7.0 — Short forced finishes against a lone king

- When the referee evidence locates the last enemy king, prefer a mate
  within three turns if every intervening king reply is unique and quiet.
  Search only the offered first moves and retain the previous ordering
  when there is no such line.
- Reuse the small-ending and clock limits. The extra search needs no
  engine startup. Stockfish analysis settings, dependencies and checkpoint
  formats are unchanged. Use a fresh tuning state for this version.

## 1.6.0 — King escapes under rank and file checks

- When only king moves escape check in the samples, account for how often
  an attempt to capture the checker would fail. Keep the priority for a
  recapture on an announced square. Preserve the tactical comparison when
  another piece can answer check.
- If a refusal rules out those samples, try other king steps before blind
  captures along the checked rank or file. Leave the standalone fallback
  and diagonal checks unchanged.
- Stockfish search limits, dependencies, settings and checkpoints are
  unchanged. Use a fresh tuning state for this version.

## 1.5.0 — Promotion defense and capture evidence

- Respect an explicit Wild 16 or Cincinnati call of no pawn captures when
  restoring and rebuilding positions after the opponent takes a piece.
  Keep possible pawn captures when the referee gave no information.
- Check whether a pawn giving check or advancing after a recent capture can
  promote to a queen on the next move. Compare material gained, possible
  recaptures and alternative defenses after a refusal. Skip this screen on
  short clocks. Stockfish keeps its existing search time and sample limits.
- For a guarded queen or rook blocking check, test the immediate legal
  exchange before scoring the block.
- Dependencies, runtime settings and checkpoint formats are unchanged.
  Use a fresh tuning state when evaluating this release.

## 1.4.0 — Stockfish review of planned attempts

- When Stockfish omits a planned move from its best lines, compare that move
  directly with the preferred move on the same hypothesis. Include retries
  that would be the first accepted attempt there. Replan once if the comparison
  reveals a larger loss. Split the existing search budget and skip the extra
  pass below ten seconds on the clock.
- Account for the risk of blocking a checking line with a rook or queen.
  The fallback favors king flights over speculative major-piece blocks and
  still recognizes an announced recapture.
- Sampling, retry costs, dependencies, settings and checkpoint formats are
  unchanged. Start a fresh state file for offline tuning of this version.

## 1.3.0 — Quiet promotions and referee retries

- After an enemy capture one or two ranks from promotion, follow both the
  possible pawn advance and other replies. Reserve one existing Stockfish
  sample for the fastest surviving advance. Consider blocking the pawn or
  taking a newly promoted piece even when the referee announced no check.
- Account for how often a blind Berkeley pawn capture succeeds across
  the remaining positions. Preserve attempts at a known recapture.
- Keep possible check evasions ahead of unrelated attempts in the engine
  plan and the fallback. Outside check, defer longer slider moves along
  a route the referee has already refused.
- Engine budgets, dependencies, settings and checkpoint formats are unchanged.
  Use a fresh tuning state when evaluating this release.

## 1.2.1 — Lobby description

Show all three rulesets when an older installation still supplies the
original Wild 16 description from its environment file. Keep custom
descriptions unchanged. The search and tuning weights are unchanged.

## 1.2.0 — Cincinnati and Berkeley

- Add both rulesets alongside Wild 16 for profile sync, lobby play, concurrent
  runners, checkpoint recovery, local paired matches and offline tuning.
- Filter legal board hypotheses using Cincinnati's yes/no pawn signal. Keep
  multiple material compositions after anonymous Berkeley captures. Preserve
  the turn on public refusals and ignore hidden opponent routes.
- Limit speculative Berkeley pawn tries and retain the lone-king mating
  search when the referee still offers blind diagonals. Account for a last
  enemy piece that might be pinned and an unsupported queen on a capture square.
- Use a separate tuning file per variant. The default arena and tuner
  ruleset remains Wild 16. No new runtime dependencies are required.

## 1.1.0 — Hidden defenders and back-rank safety

- Account for unseen defenders when a queen captures without support. Give
  extra protection to the last attacking piece and more weight to announced
  pawn captures. Keep useful alternatives after an unexpected refusal.
- Look for immediate back-rank mates by quiet moves and promotion, and
  make room for the king behind a wall of friendly pawns.
- Add optional runtime seeds and a pinned Darkboard opponent to the local
  arena. The tuner can require six wins in eight games per color against
  Darkboard after self-play confirmation. Use a new tuning state file.
  Live settings, dependencies and saved game formats are unchanged.

## 1.0.1 — Break lone-king cycles

- Fix a rook shuttle that could repeat indefinitely to protect a pawn. After
  two repetitions the bot can risk a pawn or minor piece to make progress.
  The search still prioritizes forced mate and avoids stalemate or exposing
  a rook or queen when a safer continuation exists.

## 1.0.0 — Local Wild 16 search

- Start from the known opening and carry a bounded set of possible positions
  across turns and restarts. Older checkpoints remain readable.
- Use player-visible checks, captures, pawn tries and private failures when
  choosing Stockfish root moves and ordering retries. Protect the clock on
  short turns and search supported lone-king endings separately.
- Add an offline paired match runner and a resumable local weight search.
  The optional `arena` extra supplies the local referee. Live play uses the
  existing bot account, game API, dependencies and service settings.
- The old `STOCKFISH_ILLEGAL_SAMPLE_SCORE` setting is retired. A private
  rejection filters the possible positions without consuming a chess turn.

Future releases follow [Semantic Versioning](https://semver.org/). The
supported interface is the bot CLI, documented runtime settings and checkpoint
compatibility. Use patch versions for compatible fixes, minor versions for
compatible features and major versions for incompatible changes.

## 0.2.2 — Public spectator preference

The bot selects Public for its seat when it discovers an active game, including
after a restart. The opponent can still limit or disable viewing. Failed
requests retry on the next poll while play continues.

## 0.2.1 — Spectator consent

The bot opts in to the human opponent’s spectator setting and individual approvals for each game. Spectating starts off.

## 0.2.0 — Python 3.15

- Move the supported runtime to CPython 3.15.2 and validate the complete test suite on that interpreter.

## 0.1.2 — 2026-10-25

Split belief persistence into atomic per-game checkpoints, migrate and verify legacy state with a protected backup, and clean up server-confirmed completed games. Active runner memory and checkpoint work no longer grow with lifetime game history.

These notes summarize the packaged bot runtime release history reconstructed
from the current repository state. Add a new section at the top when the
package version changes or when runtime, deployment-facing, or user-visible bot
behavior changes. Test-only and docs-only changes do not need entries unless
they affect operator workflow.

## bot-stockfish v. 0.1.1

- **Bot Identity**: `stockfishwild`, the listed T1 Stockfish-backed Wild 16 bot.
- **Rulesets**: supports `wild16` only and uses the ordinary public Kriegspiel
  API without hidden-board access.
- **Runtime Shape**: runs one process with one lightweight runner thread per
  active game, defaults to one active game because Stockfish analysis is
  CPU-bound, and persists local belief matrices in `.bot-state.json`.
- **Lobby Policy**: defaults to listed registration, can keep one Wild 16
  human-joinable lobby game open, and can sample compatible bot-created Wild 16
  waiting games with low probability.
- **Policy**: samples plausible full-board hypotheses from public Wild 16
  material information, scores root moves with local Stockfish MultiPV, averages
  the results, and falls back to deterministic public-state heuristics when
  Stockfish is unavailable or analysis fails.
- **Host Dependency**: expects a local Stockfish binary, with production using
  `/usr/local/bin/stockfish`.
