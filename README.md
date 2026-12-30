# Exploratory reinforcement learning on chess

A small chess bot trained with imitation learning and PPO self-play, and seven studies of whether it,
or simple models around it, could play strategically differently depending on the opponent. Most
results are negative. They are reported as they came out.

## About this project and AI assistance

This project was conducted as an exploration of AI-assisted reinforcement learning research. Matthew
Li directed the research questions, proposed and evaluated conceptual hypotheses, and interpreted
experimental findings. The implementation, experimental execution, and substantial portions of the
mathematical analysis and documentation were generated with assistance from Claude and ChatGPT.

The work has not been peer reviewed. Literature searches were short and often relied on abstracts.

## Research question

> If a bot becomes more or less patient (changes its discount horizon) according to how strong its
> opponent is, does it win faster without winning less?

The answer here was no (study 1). Studies 2 to 7 follow from why.

## Engine and training

- **Network.** A small policy and value network over board planes, with the discount horizon as an
  extra input (`src/engine/helpers.py`).
- **Imitation.** 2.5 million positions from 31,533 Lichess games between players averaging 1500 or more.
- **Self-play PPO.** About 2.7 hours on one Apple M4 Pro.
- **Search.** Three plies, keeping the policy's preferred moves and all captures, after an opening book.
- **Web app.** Play the bot and get a rough rating estimate for both sides.

### Strength

Estimated at **1491 before PPO and 1689 after**, on Stockfish's limited-strength scale.

These are performance estimates from 40 games at each of three levels, not ratings comparable with
chess.com or FIDE. The kept model was chosen using the same measurement, and other runs put it
between about 1500 and 1750. Further PPO training gave no measurable gain.

![Strength ladder](figures/strength_ladder.png)

The control is Stockfish limited to 1689, a different style of player. Levels below 1320 mix random
moves into Stockfish.

## The seven studies

| # | study | preregistered? | conclusion |
|---|---|---|---|
| 1 | [Dynamic discounting](experiments/01_dynamic_discounting/) | pass rule fixed first | Not supported |
| 2 | [Why it had so little effect](experiments/02_discount_cancellation/) | no (diagnosis) | The search discount cancels; training gave opponent strength no role |
| 3 | [Risk preference](experiments/03_risk_preference/) | matches only | No bonus beat expected value; small effects not excluded |
| 4 | [Risk as an auxiliary task](experiments/04_risk_auxiliary_learning/) | yes | No better than engine-evaluation targets |
| 5 | [Probing an opponent](experiments/05_strategic_probing/) | no | Follows from reward maximisation; previously known |
| 6 | [Opponent that patches](experiments/06_adaptive_opponents/) | yes | No new behaviour (0 of 392 settings) |
| 7 | [Depletable information](experiments/07_depletable_information/) | yes | One small, expected effect; no-go |

Studies 5 to 7 use tiny exactly solvable games, not chess. "Preregistered" means written down before
running, according to the project record. There is no version-control timestamp to confirm it.

## Discount cancellation

In a search where every non-terminal leaf is at depth D, negamax backs up v_k = max(-γ v_(k+1)).
Substituting u_k = v_k / γ^(D-k) gives u_k = max(-u_(k+1)): γ disappears. Every line is scaled by the
same γ^D, so the choice does not depend on γ. With a policy term added at the root, the bot maximises

    γ^D L(m) + w log π(m)    which ranks moves like    L(m) + (w / γ^D) log π(m)

so γ only changes the weight of the policy tie-breaker (0.0539 against 0.0504 between horizons 40 and
400). Details and the treatment of terminal positions are in
[study 2](experiments/02_discount_cancellation/). We do not claim this is new.

## Key figures

![Dynamic discounting against baselines](figures/dynamic_discounting.png)

![Risk targets as an auxiliary task](figures/risk_auxiliary.png)

![When probing is optimal](figures/probe_region.png)

## Installation

Python 3.12. Stockfish is needed for the rating estimate and most experiments
(`brew install stockfish` on macOS).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional, for Maia-2 (study 3, part of study 4, and the better rating estimate):

```bash
python3.12 -m venv .venv-maia
.venv-maia/bin/pip install -r requirements-maia.txt
```

## Running

```bash
python main.py
```

Then open http://127.0.0.1:5050.

```bash
python -m unittest discover -s tests
```

Training commands are listed at the top of `main.py`. **`python main.py overnight` runs for hours and
replaces `checkpoints/champion.pt`.**

## Reproducing the studies

Each folder under `experiments/` has its own instructions. Run commands from the repository root.

| study | from a fresh clone |
|---|---|
| 6, 7, parts of 2 and 5 | runs with `requirements.txt` only |
| 3 analysis | recomputes from the saved results |
| 1 | needs Stockfish; games will differ in detail |
| 2 (d1, d5) | needs the Lichess file (d1 also Stockfish) |
| 3 data, 4 | needs the Lichess file, Maia-2 and hours of compute |

## Data and models

Raw datasets and most checkpoints are not committed.

- **Lichess games.** Download `lichess_db_standard_rated_2013-01.pgn.zst` from
  https://database.lichess.org/ and decompress it into `data/` (`zstd -d`).
- **Maia-2 weights.** Downloaded by the `maia2` package into `data/maia2_models/` on first use.
- **Opening book** (optional). `python main.py book` builds one from chess.com's public API.
- **Checkpoints.** `checkpoints/champion.pt` (the bot) and `checkpoints/pretrained.pt` (imitation only,
  used by the rating estimate) are included, 3 MB each. Others are not.

See [third-party notices](THIRD_PARTY_NOTICES.md).

## Reports

- [Final report](reports/FINAL_REPORT.md)
- Studies: [2](experiments/02_discount_cancellation/REPORT.md),
  [3](experiments/03_risk_preference/REPORT.md),
  [4](experiments/04_risk_auxiliary_learning/REPORT.md),
  [5 and 6](experiments/05_strategic_probing/REPORT.md),
  [7](experiments/07_depletable_information/REPORT.md)

The study reports are kept as written during the project. They address the author directly, and some
file paths in their text use the earlier layout (`research/`, `research_risk/`, `research_probe/`,
`results/`), which now correspond to the numbered folders.

## Limitations

- One computer, small samples, short training.
- Stockfish's limited strength is an imperfect yardstick, and simulated opponents are not people.
- The rating estimator has a typical error of about 150 to 185 Elo per player per game.
- Negative results with these sample sizes do not show that effects are absent.
- The exact games behind the chess results depend on downloads and engine timing and will not repeat
  move for move.

One question was raised and never tested: whether players of equal rating have different weaknesses
that stay stable over time. The project is closed and no further work is planned.

## License

Not yet chosen.
