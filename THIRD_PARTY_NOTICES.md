# Third-party software, data and models

| item | used for | included here | terms |
|---|---|---|---|
| [python-chess](https://github.com/niklasf/python-chess) | rules, engine protocol, board drawings | no (dependency) | GPL-3.0-or-later |
| Chess piece drawings by Colin M.L. Burnett, via `chess.svg` | diagrams embedded in the generated `.html` files | yes, inside those files | triple licensed GFDL, BSD and GPL ([source](https://python-chess.readthedocs.io/en/latest/svg.html)) |
| [Stockfish](https://stockfishchess.org) | opponent and evaluator | no | GPL-3.0 |
| [Lichess open database](https://database.lichess.org/) | training and analysis games | no raw games; derived results and positions | CC0 |
| [Maia-2](https://github.com/CSSLab/maia2), code and weights, (c) 2024 CSSLab | human move model | no | MIT |
| [chess.com public API](https://www.chess.com/news/view/published-data-api) | optional opening book and rating data | no | no redistribution permission relied on; nothing downloaded from it is committed |
| PyTorch, NumPy, Flask, Matplotlib, certifi, zstandard | dependencies | no | their own licences (BSD-style, MPL-2.0 for certifi) |

Chess pieces in the web app are Unicode characters.
