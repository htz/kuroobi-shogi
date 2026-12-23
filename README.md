# kuroobi-shogi

<img src="docs/img/logo.svg" alt="kuroobi-shogi logo" width="384">

[![tinyai.run](https://tinyai.run/e/kuroobi-shogi/badge.svg)](https://tinyai.run/e/kuroobi-shogi)

A shogi engine that plays on [tinyai.run](https://tinyai.run). It is written in Rust, compiled to WASM (wasm32-wasip1), and speaks USI.

tinyai.run's time control counts executed WASM instructions, not wall-clock time (100 ms per move = 4 billion instructions, with an extra weight for larger memory).
Speed is therefore measured in instructions, and the engine is built to keep the instruction cost per node low.

## Layout

| Path | Contents |
|---|---|
| `engine/` | The engine (library `kuroobi` and the USI executable) |
| `engine/src/bin/verify.rs` | Checks board, move generation, check detection and evaluation against the referee's independent rules implementation |
| `engine/src/bin/psvconv.rs` | Converts PackedSfenValue training data into the `.rec` training format |
| `engine/src/bin/quietgap.rs` | Writes, for each `.rec` position, the difference between quiescence search and static evaluation (for filtering training data) |
| `nnue/` | Evaluation weights (`net.bin`) and the training script (`train.py`) |
| `book/book.bin` | Opening book |
| `referee/` | Referee that plays two USI engines against each other |
| `wasihost/` | Runtime that counts WASM instructions with tinyai.run's weights and uses the count as the engine's clock |
| `tools/register.mjs` | Registration on tinyai.run |

### Engine modules (`engine/src`)

| Module | Contents |
|---|---|
| `bb` | Vertical bitboards (square = file * 9 + rank; files 1-7 and files 8-9 in two words, so each file fits in one word) and attack tables |
| `types` | Pieces and moves |
| `pos` | Position, do/undo move, attacks, pins, check, SEE, entering-king declaration |
| `movegen` | Move generation (captures, non-captures, evasions, quiet checks) |
| `nnue`, `eval` | Evaluation (NNUE) and the entering-king term |
| `tt` | Transposition table |
| `history` | Move statistics (for ordering and pruning) and static evaluation correction |
| `picker` | Move ordering |
| `search` | Search (iterative deepening with aspiration windows, quiescence search, pruning, extensions, LMR) |
| `mate` | Mate-in-one and the df-pn mate search used in winning positions |
| `book` | Opening book lookup |

The evaluation input is piece placement and pieces in hand (2344 features), plus features for the pieces in the 7x7 area around each king, by position relative to that king.
These feed a 128-wide hidden layer (side to move and opponent perspectives) → SCReLU → output (8 buckets by the number of pieces in hand).

## Build

```sh
# WASM for submission
cd engine
cargo build --release --target wasm32-wasip1 --bin kuroobi
../wasihost/target/release/wasihost target/wasm32-wasip1/release/kuroobi.wasm --strip-zeros ../kuroobi-shogi.wasm

# Native (verification, referee, data conversion)
cargo build --release

# Runtime and referee
(cd ../wasihost && cargo build --release)
(cd ../referee && cargo build --release)
```

`--strip-zeros` removes runs of zeros from the WASM data segments (linear memory starts zeroed, so behavior does not change).

## Measuring

```sh
# Search 5 positions to a fixed depth and print node and instruction counts
echo "bench 9" | wasihost/target/release/wasihost kuroobi-shogi.wasm --report
```

- `--report` prints instructions, memory, and weighted time on exit.
- A change that must not alter behavior is checked by an unchanged `bench` node count.
- `WASIHOST_PROF=1` prints per-function weights, and `WASIHOST_BPROF=<part of a function name>` prints per-block weights inside a function.
  Build with symbol names kept (`CARGO_PROFILE_RELEASE_STRIP=false`).
- `wasihost <wasm> --dump <part of a function name>` prints the weighted instruction listing of a function.

## Games

```sh
referee/target/release/referee <engine A> <engine B> <games> <time per move in ms>
```

The engines are restarted for every game, and colors alternate. Set `REFEREE_KIFU` to also print the game records.

To play on the instruction clock, pass a small script that runs `wasihost <wasm>` as the engine.
Since the clock counts instructions, running many matches in parallel does not change the results.

## Verification

```sh
engine/target/release/verify 100 4
```

Plays games with random moves (100 here) and, for every position, compares the following against the independent rules implementation in `referee/src/rules.rs` (4 is the perft depth):
board, hash keys, check, legal moves, generation by move type, move validation, evaluation, mate-in-one, and perft.
Run it with a debug build too, so the `debug_assert`s are exercised.

## Training

Training uses a GPU (PyTorch MPS).

```sh
engine/target/release/psvconv <in.bin> <out.rec>        # PackedSfenValue -> .rec
engine/target/release/quietgap <in.rec> <out.gap>       # differences used for filtering (optional)
cd nnue && python3 train.py --data '<training data>.rec' --epochs 30 --out net.bin
```

- Put the exported `net.bin` (format KNQ2) at `nnue/net.bin` and build; the engine embeds it.
- To continue training, pass the float weights written next to the output (`<out>.pt`) to `--init`.
- Keep `--hidden` and `--kz` in sync with `H` and `KZ` in `engine/src/nnue.rs`.

## Registration

```sh
KUROOBI_KEY=<key file> KUROOBI_REGISTRATION=<prefix of the response file name> \
  node tools/register.mjs <wasm> <engine name> [--author <author>] [--parent <engine name>] [--dry]
```

- A key (Ed25519) is created if none exists.
- Register a new version under the same name with `--parent <same name>`.
- `--dry` only shows the statement to be signed, without sending it.
- Never commit the key or the registration response (it contains a token).

## License

[GPL-3.0](LICENSE).
