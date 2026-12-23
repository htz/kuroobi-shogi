# kuroobi-shogi (shogi engine for tinyai.run)

## Language

- Everything committed is written in English: code, identifiers, comments, doc comments, string literals and program output, documents (README, CLAUDE.md), CI, and commit messages.
- Do not leave any other language in committed files. Check before committing:
  `git grep -IlP '[\x{3000}-\x{30FF}\x{4E00}-\x{9FFF}\x{FF00}-\x{FFEF}]'` must print nothing (also check the commit message).

## Measuring

- tinyai.run's time control counts executed WASM instructions, not wall-clock time (100 ms per move = 4 billion instructions).
  Compare speed by instruction count, never by run time. Native or Node nps is not used for decisions.
- Measure instructions with `wasihost/target/release/wasihost <engine.wasm> --report`. Its clock is also derived from the instruction count.
  - wasihost instruments the WASM and counts with the instruction weights of spec §4 (call 4, i32 division 16, SIMD per lane, etc.; `wasihost/src/meter.rs`).
  - SIMD does not make things faster (i16x8.add costs 8, q15mulr 44, min/max 18). Evaluation cost is roughly proportional to the hidden layer width.
  - More memory adds an occupancy weight and reduces the usable time (`weight()` in `wasihost/src/main.rs`).
  - Fixed depth: `echo "bench 9" | wasihost <engine.wasm> --report` gives node and instruction counts. A change that must not alter behavior must keep the node count identical.
  - Per-function weights: build with symbol names kept (`CARGO_PROFILE_RELEASE_STRIP=false`) and run with `WASIHOST_PROF=1`.
    Per-block weights inside a function: `WASIHOST_BPROF=<part of the function name>`. Weighted instruction listing of a function: `wasihost x.wasm --dump <part of the function name>`.
- Build the WASM with `cargo build --release --target wasm32-wasip1 --bin kuroobi`, then strip zero runs from the data segments with `wasihost <in.wasm> --strip-zeros <out.wasm>`.
- Acceptance:
  - An optimization that does not change the search (`bench 9` node count identical) is accepted without games if it reduces instructions.
  - A change that alters the search (pruning, transposition table, move ordering, ...) is checked with games on the instruction clock (`referee`). Only try changes likely to matter; 80 games are enough.
    Do not chase differences of a few percent one by one with 160 games.
  - A change that is clearly stronger by reasoning (larger transposition table, using unused time, ...) goes in without measurement.
  - Watch games in progress and stop as soon as the difference is clear. Run several trials concurrently (the clock is instruction based, so parallel runs give the same results).
  - Once a trial is decided, carry it through to the end, including investigating bugs and the next trial, without stopping to ask.

## Verification

- After touching the board or move generation, run `engine/target/release/verify 100 4` (checks against the independent rules implementation in `referee/src/rules.rs`). Run it with a debug build too, so the `debug_assert`s are exercised.

## NNUE training

- Training requires a GPU (PyTorch MPS). Do not train on CPU only.
- Training data is `.rec` records converted with `engine/src/bin/psvconv.rs`.
- Input features: piece placement and pieces in hand (2344), plus king-area features (pieces in the (2*KZ+1)^2 squares around each king, by position relative to that king).
  Keep `KZ` in `engine/src/nnue.rs` (currently 3 = 7x7) and `train.py --kz` in sync. They improve evaluation but make each node heavier, so they only win with well-trained weights.
- Weights are produced by `nnue/train.py` (format KNQ2) and placed at `nnue/net.bin` before building. Continue training from the float weights written next to the output (`<out>.pt`); starting from quantized weights accumulates rounding error.
  Keep `H` in `engine/src/nnue.rs` in sync. Rebuild comparison WASMs after changing the weights or `H`.

## Other

- Put scratch files, scripts and measurement results in `tmp/`, which is not tracked.
- Rules that depend on the local environment go in `CLAUDE.local.md`, which is not tracked.
