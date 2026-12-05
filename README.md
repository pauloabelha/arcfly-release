# ARC-Fly 🪰

**Can a policy fitted into a fruit fly’s wiring play ARC-AGI-3 from pixels?**

I tried it with a recurrent spiking model of the [MaleCNS connectome](https://male-cns.janelia.org/). Fit the weights offline, freeze them, and see what the circuit does when it sees the game.

**[Watch the 79-second demo](https://x.com/pauloabelha/status/2105741839089139847)** · [How it works](#what-the-fly-does) · [Check it](#check-it)

| Fitted public game | Levels cleared | Decisions |
| --- | ---: | ---: |
| AR25 | 5 / 8 | 131 |
| FT09 | 4 / 6 | 141 |
| TR87 | 2 / 6 | 39 |

The runs stopped at the stated caps: **11 levels, zero complete games.** The video shows three FT09 levels from an earlier checkpoint, followed by an update. Body animation is illustrative.

## What the fly does

```text
Current 64 × 64 frame → engineered input currents → recurrent spikes
                      → fixed action decoder → ARC game → next frame
```

The model retains neural state between moves and levels. A fixed decoder reads designated output spikes to choose a button or click. At play time the policy gets the current frame and legal actions; no LLM selects moves. Offline fitting used demonstrations and additional generated examples for the same games. The model uses MaleCNS wiring, but its inputs, output interface, and fitted weights are engineered. I haven’t tested whether the actual wiring beats a matched rewired graph. These are fitted-game results, not transfer or an official ARC score.

[Follow one decision through the code →](docs/METHOD.md#where-to-look-in-the-code)

## Check it

This is a **source release**. It includes the spiking runtime, the offline ARC SDK adapter, tests, and hashes for the expected TR87 trajectory. The frozen checkpoint is a separate release asset, not a Git-tracked file. A source clone alone does not include the weights.

On Linux/WSL with Python 3.12, `uv`, and a C++17 compiler:

```bash
git clone https://github.com/pauloabelha/arcfly-release.git
cd arcfly-release
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r research/continuous-requirements.lock.txt
.venv/bin/python -m unittest discover -s tests
```

The tests exercise frame selection, observation handling and action mapping. They need no API credentials, game downloads or connectome data.

To prepare the exact inputs:

```bash
.venv/bin/flywirehead prepare       # ~1.1 GB from the MaleCNS source
.venv/bin/python scripts/prepare_tr87.py
```

The preparation commands check the graph arrays and the TR87 source hashes. Game preparation uses the official ARC SDK; use your own `ARC_API_KEY` only if anonymous access is unavailable. If you already have the exact game locally, use `--environments PATH`.

Once the frozen `arcfly-tr87-checkpoint.npz` is attached on the [Releases page](https://github.com/pauloabelha/arcfly-release/releases), save it as `checkpoint/arcfly-tr87-checkpoint.npz`. Its exact checksum is pinned in [release-lock.json](release-lock.json). Then run:

```bash
.venv/bin/python scripts/reproduce_tr87.py --verify-only
.venv/bin/python scripts/reproduce_tr87.py --out runs/tr87-check
```

The runner executes in offline mode. It checks the checkpoint digest, one neural reset, unchanged weights, and a digest of the resulting actions, frames, ticks and spike counts. The expected result is **two capped levels in 39 decisions**. A fresh native rollout matched all 39 decisions, including frame hashes, neural ticks and spike counts, with both the original checkpoint and the release copy. [Read the verification note](docs/TR87-VERIFICATION.md). AR25 and FT09 were not rerun in this release check.

## Credits

[ARC-AGI-3](https://arcprize.org/arc-agi/3) · [MaleCNS paper](https://doi.org/10.1016/j.cell.2026.08.015) · [VisHarness](https://ming-zch.github.io/visharness/) · [Third-party notices](THIRD_PARTY.md) · [MIT license](LICENSE)
