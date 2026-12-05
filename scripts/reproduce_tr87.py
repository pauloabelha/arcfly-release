"""Reproduce the frozen nominal checkpoint through the official offline ARC SDK."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def verify_release(*, require_checkpoint):
    doc = json.loads((ROOT / "release-lock.json").read_text())
    for record in doc["files"]:
        require(sha(ROOT / record["path"]) == record["sha256"],
                f"Release-file hash mismatch: {record['path']}")
    if require_checkpoint:
        checkpoint = ROOT / doc["checkpoint"]
        require(checkpoint.is_file(), f"Missing frozen checkpoint: {checkpoint}")
        require(sha(checkpoint) == doc["checkpoint_sha256"], "Wrong frozen checkpoint")
    return doc, doc



PARTS = (
    "action", "coordinates", "before", "after", "neural_tick_before",
    "neural_tick_after", "output_spikes", "output_counts",
)


def frame_hash(frame):
    import numpy as np

    return hashlib.sha256(np.asarray(frame, dtype="<i2").tobytes()).hexdigest()


def digest_trajectory(steps):
    payload = json.dumps([[step[k] for k in PARTS] for step in steps],
                         separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def native_episode(game, spec, checkpoint):
    import numpy as np
    from research.continuous_relay import ContinuousRelayNative
    from research.semidisjoint_native_composite import array_sha256

    runtime = ContinuousRelayNative(checkpoint, period_ms=300, readout_start_ms=100,
                                    readout="coincidence", coincidence_window_ms=0)
    resets = 0
    original_reset = runtime.brain.reset

    def audited_reset(*args, **kwargs):
        nonlocal resets
        resets += 1
        return original_reset(*args, **kwargs)

    runtime.brain.reset = audited_reset
    require(game.current.levels_completed == 0 and not game.current.complete
            and game.current.state != "GAME_OVER", "Expected the initial unfinished game")
    runtime.start_episode()
    weights = array_sha256(runtime.brain.weight)
    steps = []
    for _ in range(spec["actions"]):
        before = game.current
        if (before.complete or before.state == "GAME_OVER"
                or before.levels_completed >= spec["levels"]):
            break
        tick = runtime.brain.cursor
        action, coordinates = runtime.choose_action(before.frame, before.available_actions)
        after = game.step(action, coordinates).after
        readout_tick = tick + round(100 / runtime.brain.dt)
        counts = [int(np.count_nonzero(
            (runtime.timed_events[:, 0] >= readout_tick)
            & (runtime.timed_events[:, 1] == neuron)))
            for neuron in runtime.outputs[:7]]
        steps.append(dict(action=action, coordinates=coordinates,
                          before=frame_hash(before.frame), after=frame_hash(after.frame),
                          neural_tick_before=tick, neural_tick_after=runtime.brain.cursor,
                          output_spikes=len(runtime.timed_events), output_counts=counts))
    require(resets == 1, f"Expected one neural reset, got {resets}")
    require(array_sha256(runtime.brain.weight) == weights, "Neural weights changed")
    return dict(levels=game.current.levels_completed, state=game.current.state,
                actual_neural_reset_calls=resets, weights_sha256=weights, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--games", nargs="+", choices=("tr87",), default=("tr87",))
    parser.add_argument("--environments", type=Path, default=Path(
        os.environ.get("ARCFLY_ENVIRONMENTS", ROOT / "data/arc-environments")))
    parser.add_argument("--out", type=Path, default=ROOT / "runs/reproduce-continuous-sdk")
    args = parser.parse_args()
    release, manifest = verify_release(require_checkpoint=True)
    if args.verify_only:
        return
    selected = [g for g in release["games"] if g["id"][:4] in args.games]
    environments = args.environments.resolve()
    for g in selected:
        require(sha(environments / g["source"]) == g["source_sha256"],
                f"Wrong game source: {g['id']}")
    os.environ.setdefault("FLYWIREHEAD_DATA", str(ROOT / "data"))
    for label in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[label] = "1"
    sys.path.insert(0, str(ROOT))
    from research.official_arc_sdk import OfflineArcade

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    arcade = OfflineArcade(environments, out / "recordings")
    results = []
    for spec in selected:
        game = arcade.open(spec["id"], seed=7)
        report = native_episode(game, spec, ROOT / manifest["checkpoint"])
        report_path = out / f"{spec['id']}.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        require(report["levels"] == spec["levels"], "Unexpected number of cleared levels")
        n = len(report["steps"])
        require(n == spec["actions"], "Unexpected number of native decisions")
        require(digest_trajectory(report["steps"]) == spec["trajectory_sha256"],
                f"Native trajectory mismatch for {spec['id']}; inspect {report_path}")
        print(f"PASS {spec['id']}: {spec['levels']} levels, {n} matching native decisions", flush=True)
        results.append(dict(game=spec["id"], levels=spec["levels"], decisions=n,
                            exact_reference_match=True, sha256=sha(report_path)))
    (out / "verification.json").write_text(json.dumps(
        dict(mode="native_inference",
             backend="official_arc_sdk_offline", checkpoint_sha256=manifest["checkpoint_sha256"],
             games=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
