"""Fetch an exact public TR87 build through the official ARC Prize SDK."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--environments", type=Path, default=ROOT / "data/arc-environments")
    args = parser.parse_args()
    game, = json.loads((ROOT / "release-lock.json").read_text())["games"]
    directory = args.environments.resolve()
    source = directory / game["source"]
    if not source.is_file():
        from arc_agi import Arcade, OperationMode
        arcade = Arcade(operation_mode=OperationMode.NORMAL, environments_dir=str(directory))
        if arcade.make(game["id"], seed=7) is None:
            raise SystemExit(f"Could not fetch {game['id']}; use a local copy of the exact ARC SDK environment.")
    if not source.is_file() or sha256(source.read_bytes()).hexdigest() != game["source_sha256"]:
        raise SystemExit(f"TR87 source missing or hash mismatch: {source}")
    print(f"Verified {game['id']} against the release lock.")

if __name__ == "__main__":
    main()
