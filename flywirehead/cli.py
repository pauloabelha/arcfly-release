"""Prepare or verify the MaleCNS graph for the ARC-Fly runner."""
import argparse
import json
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("command", choices=("prepare", "verify"))
    args = parser.parse_args()
    os.environ["FLYWIREHEAD_DATA"] = str(args.data.resolve())
    from .data import prepare, verify
    if args.command == "prepare":
        prepare()
    else:
        print(json.dumps(verify(), indent=2))
