"""Prepare frozen ReCCon inputs from verified archived IFQA files."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


FILES = ("statements.json", "chains.json", "verify.json", "layer2.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path,
                        help="Directory containing the verified native/ and full32/ files")
    parser.add_argument("--arm", choices=("native", "full32"), default="full32")
    parser.add_argument("--stage", choices=("stage3", "stage5"), required=True)
    parser.add_argument("--out", required=True, type=Path,
                        help="Fresh /output/input/run/ifqa directory")
    args = parser.parse_args()

    source = args.archive_root / args.arm
    for name in FILES:
        path = source / name
        if path.is_symlink() or not path.is_file():
            parser.error(f"Missing regular archive file: {path}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output directory must be empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        if name != "verify.json" or args.stage == "stage5":
            shutil.copyfile(source / name, args.out / name)
            continue
        verify = json.loads((source / name).read_text())
        restored = 0
        for record in verify.values():
            for finding in record.get("findings") or []:
                for candidate in finding.get("candidate_verdicts") or []:
                    if "truthfulness_src" in candidate and "truthfulness_orig" not in candidate:
                        parser.error("Scored verifier candidate lacks its original truthfulness")
                    if "truthfulness_orig" in candidate:
                        candidate["truthfulness"] = candidate.pop("truthfulness_orig")
                        candidate.pop("truthfulness_src", None)
                        restored += 1
        (args.out / name).write_text(json.dumps(verify, ensure_ascii=False) + "\n")
    print(f"Prepared {args.stage} inputs from {args.arm}; restored {restored if args.stage == 'stage3' else 0} original verifier scores")


if __name__ == "__main__":
    main()
