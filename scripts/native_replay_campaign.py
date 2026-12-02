"""Prepare pinned fixtures, launch a queued native replay, or review saved observations."""
import argparse
from contextlib import closing
import json
import os
import shutil
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from experiment_clock import SCHEMA, write_event
from native_replay import CASES, digest, load_cases, read, require, review, sealed, write

SCRIPTS = Path(__file__).resolve().parent


def ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": digest(path)}


def prepare_suite(args):
    oracle = read(args.oracle)
    def pinned(path, checksum):
        item = {"path": str(Path(path).resolve()), "sha256": checksum}
        sealed(item)
        return item
    suite = dict(stock_visit=pinned(oracle["stock_visit"], oracle["stock_visit_sha256"]),
                 tokenizer=pinned(oracle["tokenizer"], oracle["tokenizer_sha256"]),
                 formatter=pinned(args.formatter, oracle["formatter_sha256"]),
                 transport=ref(args.profile/"helper/scripts/nemo_cached_verifier.py"),
                 oracle=ref(args.oracle), env={"MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "1000"})
    for name in ("run-helper.sh", "profile.sh"):
        for line in (args.profile/name).read_text().splitlines():
            match = re.fullmatch(r"\s*export (NEMO_RUST_VERIFIER(?:_\w+)?)=(\S+)", line)
            if match:
                suite["env"][match[1]] = match[2]
    for name in CASES:
        case = oracle["fixtures"][name]
        suite[name] = dict(clip=case["clip"], passes=[dict(frame=pinned(case["frame"], case["sha256"]),
                           meta=pinned(case["meta"], case["meta_sha256"]), hidden_sha256=case["hidden"])])
    if args.repair_frames:
        require(args.repair_clip, "--repair-clip must identify the stock transcript")
        suite["affected"] = dict(clip=args.repair_clip, passes=[
            dict(frame=ref(args.repair_frames/f"{i:02d}.nvr1"), meta=ref(args.repair_frames/f"{i:02d}.json"))
            for i in range(2)])
    require("NEMO_RUST_VERIFIER_WEIGHTS" in suite["env"], "profile lacks weights")
    load_cases(suite)
    with args.out.open("x") as stream:
        json.dump(suite, stream, indent=2)


def observations(directory):
    path = directory/"events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def launch(args):
    recipe = read(args.recipe)
    candidate = recipe["id"]
    require(recipe["prediction"].strip(), "supply a falsifiable prediction")
    require(args.db.is_file(), "start the hypothesis clock at selection")
    require("NEMO_FRONTIER_DEADLINE" not in os.environ, "admission must precede the benchmark supervisor")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(args.db, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        if recipe.get("build"):
            write_event(db, candidate, "build", json.dumps(recipe["build"]))
            subprocess.run(recipe["build"], check=True)
        suite = read(sealed(recipe["suite"]))
        load_cases(suite)
        for asset in ("formatter", "tokenizer", "transport"):
            sealed(suite[asset])
        require(shutil.which(recipe["python"]), "replay interpreter is unavailable")
        build = read(recipe["arms_manifest"])
        manifest = dict(id=candidate, prediction=recipe["prediction"], suite=recipe["suite"],
                        recipe_sha256=digest(args.recipe), arms_manifest_sha256=digest(recipe["arms_manifest"]))
        for arm in ("control", "candidate"):
            cfg = build[arm]
            require(Path(cfg["worker"]).is_absolute() and digest(cfg["worker"]) == cfg["sha256"],
                    f"{arm} binary differs from build receipt")
            manifest[arm] = cfg
        require((manifest["control"]["sha256"], manifest["control"].get("env", {})) !=
                (manifest["candidate"]["sha256"], manifest["candidate"].get("env", {})),
                "candidate matches control")
        write(out/"manifest.json", manifest)
        command = [sys.executable, SCRIPTS/"experiment_clock.py", "--db", args.db, "gpu", candidate,
                   "--", recipe["python"], SCRIPTS/"benchmark-native-replay.py", out]
        with (out/"supervisor.log").open("x") as log:
            result = subprocess.run(command, stderr=log)
        records = [json.loads(line) for line in (out/"supervisor.log").read_text().splitlines()
                   if line.startswith('{"mode":')]
        supervisor = records[-1] if records else {"exit_code": result.returncode, "outcome": "launch_error"}
        write(out/"supervisor.json", supervisor)
        try:
            receipt = review(observations(out), supervisor)
        except (ValueError, KeyError) as exc:
            receipt = dict(outcome="inconclusive", reason=f"invalid observation: {exc}", supervisor=supervisor)
        receipt.update(manifest=ref(out/"manifest.json"), events=ref(out/"events.jsonl")
                       if (out/"events.jsonl").exists() else None)
        write(out/"reviewed.json", receipt)
        print(json.dumps(receipt, indent=2))
        return result.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ops = p.add_subparsers(dest="action", required=True)
    prepare = ops.add_parser("prepare-suite")
    for key in ("oracle", "profile", "formatter", "out"):
        prepare.add_argument("--"+key, required=True, type=Path)
    prepare.add_argument("--repair-frames", type=Path, help="pinned MLX capture directory with 00 and 01")
    prepare.add_argument("--repair-clip", help="matching stock visit clip ID")
    screen = ops.add_parser("screen")
    for key in ("db", "recipe", "out"):
        screen.add_argument("--"+key, required=True, type=Path)
    ops.add_parser("review").add_argument("directory", type=Path)
    args = p.parse_args()
    if args.action == "prepare-suite":
        prepare_suite(args)
    elif args.action == "review":
        print(json.dumps(review(observations(args.directory), read(args.directory/"supervisor.json")), indent=2))
    else:
        return launch(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
