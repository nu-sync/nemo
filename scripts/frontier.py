#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Track Stop-to-paste experiments in the benchmark-stop.py ledger.

Record the prediction, attach the MLX helper's screen, confirmation and real-time
runs, and close the idea with its measured outcome.

    uv run scripts/frontier.py propose "Preview at the last pause" --predict-ms 25 --why "hint covers all speech"
    uv run scripts/frontier.py attach I-025 artifacts/performance/stop-20261130-101500
    uv run scripts/frontier.py close I-025 kept --result "request -8.1% in real time" --pr 31
    uv run scripts/frontier.py close I-025 dropped --why "no measurable difference in three screens"
    uv run scripts/frontier.py status        # open ideas and what each needs next
    uv run scripts/frontier.py render        # rewrite the tables in the ledger

Records live in `.agents/skills/fast-benchmark-nemo/references/ideas.jsonl`, one idea a
line, and `ledger.md` beside it is rendered from them.
"""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / ".agents/skills/fast-benchmark-nemo/references"
IDEAS = REFERENCES / "ideas.jsonl"
LEDGER = REFERENCES / "ledger.md"
START, END = "<!-- ideas:start -->", "<!-- ideas:end -->"
RUST_FRONTIER_GUIDE = "See docs/performance.md#rustmetal-performance-frontier for Rust/Metal work."
# The inner loop's three runs, in the order an idea passes them.
STAGES = ("screened", "confirmed", "real-time")
# This many runs in a row without a gain, and the idea has had its chance.
PATIENCE = 3


def load(path=None):
    path = path or IDEAS
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(ideas, path=None):
    path = path or IDEAS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(idea, ensure_ascii=False) + "\n" for idea in ideas))


def find(ideas, identifier):
    for idea in ideas:
        if idea["id"].lower() == identifier.lower():
            return idea
    raise ValueError(f"no idea {identifier}. `frontier.py status` lists them")


def propose(ideas, title, predict_ms, why, today, known=None, needs=None):
    """A new idea. The prediction comes first, so a surprising result can be seen as one."""
    if predict_ms is None or not (why or "").strip():
        raise ValueError("an idea needs --predict-ms and --why: what it should save, and the reasoning")
    number = max([int(idea["id"].split("-")[1]) for idea in ideas], default=0) + 1
    idea = {"id": f"I-{number:03d}", "title": title.strip(), "proposed": today, "predict_ms": predict_ms,
            "why": why.strip(), "status": "proposed", "runs": []}
    if known:
        idea["known"] = known
    if needs:
        idea["needs"] = needs
    ideas.append(idea)
    return idea


def stage_of(results):
    """Which of the inner loop's runs a benchmark result is, or why it is none of them."""
    if results.get("state") != "complete":
        raise ValueError("the run did not finish, so it shows nothing")
    if not results.get("comparison"):
        raise ValueError("the run compared nothing. Use --reference, --baseline, or --baseline with --real-time")
    if results.get("reference"):
        return "screened"
    return "real-time" if results.get("pace") == "real-time" else "confirmed"


def summary_of(results, output):
    """What the outer loop needs from one run."""
    comparison, verdict = results["comparison"], results.get("verdict") or {}
    low, high = comparison["total"]["interval"]
    quality = results.get("quality") or {}
    speed_gate = verdict.get("meets_speed_gate")
    if speed_gate is None and verdict.get("quality") == "pass":
        speed_gate = verdict.get("meets_gate")
    unverified = set(quality.get("unstable") or []) | set(quality.get("unaccepted") or [])
    return {"stage": stage_of(results), "started": results.get("started"), "output": output,
            "commit": (results.get("revision") or {}).get("commit"),
            "speed": verdict.get("speed", "not judged"),
            **({"meets_speed_gate": speed_gate} if speed_gate is not None else {}),
            **({"gate_reason": verdict["reason"]} if verdict.get("reason") else {}),
            "total_percent": round(100 * (comparison["total"]["ratio"] - 1), 1),
            "total_interval": [round(100 * (low - 1), 1), round(100 * (high - 1), 1)],
            **{f"{rank}_percent": round(100 * (comparison[rank]["ratio"] - 1), 1)
               for rank in ("p50", "p95", "p99") if rank in comparison},
            "noise_percent": round(100 * (results.get("noise") or {}).get("total", 0), 1),
            "transcripts_changed": len(quality.get("changed") or {}),
            **({"unverified_transcripts": len(unverified)} if unverified else {})}


def attach(idea, results, output):
    """Add a run to an open idea and move its status forward. Returns advice for the outer loop."""
    if idea["status"] in ("kept", "dropped"):
        raise ValueError(f"{idea['id']} is closed as {idea['status']}. Propose a new idea to try it again")
    run = summary_of(results, output)
    idea["runs"].append(run)
    reached = max(STAGES.index(entry["stage"]) for entry in idea["runs"])
    idea["status"] = STAGES[reached]
    if run["transcripts_changed"]:
        return (f"{run['transcripts_changed']} transcripts changed. Stop: that is the maintainer's decision, "
                "however much time it saves.")
    if run.get("unverified_transcripts"):
        return "Verify exact transcripts against a stable, accepted reference before using this run."
    recent = [entry["speed"] for entry in idea["runs"][-PATIENCE:]]
    if len(recent) == PATIENCE and "faster" not in recent:
        return f"{PATIENCE} runs in a row without a gain. Drop it, or say what has changed before another."
    if run["speed"] == "slower":
        return "Slower. Drop it unless the prediction says why this run misleads."
    if run["speed"] == "not judged":
        return "Not judged: the run could not be trusted. Run it again on a cool, quiet machine."
    if run["speed"] != "faster":
        return ("No measurable difference. For an expected small gain, confirm with `--baseline installed "
                "--rounds 4`; otherwise drop it.")
    if run["stage"] == "real-time" and not run.get("meets_speed_gate", True):
        return run.get("gate_reason") or "The paced gain did not meet the keep threshold."
    return {"screened": "Faster in a screen, which is provisional. Next: `--baseline installed`.",
            "confirmed": "Faster against a live baseline. Next: `--baseline installed --real-time`.",
            "real-time": "Faster in real time. It can be kept: `frontier.py close ID kept --result ...`."}[run["stage"]]


def unmet(idea, evidence, accepted):
    """Why an idea cannot be kept yet, or None."""
    changed = [run for run in idea["runs"] if run["transcripts_changed"]]
    if changed and not accepted:
        return ("a run changed transcripts. Keeping it needs the maintainer's decision: pass "
                "--maintainer-accepted once they have given it")
    real = [run for run in idea["runs"] if run["stage"] == "real-time"]
    if any(run["speed"] == "faster" and run.get("meets_speed_gate", True)
           and not run.get("unverified_transcripts") for run in real):
        return None
    if (evidence or "").strip():
        return None
    if real and real[-1].get("unverified_transcripts"):
        return "its real-time run needs exact transcripts from a stable, accepted reference"
    if real and real[-1]["speed"] == "faster" and not real[-1].get("meets_speed_gate", True):
        return real[-1].get("gate_reason") or "the paced gain did not meet the keep threshold"
    if real:
        return f"its real-time run was {real[-1]['speed']}, not faster"
    return ("no real-time run is attached, and only real-time runs count against the goal. For a change "
            "the Stop benchmark cannot see, such as the daemon or a cold start, pass --evidence with what "
            "was measured instead")


def close(idea, outcome, today, result=None, why=None, evidence=None, pr=None, cost=None, accepted=False):
    if idea["status"] in ("kept", "dropped"):
        raise ValueError(f"{idea['id']} is already closed as {idea['status']}")
    if outcome == "kept":
        if reason := unmet(idea, evidence, accepted):
            raise ValueError(f"{idea['id']} cannot be kept: {reason}")
        if not (result or "").strip():
            raise ValueError("a kept idea needs --result: what it measured")
        idea.update(result=result.strip())
    else:
        if not (why or "").strip():
            raise ValueError("a dropped idea needs --why, with its numbers: it saves the next person the same hour")
        idea.update(why_dropped=why.strip())
    for key, value in (("evidence", evidence), ("pr", pr), ("cost", cost)):
        if value:
            idea[key] = value
    if accepted:
        idea["maintainer_accepted_transcripts"] = True
    idea.update(status=outcome, closed=today)
    return idea


def next_step(idea):
    if idea["status"] == "proposed":
        return "screen it: `benchmark-stop.py --reference`"
    last = idea["runs"][-1] if idea["runs"] else {}
    if last.get("transcripts_changed"):
        return "the maintainer's decision on changed transcripts"
    return {"screened": "confirm: `--baseline installed`", "confirmed": "real time: `--baseline installed --real-time`",
            "real-time": "close it as kept or dropped"}[idea["status"]]


def cell(text):
    return str(text or "").replace("|", "\\|").replace("\n", " ")


def tables(ideas):
    """The ledger's three tables, as Markdown."""
    kept = [idea for idea in ideas if idea["status"] == "kept"]
    dropped = [idea for idea in ideas if idea["status"] == "dropped"]
    opened = [idea for idea in ideas if idea["status"] not in ("kept", "dropped")]
    lines = ["## Shipped", "", "| ID | Idea | Predicted | Result |", "| --- | --- | ---: | --- |"]
    for idea in kept:
        predicted = "" if idea.get("predict_ms") is None else f"{idea['predict_ms']:g} ms"
        result = cell(idea.get("result")) + (f" (cost: {cell(idea['cost'])})" if idea.get("cost") else "")
        lines.append(f"| {idea['id']} | {cell(idea['title'])} | {predicted} | {result} |")
    lines += ["", "## Tried and dropped", "", "| ID | Idea | Why it was dropped |", "| --- | --- | --- |"]
    lines += [f"| {idea['id']} | {cell(idea['title'])} | {cell(idea.get('why_dropped'))} |" for idea in dropped]
    lines += ["", "## Open", "", "| ID | Idea | Status | What is known | Next |", "| --- | --- | --- | --- | --- |"]
    for idea in opened:
        known = idea.get("known") or idea.get("why")
        lines.append(f"| {idea['id']} | {cell(idea['title'])} | {idea['status']} | {cell(known)} | "
                     f"{cell(idea.get('needs') or next_step(idea))} |")
    return "\n".join(lines)


def render(ideas, ledger=None):
    """Rewrite the tables between the ledger's markers. The prose around them is kept."""
    ledger = ledger or LEDGER
    text = ledger.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{ledger} has no {START} and {END} markers")
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    ledger.write_text(f"{head}{START}\n\n{tables(ideas)}\n\n{END}{tail}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=RUST_FRONTIER_GUIDE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("propose", help="record an idea before testing it")
    new.add_argument("title")
    new.add_argument("--predict-ms", type=float, help="what it should save at the median, in milliseconds")
    new.add_argument("--why", help="the reasoning behind the prediction")
    new.add_argument("--known", help="what is already known about it")
    new.add_argument("--needs", help="what it is waiting for, if it cannot be tested yet")
    add = commands.add_parser("attach", help="attach a benchmark run to an idea")
    add.add_argument("id")
    add.add_argument("run", type=Path, help="the run's output directory, which holds results.json")
    end = commands.add_parser("close", help="close an idea as kept or dropped")
    end.add_argument("id")
    end.add_argument("outcome", choices=("kept", "dropped"))
    end.add_argument("--result", help="kept: what it measured. Write --result=-9% when it starts with a minus")
    end.add_argument("--why", help="dropped: why, with its numbers")
    end.add_argument("--evidence", help="kept without a real-time run: what was measured instead")
    end.add_argument("--pr", help="the pull request that shipped it")
    end.add_argument("--cost", help="memory, power or behaviour it costs")
    end.add_argument("--maintainer-accepted", action="store_true",
                     help="the maintainer accepted the transcripts this idea changed")
    commands.add_parser("status", help="list open ideas in the Stop benchmark ledger", epilog=RUST_FRONTIER_GUIDE)
    commands.add_parser("render", help="rewrite the tables in the ledger")
    args = parser.parse_args(argv)
    ideas, today = load(), date.today().isoformat()
    try:
        if args.command == "propose":
            idea = propose(ideas, args.title, args.predict_ms, args.why, today, args.known, args.needs)
            print(f"{idea['id']}: {idea['title']} (predicted {idea['predict_ms']:g} ms). Next: {next_step(idea)}")
        elif args.command == "attach":
            results = args.run / "results.json"
            if not results.is_file():
                raise ValueError(f"{results} does not exist")
            idea = find(ideas, args.id)
            try:
                output = str(args.run.resolve().relative_to(ROOT))
            except ValueError:
                output = str(args.run)
            advice = attach(idea, json.loads(results.read_text()), output)
            run = idea["runs"][-1]
            print(f"{idea['id']} is {idea['status']}: {run['stage']} run, {run['speed']}, total "
                  f"{run['total_percent']:+.1f}% ({run['total_interval'][0]:+.1f}% to {run['total_interval'][1]:+.1f}%), "
                  f"predicted {idea['predict_ms']:g} ms.\n{advice}")
        elif args.command == "close":
            idea = close(find(ideas, args.id), args.outcome, today, args.result, args.why, args.evidence,
                         args.pr, args.cost, args.maintainer_accepted)
            print(f"{idea['id']} closed as {idea['status']}.")
        elif args.command == "status":
            if sys.stdout.isatty() and sys.stderr.isatty():
                print(RUST_FRONTIER_GUIDE, file=sys.stderr)
            for idea in ideas:
                if idea["status"] not in ("kept", "dropped"):
                    print(f"{idea['id']}  {idea['status']:<10} {idea['title']}\n        next: "
                          f"{idea.get('needs') or next_step(idea)}")
            return 0
    except ValueError as error:
        print(f"frontier: {error}", file=sys.stderr)
        return 1
    save(ideas)
    render(ideas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
