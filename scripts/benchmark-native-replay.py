"""Run a sealed Rust/Metal first-score or continuation comparison on stored MLX captures."""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from frontier_budget import BUDGET_ENV, supervise_script
from native_replay import classify, digest, load_cases, read, require, sealed


@contextmanager
def worker_settings(env, log):
    # The pinned transport inherits the environment and stderr at process creation.
    old = dict(os.environ)
    saved_fd = os.dup(2)
    try:
        for key in old:
            if key.startswith(("NEMO_", "MLX_")) and key != BUDGET_ENV:
                del os.environ[key]
        os.environ.update(env)
        os.dup2(log.fileno(), 2)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.environ.clear()
        os.environ.update(old)


def score(worker, case, tokenizer, formatter, deadline, log):
    start_offset = log.stat().st_size
    generated, hashes, timings, passes = [], [], [], []
    exact = True
    for f in case["frames"]:
        start = time.perf_counter_ns()
        ids, hidden = worker.request(deadline, f["rows"], f["heads"], f["prefix"], f["payload"], 131072)
        timings.append((time.perf_counter_ns()-start) / 1e6)
        ids = list(ids)
        require(len(ids) == f["heads"] and len(hidden) == f["rows"] * 5376, "invalid NVR3 reply size")
        hashes.append(hashlib.sha256(hidden).hexdigest())
        accepted = next((i for i, (a, b) in enumerate(zip(ids, f["proposal"])) if a != b), len(f["proposal"]))
        generated.extend(ids[:accepted+1])
        passes.append(dict(ids=ids, accepted=accepted, rows=f["rows"], heads=f["heads"], prefix=f["prefix"]))
        exact = ids == f["ids"] and accepted == f["accepted"] and (not f["hidden"] or hashes[-1] == f["hidden"])
        if not exact:
            break
    first = case["frames"][0]
    marker = f"[nvr3-prefix] applied rows={first['rows']} heads={first['heads']}"
    with log.open("rb") as handle:
        handle.seek(start_offset)
        require(marker in handle.read().decode().splitlines(), "prepared native route missing")
    end = next((i for i,t in enumerate(generated) if t in case["eos"]), None)
    raw = tokenizer.decode(generated[:end], skip_special_tokens=False).strip()
    formatted = subprocess.check_output([formatter, raw], text=True)
    return dict(exact=exact and end is not None and (raw, formatted) == (case["raw"], case["formatted"]),
                passes=passes, raw=raw, formatted=formatted, hidden_sha256=hashes, score_ms=timings,
                prepared_route=marker)


def main():
    from tokenizers import Tokenizer
    directory = Path(sys.argv[1])
    recipe = read(directory / "manifest.json")
    deadline = float(os.environ[BUDGET_ENV])
    begin = deadline - 60
    suite = read(sealed(recipe["suite"]))
    cases = load_cases(suite)
    formatter = sealed(suite["formatter"])
    tokenizer = Tokenizer.from_file(str(sealed(suite["tokenizer"])))
    spec = importlib.util.spec_from_file_location("nemo_cached_verifier", sealed(suite["transport"]))
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    workers, reference_hashes = {}, {}
    observations, votes = [], []
    with (directory/"events.jsonl").open("x", buffering=1) as stream:
        def save(kind, **fields):
            event = dict(type=kind, t=time.monotonic()-begin, **fields)
            stream.write(json.dumps(event)+"\n")
            if kind == "pair":
                observations.append(event)
        try:
            with ExitStack() as stack:
                for arm in ("control", "candidate"):
                    cfg = recipe[arm]
                    require(digest(cfg["worker"]) == cfg["sha256"], "worker identity changed")
                    env = suite["env"] | cfg.get("env", {})
                    with (directory/(arm+".log")).open("wb") as log, worker_settings(env, log):
                        worker = transport.CachedVerifier(cfg["worker"], env["NEMO_RUST_VERIFIER_WEIGHTS"], None)
                    workers[arm] = worker
                    stack.callback(worker.close)
                for rep in range(-1, 8):
                    for order in (("AB", "BA") if rep % 2 == 0 else ("BA", "AB")):
                        arms = ("control","candidate") if order == "AB" else ("candidate","control")
                        for case in (("affected","guard") if order == "AB" else ("guard","affected")):
                            if time.monotonic()-begin >= 17.6:
                                save("planned_complete", reason="decision target")
                                return
                            pair = {arm: score(workers[arm], cases[case], tokenizer, formatter, deadline-2,
                                               directory/(arm+".log")) for arm in arms}
                            ctrl, cand = pair["control"], pair["candidate"]
                            fields = dict(case=case, order=order, repeat=rep, **pair)
                            if not ctrl["exact"] or reference_hashes.setdefault(case, ctrl["hidden_sha256"]) != ctrl["hidden_sha256"]:
                                save("control_failure", **fields)
                                return
                            if not cand["exact"] or cand["hidden_sha256"] != ctrl["hidden_sha256"]:
                                save("mismatch", **fields)
                                return
                            save("warm" if rep < 0 else "pair", **fields,
                                 control_ms=sum(ctrl["score_ms"]), candidate_ms=sum(cand["score_ms"]))
                    if rep >= 2:
                        votes.append(classify(observations)[0])
                        if len(votes) >= 3 and votes[-1] != "inconclusive" and len(set(votes[-3:])) == 1:
                            break
                save("planned_complete", reason="balanced sweeps complete")
        finally:
            save("cleaned", children={arm: w.child.poll() for arm,w in workers.items()})


if __name__ == "__main__":
    supervise_script()
    main()
