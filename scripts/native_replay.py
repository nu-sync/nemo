"""Load sealed full-target captures and review paired NVR3 screen evidence."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct

CASES = ("affected", "guard")
ORDERS = ("AB", "BA")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sealed(ref):
    path = Path(ref["path"])
    require(path.is_absolute() and digest(path) == ref["sha256"], f"sealed file differs: {path}")
    return path


def load_cases(suite):
    stock = {row["clip"]: row for row in read(sealed(suite["stock_visit"]))["rows"]}
    cases = {}
    for case in CASES:
        spec = suite[case]
        row = stock[spec["clip"]]
        require(row["decoder"] == "pinned-mlx", "expected stock MLX reference")
        frames, generated, retained = [], [], b""
        require(len(spec["passes"]) in (1, 2), "expected a one- or two-pass capture")
        for i, item in enumerate(spec["passes"]):
            frame = sealed(item["frame"]).read_bytes()
            meta = read(sealed(item["meta"]))
            total, heads = struct.unpack_from("<II", frame)
            payload = frame[8:]
            ids, proposal = meta["mlx_ids"], meta["proposal"]
            accepted = meta["accepted"]
            matched = next((j for j, (a, b) in enumerate(zip(ids, proposal)) if a != b), len(proposal))
            require((total, heads) == (meta["rows"], meta["scored_rows"]) and
                    len(payload) == total * 5376 and payload.startswith(retained) and
                    len(ids) == heads and len(proposal) < heads and accepted == matched,
                    "capture geometry, prefix or acceptance differs")
            if i:
                require(meta["committed_before"] == generated[:-1] and meta["current"] == generated[-1],
                        "saved continuation belongs to another first pass")
            else:
                require(not meta["committed_before"] and meta["current"] is None, "expected fresh first pass")
            prefix = len(retained) // 5376
            require(0 < heads <= total - prefix and meta.get("mlx_pass_rows", total - prefix) == total - prefix,
                    "invalid suffix geometry")
            frames.append(dict(rows=total-prefix, heads=heads, prefix=prefix, payload=payload[len(retained):],
                               ids=ids, proposal=proposal, accepted=accepted, hidden=item.get("hidden_sha256")))
            generated.extend(ids[:accepted + 1])
            # The next pass replaces rejected proposal rows with the verified current token and a new draft.
            retained = payload[:(total - len(proposal) + accepted) * 5376]
        require(any(t in meta["eos"] for t in generated), "capture must finish at EOS")
        cases[case] = dict(frames=frames, eos=meta["eos"], raw=row["text"], formatted=row["formatted"])
    return cases


def classify(events):
    if any(e["type"] in ("error", "control_failure") for e in events):
        return "inconclusive", "reference or runtime failure", {}
    if any(e["type"] == "mismatch" for e in events):
        return "drop", "candidate parity failure", {}
    result = {}
    for case in CASES:
        for order in ORDERS:
            pairs = [e for e in events if e["type"] == "pair" and e["case"] == case and e["order"] == order]
            gains = [e["control_ms"] - e["candidate_ms"] for e in pairs]
            if not gains:
                return "inconclusive", "missing paired comparison", result
            require(all(math.isfinite(e[key]) and e[key] > 0 for e in pairs
                        for key in ("control_ms", "candidate_ms")), "invalid timing")
            tails = {arm: [sorted(e[arm + "_ms"] for e in pairs)[math.ceil(len(pairs)*q)-1]
                           for q in (.95, .99)] for arm in ("control", "candidate")}
            result[case, order] = dict(n=len(gains), median_ms=statistics.median(gains), tails=tails,
                                       faster=sum(x > 0 for x in gains), slower=sum(x < 0 for x in gains))
    if min(v["n"] for v in result.values()) < 3:
        return "inconclusive", "insufficient pairs", result

    def repeated(v, faster):
        count = v["faster" if faster else "slower"]
        return count >= math.ceil(2*v["n"]/3) and v["median_ms"] * (1 if faster else -1) > .5

    if any(all(repeated(result[case, order], False) for order in ORDERS) for case in CASES):
        return "drop", "repeatable regression", result
    if all(repeated(result["affected", order], True) and result["guard", order]["median_ms"] >= -.5
           for order in ORDERS):
        if any(any(a > b for a, b in zip(v["tails"]["candidate"], v["tails"]["control"]))
               for v in result.values()):
            return "inconclusive", "screen tail regression", result
        return "advance", "affected gain and passing guard", result
    return "inconclusive", "no repeatable gain in both orders", result


def review(events, supervisor):
    outcome, reason, summary = classify(events)
    cleaned = any(e["type"] == "cleaned" and set(e["children"]) == {"candidate", "control"}
                  and all(v is not None for v in e["children"].values()) for e in events)
    complete = any(e["type"] in ("planned_complete", "mismatch", "control_failure") for e in events)
    if not cleaned or not complete or supervisor["outcome"] != "completed" or supervisor["exit_code"] != 0:
        outcome, reason = "inconclusive", "supervisor or cleanup incomplete"
    return dict(outcome=outcome, reason=reason, supervisor=supervisor, cleaned=cleaned,
                paired={f"{case}_{order}": value for (case, order), value in summary.items()})
