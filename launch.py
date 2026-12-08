"""Launch and track jobs on the deployed Modal app. Jobs keep running after this exits.

  launch.py spawn <function> '<cfg json>' [--gpu H100]
  launch.py status [name-substring]      one line per job, with its result when finished
  launch.py wait <name> [<name> ...]     block until those jobs finish
"""
import argparse
import json
import os
import time

import modal

APP = "pokewar"
LEDGER = "runs/calls.jsonl"


def read_ledger():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def spawn(fn_name, cfg, gpu=None):
    fn = modal.Function.from_name(APP, fn_name)
    if gpu:
        fn = fn.with_options(gpu=gpu)
    call = fn.spawn(cfg)
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(dict(name=cfg["name"], fn=fn_name, gpu=gpu, call_id=call.object_id,
                                cfg=cfg, t=time.strftime("%m-%d %H:%M"))) + "\n")
    print(f"spawned {cfg['name']} -> {call.object_id}")
    return call


def poll(entry):
    """(state, result). state is running | done | failed."""
    try:
        return "done", modal.FunctionCall.from_id(entry["call_id"]).get(timeout=0)
    except TimeoutError:
        return "running", None
    except Exception as e:  # remote exception re-raised locally
        return "failed", f"{type(e).__name__}: {str(e)[:300]}"


def fmt(result):
    if isinstance(result, dict):
        return " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items() if k != "name")
    return str(result)


def status(substr=""):
    latest = {e["name"]: e for e in read_ledger()}
    for name, e in latest.items():
        if substr in name:
            state, result = poll(e)
            print(f"{state:8s} {name:28s} {fmt(result) if result is not None else ''}")


def wait(names, every=30):
    latest = {e["name"]: e for e in read_ledger()}
    pending = {n: latest[n] for n in names}
    while pending:
        for n in list(pending):
            state, result = poll(pending[n])
            if state != "running":
                print(f"{state:8s} {n:28s} {fmt(result)}", flush=True)
                del pending[n]
        if pending:
            time.sleep(every)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spawn"); s.add_argument("fn"); s.add_argument("cfg"); s.add_argument("--gpu")
    s = sub.add_parser("status"); s.add_argument("substr", nargs="?", default="")
    s = sub.add_parser("wait"); s.add_argument("names", nargs="+")
    a = ap.parse_args()
    if a.cmd == "spawn":
        spawn(a.fn, json.loads(a.cfg), a.gpu)
    elif a.cmd == "status":
        status(a.substr)
    else:
        wait(a.names)
