#!/usr/bin/env python3
"""Run one reconstruction command and retain its exact invocation, duration, and result."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def emit(file, record):
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
    fd = os.open(file, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)

def run(root, name, argv, output=None):
    directory = root / "profile" / "tools"
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    stem = directory / (name + "-" + identifier[:8])
    stdout = stem.with_suffix(".stdout")
    stderr = stem.with_suffix(".stderr")
    event = dict(id=identifier, stage=name, argv=argv, cwd=os.getcwd(), started=now(),
                 actor="program", decision_id=os.environ.get("REAL2SIM_DECISION_ID"), stdout=str(stdout.relative_to(root)), stderr=str(stderr.relative_to(root)))
    ledger = directory.parent / "tools.jsonl"
    emit(ledger, {**event, "event":"started"})
    start = time.monotonic()
    try:
        with stdout.open("wb") as out, stderr.open("wb") as err:
            result = subprocess.run(argv, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        code = result.returncode
    except OSError as exc:
        stderr.write_text(str(exc))
        code = 127
    emit(ledger, {**event, "event":"finished", "finished":now(),
                  "seconds":time.monotonic()-start, "exit_code":code})
    if output:
        import shutil
        shutil.copyfile(stdout, root/output)
    if code:
        print(stdout.read_text(errors="replace")[-1800:], file=sys.stderr)
        print(stderr.read_text(errors="replace")[-1800:], file=sys.stderr)
        raise SystemExit(code)
    return stdout

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--decision-id", help="ID of the model decision that initiated this command")
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if not command or Path(args.stage).name != args.stage or args.stage in {".", ".."}:
        parser.error("Supply a stage label and command after --")
    if args.decision_id:
        os.environ["REAL2SIM_DECISION_ID"] = args.decision_id
    print(run(args.run.resolve(), args.stage, command))
