"""Record one real Codex evidence review, with frozen inputs and provider-reported usage."""
import argparse
import re
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
from profile_tool import emit, now

def record(root, stage, instructions, facts, images, schema):
    root = Path(root).resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", stage):
        raise ValueError("Stage must be a single label")
    identifier = stage+"-"+uuid.uuid4().hex[:8]
    folder = root/"profile"/"calls"/identifier
    folder.mkdir(parents=True, mode=0o700)
    evidence = []
    for index, (label, path) in enumerate(images, 1):
        path=path.resolve()
        dest=folder/(f"{index:02d}-"+path.name)
        shutil.copyfile(path,dest)
        evidence.append(dict(label=label,source=str(path.relative_to(root)) if path.is_relative_to(root) else str(path),file=dest.name,
                             sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    prompt=instructions+"\n\nTask and evidence available when deciding:\n"+json.dumps(facts,ensure_ascii=False,indent=2)
    prompt+="\n\nAttached images, in order:\n"+json.dumps([e["label"] for e in evidence],ensure_ascii=False)
    (folder/"prompt.txt").write_text(prompt)
    (folder/"schema.json").write_text(json.dumps(schema,indent=2))
    model=os.environ.get("FRUITS_CODEX_MODEL","gpt-6-astra")
    args=["codex","--no-daemon","-a","never","exec","--ignore-user-config","--ignore-rules","--skip-git-repo-check","--ephemeral",
          "-m",model,"--sandbox","read-only","-c",'web_search="disabled"',"-c","project_doc_max_bytes=0",
          "--output-schema",str(folder/"schema.json"),"--json","--color","never"]
    for name in ("shell_tool","unified_exec","multi_agent","plugins","apps"):
        args.extend(["--disable",name])
    for e in evidence:
        args+=["--image",str(folder/e["file"])]
    args.append("-")
    manifest=dict(id=identifier, stage=stage, actor="codex", model=model, argv=args, prompt="prompt.txt",
                  schema="schema.json", facts=facts, images=evidence, started=now(),run=root.name)
    (folder/"input.json").write_text(json.dumps(manifest,indent=2))
    ledger=root/"profile"/"decisions.jsonl"
    emit(ledger,dict(id=identifier,event="started",stage=stage,time=manifest["started"]))
    start=time.monotonic()
    events=[];messages=[];usage=None; thread=None
    with (folder/"stderr.log").open("w") as err:
        proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,cwd=folder)
        proc.stdin.write(prompt);proc.stdin.close()
        for line in proc.stdout:
            if not line.strip():
                continue
            try:
                event=json.loads(line)
            except json.JSONDecodeError:
                events.append(dict(elapsed_s=round(time.monotonic()-start,4),event={"type":"unparsed_stdout"}))
                continue
            typ=event.get("type")
            if typ=="thread.started":
                thread=event.get("thread_id")
            if typ=="turn.completed":
                usage=event.get("usage")
            if typ=="item.completed" and event.get("item",{}).get("type")=="agent_message":
                messages.append(event["item"]["text"])
            if typ in ("thread.started","turn.started","turn.completed","turn.failed","error") or (typ=="item.completed" and event.get("item",{}).get("type")=="agent_message"):
                events.append(dict(elapsed_s=round(time.monotonic()-start,4),event=event))
        code=proc.wait()
    seconds=round(time.monotonic()-start,4)
    output=None
    if messages:
        try: output=json.loads(messages[-1])
        except ValueError: pass
    row=dict(id=identifier, event="finished", stage=stage,actor="codex", model=model,
             thread_id=thread,seconds=seconds,started=manifest["started"],finished=now(),exit_code=code,
             usage=usage,answer=output, inputs=str(folder.relative_to(root))+"/input.json",
             prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    (folder/"events.json").write_text(json.dumps(events,indent=2))
    (folder/"result.json").write_text(json.dumps(row,indent=2))
    emit(ledger,row)
    if code or usage is None or output is None:
        raise RuntimeError("Codex call failed: "+identifier+" "+str(events[-1:])[:500])
    return row

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True,
                        help="JSON object with stage, instructions, facts, images [{label,path}] and schema")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    images = [(item["label"], args.run/item["path"]) for item in request.get("images", [])]
    print(json.dumps(record(args.run, request["stage"], request["instructions"],
                            request["facts"], images, request["schema"]), ensure_ascii=False))
