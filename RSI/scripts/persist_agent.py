"""JuiceFS-commanded debug agent for the persistent pod.

The pod stays alive (code-server foreground); this background agent polls a
command file on JuiceFS.  Drop a JSON command into
runs/persist_agent/command.json and the agent runs it, streaming output to
runs/persist_agent/<ts>_out.log.  One command at a time; status file mirrors
the last state.  This gives sub-minute iteration on the 8 persistent GPUs
without requeueing training jobs.
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")
CMD_DIR = ROOT / "runs/persist_agent"
CMD_FILE = CMD_DIR / "command.json"
STATUS = CMD_DIR / "status.json"
LOG = CMD_DIR / "agent.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def main() -> None:
    CMD_DIR.mkdir(parents=True, exist_ok=True)
    log("agent started")
    # resume any in-flight command from a previous (killed) pod attempt
    _inflight = CMD_DIR / "inflight.json"
    if _inflight.is_file():
        try:
            _prev = json.loads(_inflight.read_text())
            log(f"resuming in-flight command: {_prev.get('name', '')}")
            _inflight.rename(CMD_DIR / f"resume_{time.strftime('%H%M%S')}.json")
            _inflight.with_suffix(".json.requeued").write_text(json.dumps(_prev))
            # re-drop as the next command (agent will pick it up below)
            import shutil as _sh
            _sh.copy(_inflight.with_suffix(".json.requeued"), CMD_FILE)
            _inflight.with_suffix(".json.requeued").unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001
            log(f"inflight resume failed: {e!r}")
            _inflight.unlink(missing_ok=True)
    while True:
        try:
            if CMD_FILE.is_file():
                cmd = json.loads(CMD_FILE.read_text())
                CMD_FILE.unlink()  # consume
                # durability: record the in-flight command so a pod restart
                # (preemption/eviction kills background processes) re-runs it —
                # commands must be idempotent (deps installs, trainings with
                # resume, diagnostics are all safe to re-execute).
                (CMD_DIR / "inflight.json").write_text(json.dumps(cmd))
                ts = time.strftime("%H%M%S")
                out = CMD_DIR / f"{ts}_{cmd.get('name', 'run')}.log"
                STATUS.write_text(json.dumps({"state": "running", "name": cmd.get("name", ""), "ts": ts}))
                log(f"exec {cmd.get('name','run')}: {cmd.get('cmd','')[:120]}")
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT / "src") + ":" + env.get("PYTHONPATH", "")
                env["RSI_WEBSHOP_FULL_ALLOW"] = "1"
                env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "***********-***-*******-******")
                with out.open("w") as f:
                    rc = subprocess.call(cmd["cmd"], shell=True, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env, timeout=cmd.get("timeout", 36000))
                STATUS.write_text(json.dumps({"state": "done", "name": cmd.get("name", ""), "rc": rc, "log": str(out), "ts": ts}))
                log(f"done rc={rc} -> {out.name}")
        except Exception as e:  # noqa: BLE001
            log(f"error: {e!r}")
            try:
                STATUS.write_text(json.dumps({"state": "error", "err": repr(e)}))
            except Exception:  # noqa: BLE001
                pass
        time.sleep(10)


if __name__ == "__main__":
    main()
