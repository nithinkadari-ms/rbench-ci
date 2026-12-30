"""Run one part of the P9 replay (replay.yml) on a GitHub-hosted runner.

usage: python p9_replay.py <part>
       part: reads | large | benchmark-sql | analyze | backing | storage | end-to-end

The source checkout (`$GITHUB_WORKSPACE/source`, full history) is the candidate. Checkpoint 4
(b21228a) and, for the storage part, the frozen C5 build (7075c57) are added as worktrees and
built with the same CARGO_TARGET_DIR; the tools all come from the candidate's eval/replay and
read the same inputs for both sides. Every command's output goes to a log in
`$RUNNER_TEMP/p9-results/logs`, which the workflow encrypts with the goldens and observations;
the console gets one status line per command and the tools' own count lines. The exit status is
1 when any command failed (independent commands still run).
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

PYTHON = sys.executable
WORKSPACE = Path(os.environ["GITHUB_WORKSPACE"])
SOURCE = WORKSPACE / "source"
REPLAY = SOURCE / "eval/replay"
TARGET = Path(os.environ["CARGO_TARGET_DIR"])
WORK = Path(os.environ["RUNNER_TEMP"]) / "p9-work"
OUT = Path(os.environ["RUNNER_TEMP"]) / "p9-results"
LOGS = OUT / "logs"
EXE = ".exe" if os.name == "nt" else ""
# Before each build of a checkout into the shared CARGO_TARGET_DIR (see build_tree).
sys.path.insert(0, str(REPLAY))
from harness import build_tree  # noqa: E402
CHECKPOINT = "b21228ab889fc339c644677e5551a3b3a519f69a"
INTERIM = "7075c577556544d7ad678e7f444d9cbd67745b71"
# Lines of the tools' output that carry counts and statuses only.
SUMMARY = re.compile(
    r"^(parity: |SQL parity: |ok: |FAIL: |passed |FAILED |schema 1[02] storage|"
    r"end-to-end checks failed|test result: |test an_old_writer_cannot_return \.\.\. )"
)


class Failed(Exception):
    pass


FAILURES = []
STEP = [0]


def run(name, *args, cwd=SOURCE, env=None, required=True):
    """Runs one command with its output in its own log; prints its status and count lines."""
    STEP[0] += 1
    log = LOGS / f"{STEP[0]:02d}-{name}.log"
    started = time.monotonic()
    with log.open("wb") as out:
        out.write(("$ " + " ".join(map(str, args)) + "\n").encode("utf-8"))
        out.flush()
        status = subprocess.call([str(arg) for arg in args], cwd=cwd, env=env,
                                 stdout=out, stderr=subprocess.STDOUT)
    text = log.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if SUMMARY.match(line):
            print(f"  {line[:300]}")
    seconds = round(time.monotonic() - started)
    print(f"{name}: {'passed' if status == 0 else 'FAILED'} (exit {status}) in {seconds} s",
          flush=True)
    if status != 0:
        FAILURES.append(name)
        if required:
            raise Failed(name)
    return status


def worktree(label, revision):
    path = WORK / label
    if not path.exists():
        run(f"worktree-{label}", "git", "worktree", "add", "--detach", path, revision)
        run(f"fetch-{label}", "cargo", "fetch", "--locked", cwd=path)
    return path


def example(repo, crate, fixture, name):
    """Builds `fixture` as example `name` of `crate` in `repo` (its own lockfile and API) and
    returns a copy of the binary."""
    path = repo / "crates" / crate / "examples" / f"{name}.rs"
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as file:
        file.write(fixture.read_bytes())
    try:
        build_tree(repo)
        run(f"build-{name}-{repo.name}", "cargo", "build", "--locked", "-p", crate, "--example",
            name, cwd=repo)
    finally:
        path.unlink()
    binary = WORK / f"{repo.name}-{name}{EXE}"
    shutil.copy2(TARGET / "debug" / "examples" / f"{name}{EXE}", binary)
    return binary


def bindings(repo):
    """The worker binary and the Python module of `repo`, and the environment that imports it."""
    work = WORK / f"{repo.name}-python"
    if work.exists():
        shutil.rmtree(work)
    wheels = work / "wheels"
    build_tree(repo)
    run(f"build-worker-{repo.name}", "cargo", "build", "--locked", "-p", "contextual-worker",
        "--bin", "contextual-worker", cwd=repo)
    work.mkdir(parents=True)
    worker = work / f"contextual-worker{EXE}"
    shutil.copy2(TARGET / "debug" / worker.name, worker)
    run(f"build-module-{repo.name}", PYTHON, "-m", "maturin", "build", "--locked", "--profile",
        "dev", "--interpreter", PYTHON, "--manifest-path", "crates/contextual-py/Cargo.toml",
        "--out", wheels, cwd=repo)
    wheel, = wheels.glob("*.whl")
    run(f"install-module-{repo.name}", PYTHON, "-m", "pip", "install", "--quiet", "--no-deps",
        "--target", work / "module", wheel)
    return worker, dict(os.environ, PYTHONPATH=str(work / "module"))


def reads(part, old):
    golden = OUT / f"{part}-golden.json"
    actual = OUT / f"{part}-candidate.json"
    for repo, output, side in [(old, golden, "checkpoint-4"), (SOURCE, actual, "candidate")]:
        worker, env = bindings(repo)
        run(f"{part}-{side}", PYTHON, REPLAY / "read_replay.py", part, output,
            "--worker", worker, env=env)
    run(f"{part}-compare", PYTHON, REPLAY / "read_replay.py", "compare", actual,
        "--golden", golden)


def analyze(old):
    run("analyze-replay", PYTHON, REPLAY / "sql_replay.py", "--old", old, "--new", SOURCE,
        "--out", OUT)


def backing(old):
    fixture = REPLAY / "backing_probe/src/main.rs"
    before = example(old, "contextual-worker", fixture, "p9_backing_probe")
    after = example(SOURCE, "contextual-worker", fixture, "p9_backing_probe")
    run("backing-replay", PYTHON, REPLAY / "backing_probe/replay.py", "--old", before,
        "--new", after, "--work", WORK / "backing-files", "--golden",
        OUT / "backing-golden.json")


def storage(old):
    interim = worktree("interim", INTERIM)
    seeded = []
    for repo, schema in [(old, 10), (interim, 12)]:
        worker, env = bindings(repo)
        if run(f"storage-seed-{schema}", PYTHON, REPLAY / "storage.py", "seed", "--schema",
               schema, "--worker", worker, "--work", WORK / f"schema-{schema}", env=env,
               required=False) == 0:
            seeded.append(schema)
    probes = WORK / "probes"
    # D2 TD10 with both real old writers, required (P3 review S3).
    run("td10-store-probe", PYTHON, REPLAY / "store_probe/run.py", "--old", old,
        "--interim", interim, "--probe-dir", probes,
        env=dict(os.environ, CONTEXTUAL_REQUIRE_STORE_PROBE="1"), required=False)
    check = example(SOURCE, "contextual-worker", REPLAY / "storage_check.rs", "p9_storage_check")
    worker, env = bindings(SOURCE)
    for schema in seeded:
        run(f"storage-verify-{schema}", PYTHON, REPLAY / "storage.py", "verify", "--schema",
            schema, "--worker", worker, "--work", WORK / f"schema-{schema}", "--probe-dir",
            probes, "--check", check, env=env, required=False)


def end_to_end():
    worker, env = bindings(SOURCE)
    run("end-to-end", PYTHON, REPLAY / "end_to_end.py", "--worker", worker, env=env)


def raw(part, base):
    """Every call's whole result on `base` and on the candidate, compared byte for byte. The
    tools are the candidate's for both sides."""
    sides = [(worktree("base", base), OUT / f"{part}-raw-base.json", "base"),
             (SOURCE, OUT / f"{part}-raw-candidate.json", "candidate")]
    for repo, output, side in sides:
        worker, env = bindings(repo)
        if part == "end-to-end":
            command = [REPLAY / "end_to_end.py"]
        else:
            command = [REPLAY / "read_replay.py", part, OUT / f"{part}-{side}.json"]
        run(f"{part}-{side}", PYTHON, *command, "--worker", worker, "--raw", output, env=env)
    run(f"{part}-raw-compare", PYTHON, REPLAY / "read_replay.py", "compare", sides[1][1],
        "--golden", sides[0][1])


def main():
    part = sys.argv[1] if len(sys.argv) == 2 else ""
    parts = ("reads", "large", "benchmark-sql", "analyze", "backing", "storage", "end-to-end")
    if part not in parts:
        raise SystemExit(f"usage: p9_replay.py {'|'.join(parts)}")
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    try:
        run("fetch-candidate", "cargo", "fetch", "--locked")
        if os.environ.get("RAW_BASE"):
            raw(part, os.environ["RAW_BASE"])
        elif part == "end-to-end":
            end_to_end()
        else:
            old = worktree("checkpoint-4", CHECKPOINT)
            if part == "analyze":
                analyze(old)
            elif part == "backing":
                backing(old)
            elif part == "storage":
                storage(old)
            else:
                reads(part, old)
    except Failed:
        pass
    print(f"{part}: {len(FAILURES)} failed step(s)" + (f": {', '.join(FAILURES)}" if FAILURES
                                                         else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
