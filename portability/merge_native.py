"""Reassemble the native inputs expected by compare.py from decrypted artifacts."""

import argparse
import json
from pathlib import Path

PLATFORMS = ("linux-x64", "linux-arm64", "macos-arm64", "windows-x64")
PART_FILES = {
    "prepare": (),
    "ingest": ("eol.json", "parse", "parse-crlf"),
    "edge-render": ("renders",),
    "worker": (),
}
RUN_ORDER = (
    "build", "cargo-build-contextual-py", "test", "test-e2e-example",
    "maturin-develop", "smoke", "smoke-compat", "render", "corpus", "retrieval-eval", "clippy",
)
RUN_POSITION = {name: position for position, name in enumerate(RUN_ORDER)}


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path, data):
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def assemble(artifacts, root):
    root.mkdir(parents=True, exist_ok=True)
    docker = artifacts / "portability-docker-x64"
    if docker.is_dir():
        docker.rename(root / docker.name)

    missing = []
    for platform in PLATFORMS:
        name = f"portability-{platform}"
        out = root / name / "out"
        rest = artifacts / name / "out"
        parts = {shard: artifacts / f"{name}-{shard}" / "out" for shard in PART_FILES}
        for shard, part in {"rest": rest, **parts}.items():
            if not part.is_dir():
                missing.append(f"{platform}/{shard}")

        out.parent.mkdir(exist_ok=True)
        if rest.is_dir():
            rest.rename(out)
        else:
            out.mkdir()
        stages = read_json(out / "stages.json", {})
        runs = {run["name"]: run for run in read_json(out / "tests.json", [])}
        for shard, part in parts.items():
            stages.update(read_json(part / "stages.json", {}))
            # The comparison previously reported the rest shard's Test record. The
            # other Test records are still present in the individual encrypted parts.
            runs.update((run["name"], run) for run in read_json(part / "tests.json", []) if run["name"] != "test")
            for filename in PART_FILES[shard]:
                path = part / filename
                if path.exists():
                    path.rename(out / filename)
        if stages:
            write_json(out / "stages.json", dict(sorted(stages.items())))
        if runs:
            order = sorted(runs, key=lambda name: RUN_POSITION.get(name, len(RUN_POSITION)))
            write_json(out / "tests.json", [runs[name] for name in order])
        # Report the parse runner's CPU and fonts alongside the inspected binaries.
        runner = read_json(parts["ingest"] / "meta.json", {})
        binaries = read_json(parts["worker"] / "meta.json", {})
        if runner:
            runner["binaries"] = binaries.get("binaries", {})
            if "rustc" in binaries:
                runner["rustc"] = binaries["rustc"]
        if runner or binaries:
            write_json(out / "meta.json", runner or binaries)

    if missing:
        print("Missing native artifact parts: " + ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    raise SystemExit(assemble(args.artifacts, args.root))
