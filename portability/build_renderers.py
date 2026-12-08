"""Builds wordcraft-cli and deckcraft-cli from source, as build.yml does, on any OS.

Same pinned commits and the same changes (zip 9 with scripts/patch_renderers_zip9.py, zip and
rustix moved with `cargo update --precise`), without GNU sed/stat or `strip` on Windows. A
renderer already in --dest (a cache hit) is not rebuilt. Prints versions and sizes only.
"""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys

SPECS = [
    ("wordcraft", "wordcraft-cli", "079f478bd85df7bcc567e3bafa7d7219096f9c3c"),
    ("deckcraft", "deckcraft-cli", "7cc73ab1895ed2e30c8afbcada20c70b9ea0a440"),
]
EXE = ".exe" if platform.system() == "Windows" else ""


def git(*args):
    subprocess.run(["git", *args], check=True)


def lock_versions(lock_text, crate):
    return re.findall(r'^name = "' + re.escape(crate) + r'"\nversion = "([^"]+)"', lock_text, re.M)


def build(name, package, commit, dest, work, patch):
    target_bin = os.path.join(dest, package + EXE)
    if os.path.exists(target_bin):
        return f"{package}: {os.path.getsize(target_bin) // 1048576} MiB (cached build)"
    src = os.path.join(work, "src-" + name)
    if not os.path.isdir(os.path.join(src, ".git")):
        git("init", "--quiet", src)
    git("-C", src, "fetch", "--quiet", "--depth", "1", f"https://github.com/storytold/{name}.git", commit)
    git("-C", src, "checkout", "--quiet", "--force", "FETCH_HEAD")
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, check=True)
    if head.stdout.decode().strip() != commit:
        raise SystemExit(f"{name}: checked out the wrong commit")
    manifest = os.path.join(src, "Cargo.toml")
    with open(manifest, "r", encoding="utf-8") as handle:
        text = handle.read()
    text, count = re.subn(r'^zip = \{ version = "3",', 'zip = { version = "9",', text, flags=re.M)
    if count != 1 and not re.search(r'^zip = \{ version = "9",', text, re.M):
        raise SystemExit(f"{name}: the zip dependency line changed upstream")
    with open(manifest, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    if count == 1:
        subprocess.run([sys.executable, patch, name, src], check=True)
    lock_path = os.path.join(src, "Cargo.lock")
    with open(lock_path, "r", encoding="utf-8") as handle:
        lock = handle.read()
    for old in [v for v in lock_versions(lock, "zip") if v.startswith("3.")]:
        subprocess.run(["cargo", "update", "--quiet", "--manifest-path", manifest, "-p", f"zip@{old}",
                        "--precise", "9.1.0"], check=True)
    with open(lock_path, "r", encoding="utf-8") as handle:
        lock = handle.read()
    if any(int(v.split(".")[0]) < 9 for v in lock_versions(lock, "zip")):
        raise SystemExit(f"an old zip version is still in {name}")
    if "1.1.5" in lock_versions(lock, "rustix"):
        subprocess.run(["cargo", "update", "--quiet", "--manifest-path", manifest, "-p", "rustix@1.1.5",
                        "--precise", "1.1.6"], check=True)
    # RUSTSEC-2026-0650 (serde_json before 1.0.157); same dependencies, patch release.
    if any(tuple(int(x) for x in v.split(".")) < (1, 0, 157) for v in lock_versions(lock, "serde_json")):
        subprocess.run(["cargo", "update", "--quiet", "--manifest-path", manifest, "-p", "serde_json",
                        "--precise", "1.0.157"], check=True)
        with open(lock_path, "r", encoding="utf-8") as handle:
            lock = handle.read()
    versions = f"zip {','.join(lock_versions(lock, 'zip'))}; rustix {','.join(lock_versions(lock, 'rustix')) or '-'}"
    target_dir = os.path.join(work, "target-" + name)
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", package, "--manifest-path", manifest,
                    "--target-dir", target_dir], check=True)
    built = os.path.join(target_dir, "release", package + EXE)
    os.makedirs(dest, exist_ok=True)
    shutil.copy2(built, target_bin)
    if not EXE and shutil.which("strip"):
        subprocess.run(["strip", target_bin], check=False)
    return f"{package}: {os.path.getsize(target_bin) // 1048576} MiB ({versions})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--patch", required=True, help="scripts/patch_renderers_zip9.py of the source")
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)
    failures = 0
    for name, package, commit in SPECS:
        try:
            print(build(name, package, commit, os.path.abspath(args.dest), os.path.abspath(args.work),
                        os.path.abspath(args.patch)), flush=True)
        except (subprocess.CalledProcessError, SystemExit, OSError) as error:
            failures += 1
            print(f"{package}: build failed ({type(error).__name__}: {str(error)[:200]})", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
