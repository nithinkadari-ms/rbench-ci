"""Start a job-local PostgreSQL 17 with pgvector for the P9 replay (replay.yml).

Linux: the pgvector/pgvector:0.8.0-pg17 container, as build.yml. Windows: a new cluster of the
runner's PostgreSQL with pgvector 0.8.0 built from source, as _portability-native.yml. The login
`contextual` is a superuser (TD10 creates roles; storage.py creates its databases). The test URL
goes to GITHUB_ENV as CONTEXTUAL_TEST_POSTGRES_URL. The password is a fixed test value.
"""

import os
from pathlib import Path
import subprocess
import time

WORK = Path(os.environ["RUNNER_TEMP"]) / "p9-postgres"
PORT = "55432"
IMAGE = "pgvector/pgvector:0.8.0-pg17"
CONTAINER = "p9-postgres"
URL = f"postgres://contextual:contextual@localhost:{PORT}/contextual_test"


def run(*args, cwd=None, log=None):
    """Runs a command; with `log`, its output goes there instead of the console."""
    if log is None:
        return subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)
    with open(log, "ab") as out:
        return subprocess.run([str(arg) for arg in args], cwd=cwd, check=True, stdout=out,
                              stderr=subprocess.STDOUT)


def ready(command):
    for _ in range(90):
        result = subprocess.run([str(arg) for arg in command], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, check=False)
        if result.returncode == 0:
            return
        time.sleep(2)
    raise RuntimeError("PostgreSQL did not start")


def linux():
    run("docker", "run", "-d", "--name", CONTAINER, "-p", f"127.0.0.1:{PORT}:5432",
        "-e", "POSTGRES_USER=contextual", "-e", "POSTGRES_PASSWORD=contextual",
        "-e", "POSTGRES_DB=contextual_test", IMAGE, log=WORK / "docker.log")
    ready(["docker", "exec", CONTAINER, "pg_isready", "-h", "127.0.0.1", "-U", "contextual",
           "-d", "contextual_test"])


def windows():
    pgroot = Path(os.environ.get("PGROOT", r"C:\Program Files\PostgreSQL\17"))
    if not (pgroot / "bin/pg_config.exe").exists():
        run("choco", "install", "postgresql17", "--no-progress", "-y", "--params",
            "/Password:root", log=WORK / "choco.log")
        pgroot = Path(r"C:\Program Files\PostgreSQL\17")
    vswhere = (Path(os.environ["ProgramFiles(x86)"])
               / "Microsoft Visual Studio/Installer/vswhere.exe")
    vs = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath"], text=True).strip()
    assert vs, "MSVC build tools are required for pgvector"
    extension = WORK / "pgvector"
    run("git", "clone", "--quiet", "--depth", "1", "--branch", "v0.8.0",
        "https://github.com/pgvector/pgvector.git", extension)
    script = WORK / "build-pgvector.cmd"
    script.write_text(
        f'@call "{Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"}" > nul || exit /b 1\n'
        f'@set "PGROOT={pgroot}"\n'
        "@nmake /NOLOGO /F Makefile.win || exit /b 1\n"
        "@nmake /NOLOGO /F Makefile.win install || exit /b 1\n",
        encoding="ascii",
    )
    run("cmd.exe", "/d", "/c", script, cwd=extension, log=WORK / "pgvector.log")
    bin_dir = pgroot / "bin"
    data = WORK / "data"
    password_file = WORK / "fixture-password"
    password_file.write_text("contextual\n", encoding="ascii")
    run(bin_dir / "initdb.exe", "--username=contextual", "--encoding=UTF8", "--locale=C",
        "--auth-host=scram-sha-256", "--auth-local=trust", f"--pwfile={password_file}",
        "-D", data, log=WORK / "initdb.log")
    password_file.unlink()
    with (data / "postgresql.conf").open("a", encoding="ascii") as conf:
        conf.write(f"\nlisten_addresses = 'localhost'\nport = {PORT}\n")
    run(bin_dir / "pg_ctl.exe", "-D", data, "-l", WORK / "postgres.log", "-w", "start",
        log=WORK / "pg_ctl.log")
    admin = URL.replace("/contextual_test", "/postgres")
    run(bin_dir / "psql.exe", admin, "-q", "-v", "ON_ERROR_STOP=1", "-c",
        "CREATE DATABASE contextual_test ENCODING 'UTF8' TEMPLATE template0")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    (windows if os.name == "nt" else linux)()
    with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as env:
        env.write(f"CONTEXTUAL_TEST_POSTGRES_URL={URL}\n")
    print(f"PostgreSQL 17 with pgvector on port {PORT}")


if __name__ == "__main__":
    main()
