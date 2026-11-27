"""Facts about the runner that explain differences between platforms; merged into meta.json.

`--binary PATH` (repeatable) adds what the built program needs from the system: the highest
GLIBC / GLIBCXX symbol versions and the shared libraries on Linux, the linked libraries on
macOS, and the imported DLLs on Windows (read from the PE import table; each checked for a
copy in System32). Prints one short summary; the full facts go to meta.json.
"""

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys

FONT_DIRS = [
    "/usr/share/fonts", "/usr/local/share/fonts", "/Library/Fonts", "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental", "C:\\Windows\\Fonts",
]
FAMILIES = ["arial", "helvetica", "times", "liberation", "dejavu", "noto", "courier", "symbol"]
X86_FLAGS = {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "avx512_bf16", "fma", "f16c"}
ARM_FLAGS = {"asimd", "asimddp", "i8mm", "sve", "sve2", "bf16", "fphp", "asimdhp"}


def run(command, timeout=60):
    try:
        out = subprocess.run(command, capture_output=True, timeout=timeout)
        return out.stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_facts():
    facts = {"logical_cpus": os.cpu_count(), "machine": platform.machine()}
    system = platform.system()
    if system == "Linux" and os.path.exists("/proc/cpuinfo"):
        text = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
        model = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
        facts["model"] = model.group(1).strip() if model else None
        part = re.search(r"^CPU part\s*:\s*(\S+)$", text, re.M)
        impl = re.search(r"^CPU implementer\s*:\s*(\S+)$", text, re.M)
        if part and impl:
            facts["arm_part"] = impl.group(1) + "/" + part.group(1)
        flags = re.search(r"^(flags|Features)\s*:\s*(.+)$", text, re.M)
        if flags:
            present = set(flags.group(2).split())
            facts["isa"] = sorted(present & (X86_FLAGS | ARM_FLAGS))
        mem = re.search(r"^MemTotal:\s*(\d+)", open("/proc/meminfo").read(), re.M)
        facts["memory_mib"] = int(mem.group(1)) // 1024 if mem else None
        facts["libc"] = " ".join(platform.libc_ver())
    elif system == "Darwin":
        facts["model"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        memory = run(["sysctl", "-n", "hw.memsize"])
        facts["memory_mib"] = int(memory) // 1048576 if memory.isdigit() else None
        isa = []
        for feature in ["FEAT_DotProd", "FEAT_I8MM", "FEAT_BF16", "FEAT_FP16", "FEAT_SME"]:
            if run(["sysctl", "-n", "hw.optional.arm." + feature]) == "1":
                isa.append(feature)
        facts["isa"] = isa
        facts["macos"] = platform.mac_ver()[0]
    elif system == "Windows":
        facts["model"] = run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            facts["memory_mib"] = status.total // 1048576
        facts["windows"] = platform.version()
    return facts


def font_facts():
    total, families = 0, {name: 0 for name in FAMILIES}
    dirs = {}
    for folder in FONT_DIRS:
        if not os.path.isdir(folder):
            continue
        count = 0
        for root, _, names in os.walk(folder):
            for name in names:
                if name.lower().endswith((".ttf", ".otf", ".ttc")):
                    count += 1
                    for family in FAMILIES:
                        if family in name.lower():
                            families[family] += 1
        dirs[folder] = count
        total += count
    return {"font_files": total, "font_dirs": dirs, "families": {k: v for k, v in families.items() if v}}


def git_facts():
    return {
        "system_autocrlf": run(["git", "config", "--system", "--get", "core.autocrlf"]) or "unset",
        "global_autocrlf": run(["git", "config", "--global", "--get", "core.autocrlf"]) or "unset",
        "git": run(["git", "--version"]),
    }


def pe_imports(path):
    with open(path, "rb") as handle:
        data = handle.read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        return []
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    magic = struct.unpack_from("<H", data, optional)[0]
    directories = optional + (112 if magic == 0x20B else 96)
    import_rva = struct.unpack_from("<I", data, directories + 8)[0]
    table = optional + optional_size
    spans = []
    for i in range(sections):
        base = table + 40 * i
        vsize, vaddr, rawsize, rawptr = struct.unpack_from("<IIII", data, base + 8)
        spans.append((vaddr, max(vsize, rawsize), rawptr))

    def offset(rva):
        for vaddr, size, rawptr in spans:
            if vaddr <= rva < vaddr + size:
                return rva - vaddr + rawptr
        return None

    names = []
    at = offset(import_rva) if import_rva else None
    while at is not None and at + 20 <= len(data):
        name_rva = struct.unpack_from("<I", data, at + 12)[0]
        if name_rva == 0:
            break
        start = offset(name_rva)
        if start is None:
            break
        end = data.index(b"\0", start)
        names.append(data[start:end].decode("ascii", "replace"))
        at += 20
    return names


def binary_facts(path):
    facts = {"path_name": os.path.basename(path), "bytes": os.path.getsize(path)}
    system = platform.system()
    if system == "Linux":
        symbols = run(["objdump", "-T", path], timeout=300)
        for prefix in ("GLIBC", "GLIBCXX", "CXXABI"):
            found = re.findall(r"\b" + prefix + r"_([0-9.]+)\b", symbols)
            if found:
                facts["max_" + prefix.lower()] = max(found, key=lambda v: tuple(int(x) for x in v.split(".")))
        facts["needed"] = sorted(set(re.findall(r"NEEDED\s+(\S+)", run(["objdump", "-p", path], timeout=300))))
    elif system == "Darwin":
        lines = run(["otool", "-L", path]).splitlines()[1:]
        facts["linked"] = sorted({line.strip().split(" (")[0] for line in lines if line.strip()})
    elif system == "Windows":
        dlls = pe_imports(path)
        system32 = os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32")
        facts["imports"] = sorted(dlls, key=str.lower)
        facts["missing_from_system32"] = sorted(
            d for d in dlls
            if not os.path.exists(os.path.join(system32, d))
            and not d.lower().startswith(("api-ms-win-", "ext-ms-"))
            and not os.path.exists(os.path.join(os.path.dirname(path), d))
        )
    return facts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--binary", action="append", default=[])
    args = parser.parse_args()
    meta = {}
    if os.path.exists(args.meta):
        with open(args.meta, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
    meta["platform"] = args.platform
    meta["os"] = {"system": platform.system(), "release": platform.release(), "platform": platform.platform()}
    meta["python"] = sys.version.split()[0]
    meta["cpu"] = cpu_facts()
    meta["fonts"] = font_facts()
    meta["git"] = git_facts()
    if shutil.which("rustc"):
        meta["rustc"] = run(["rustc", "--version"])
    binaries = meta.setdefault("binaries", {})
    for path in args.binary:
        if os.path.exists(path):
            binaries[os.path.basename(path)] = binary_facts(path)
    os.makedirs(os.path.dirname(os.path.abspath(args.meta)), exist_ok=True)
    with open(args.meta, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1, sort_keys=True)
    cpu = meta["cpu"]
    line = (f"{args.platform}: {meta['os']['platform']}; CPU {cpu.get('model') or cpu.get('arm_part') or '?'} "
            f"({cpu.get('logical_cpus')} threads, {cpu.get('memory_mib')} MiB; ISA {' '.join(cpu.get('isa') or []) or '-'}); "
            f"fonts {meta['fonts']['font_files']} files; git autocrlf system={meta['git']['system_autocrlf']}")
    for name, facts in binaries.items():
        extra = []
        for key in ("max_glibc", "max_glibcxx"):
            if key in facts:
                extra.append(f"{key} {facts[key]}")
        if facts.get("missing_from_system32"):
            extra.append("DLLs not in System32: " + " ".join(facts["missing_from_system32"]))
        if facts.get("imports"):
            extra.append(f"{len(facts['imports'])} DLL imports")
        line += f"; {name} {facts['bytes'] // 1048576} MiB" + (" (" + ", ".join(extra) + ")" if extra else "")
    print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(line + "\n\n")


if __name__ == "__main__":
    main()
