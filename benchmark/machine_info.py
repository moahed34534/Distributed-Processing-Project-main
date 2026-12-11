"""machine_info.py - the machine and software used for the experiments (Member 7).

Report section 4 (Experimental setup) needs: CPU model, logical and physical
cores, total RAM, OS, Python version and the versions of the libraries in
requirements.txt. This module collects them.

Run from the project root:
    python -m benchmark.machine_info            # readable text
    python -m benchmark.machine_info --json     # JSON (to keep next to results)

Use from other code:
    from benchmark.machine_info import get_machine_info
    info = get_machine_info()                   # a plain dict, easy to save with the results
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"

# Used only when requirements.txt cannot be found or read.
DEFAULT_LIBRARIES = ("numpy", "dask", "distributed", "psutil",
                     "matplotlib", "pandas", "scikit-learn", "pytest")

# Name used in requirements.txt -> name used for the version lookup, when they differ.
_DIST_ALIASES = {"sklearn": "scikit-learn"}


def requirement_names(path: Path | str = REQUIREMENTS) -> list[str]:
    """Package names from requirements.txt, without versions or extras.

    'dask[distributed]>=2024.1' gives 'dask' and 'distributed' (the extra is a
    package of its own and its version matters for the Dask results).
    Comments and option lines (such as '-r other.txt') are skipped. If the file
    cannot be read, or lists nothing, the default library list is returned.
    """
    names: list[str] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return list(DEFAULT_LIBRARIES)
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[([^\]]*)\])?", line)
        if not match:
            continue
        extras = [x.strip() for x in (match.group(2) or "").split(",")]
        for name in [match.group(1)] + extras:
            if name and name not in names:
                names.append(name)
    return names or list(DEFAULT_LIBRARIES)


def library_versions(names: list[str] | None = None) -> dict[str, str]:
    """{package: installed version or 'not installed'}."""
    versions = {}
    for name in names if names is not None else requirement_names():
        dist = _DIST_ALIASES.get(name, name)
        try:
            versions[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def cpu_model() -> str:
    """Readable CPU name. platform.processor() is cryptic on Windows, so ask the OS first."""
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip()
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass                                   # fall through to the generic answer
    return platform.processor() or platform.machine() or "unknown"


def get_machine_info() -> dict:
    """Everything the report needs about the machine, as a JSON-friendly dict."""
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
        logical = psutil.cpu_count(logical=True)
        ram_gb = round(psutil.virtual_memory().total / 1024 ** 3, 2)
    except Exception:                          # psutil missing: still report what we can
        physical, logical, ram_gb = None, os.cpu_count(), None
    return {
        "cpu_model": cpu_model(),
        "logical_cores": logical,
        "physical_cores": physical,
        "total_ram_gb": ram_gb,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "libraries": library_versions(),
    }


def format_machine_info(info: dict | None = None) -> str:
    """The dict as aligned text lines, ready to paste into the report."""
    info = info if info is not None else get_machine_info()
    rows = [
        ("CPU model", info.get("cpu_model")),
        ("Logical cores", info.get("logical_cores")),
        ("Physical cores", info.get("physical_cores")),
        ("Total RAM (GB)", info.get("total_ram_gb")),
        ("OS", info.get("os")),
        ("Architecture", info.get("architecture")),
        ("Python", f"{info.get('python_version')} ({info.get('python_implementation')})"),
    ]
    lines = [f"{label:<16} {value}" for label, value in rows]
    libraries = info.get("libraries") or {}
    if libraries:
        lines.append("Libraries:")
        lines += [f"  {name:<14} {version}" for name, version in libraries.items()]
    return "\n".join(lines)


def print_machine_info() -> None:
    """Print the readable text version."""
    print(format_machine_info())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the machine used for the experiments.")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    info = get_machine_info()
    print(json.dumps(info, indent=2) if args.json else format_machine_info(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())