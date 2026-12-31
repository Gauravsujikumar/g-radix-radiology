"""Stage 1 environment verification script for CLEAR_HOSPITAL_AI.

Checks Python version, core installed packages, disk space, GPU via nvidia-smi,
and Node.js availability. Writes a JSON summary to documentation/.
"""
from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "huggingface-hub",
    "ftfy",
    "regex",
    "h5py",
    "numpy",
    "pandas",
    "pillow",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "seaborn",
    "tqdm",
    "fastapi",
    "uvicorn",
    "pydantic",
    "python-multipart",
    "reportlab",
    "pypdf",
    "jupyterlab",
]


def get_command_output(cmd: list[str]) -> str:
    try:
        exe = shutil.which(cmd[0])
        if exe is None:
            return "UNAVAILABLE: executable not found on PATH"
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=10)
        return (res.stdout or res.stderr).strip()
    except Exception as exc:
        return f"UNAVAILABLE: {exc}"


def check_packages() -> dict[str, str]:
    statuses: dict[str, str] = {}
    for pkg in REQUIRED_PACKAGES:
        try:
            statuses[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            statuses[pkg] = "MISSING"
    return statuses


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    disk = shutil.disk_usage(project_root)

    report = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "node_version": get_command_output(["node", "--version"]),
        "npm_version": get_command_output(["npm", "--version"]),
        "gpu_nvidia_smi": get_command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        ),
        "packages": check_packages(),
    }

    out_path = project_root / "documentation" / "environment_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    missing = [k for k, v in report["packages"].items() if v == "MISSING"]
    installed = [k for k, v in report["packages"].items() if v != "MISSING"]

    print("=== CLEAR_HOSPITAL_AI Stage 1 Environment Check ===")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"OS           : {report['platform']}")
    print(f"GPU          : {report['gpu_nvidia_smi']}")
    print(f"Disk Free    : {report['disk_free_gb']} GB / {report['disk_total_gb']} GB")
    print(f"Node / npm   : {report['node_version']} / {report['npm_version']}")
    print(f"Installed ({len(installed)}/{len(REQUIRED_PACKAGES)}): {', '.join(installed)}")
    print(f"Missing   ({len(missing)}/{len(REQUIRED_PACKAGES)}): {', '.join(missing)}")
    print(f"Saved report : {out_path}")


if __name__ == "__main__":
    main()
