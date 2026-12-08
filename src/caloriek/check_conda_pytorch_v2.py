#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Windows Anaconda Prompt: python check_conda_pytorch_v2.py

Read-only scan of Conda environments. Runs EACH env's python.exe directly,
so a broken `conda run` command cannot mask installed packages.
Does not install/update anything, and does not need network access.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PROBE = r'''
import importlib
import importlib.util
import json
import sys

out = {"python": sys.executable, "packages": {}}
for name in ("torch", "torchvision", "transformers", "huggingface_hub"):
    pkg = {"installed": False, "imports": False, "version": "", "error": ""}
    try:
        pkg["installed"] = importlib.util.find_spec(name) is not None
        if pkg["installed"]:
            try:
                mod = importlib.import_module(name)
                pkg["imports"] = True
                pkg["version"] = str(getattr(mod, "__version__", "unknown"))
                if name == "torch":
                    pkg["cuda"] = bool(mod.cuda.is_available())
                    pkg["gpu"] = str(mod.cuda.get_device_name(0)) if pkg["cuda"] else "-"
            except Exception as e:
                pkg["error"] = type(e).__name__ + ": " + str(e).replace("\\n", " ")[:220]
    except Exception as e:
        pkg["error"] = type(e).__name__ + ": " + str(e).replace("\\n", " ")[:220]
    out["packages"][name] = pkg
print("PYTORCH_SCAN_V2=" + json.dumps(out, ensure_ascii=False))
'''


def get_envs():
    """Prefer Conda's environment list, but do not require conda run."""
    data = None
    problems = []
    for command in (["conda", "info", "--json"], ["conda", "env", "list", "--json"]):
        try:
            r = subprocess.run(command, capture_output=True, text=True,
                               errors="replace", timeout=25)
            if r.returncode == 0:
                parsed = json.loads(r.stdout)
                if parsed.get("envs"):
                    data = parsed
                    break
            problems.append(f"{' '.join(command)} 退出码={r.returncode}")
        except Exception as e:
            problems.append(f"{' '.join(command)}: {type(e).__name__}: {e}")
    if data is None:
        # Installed root from user's session, if Conda metadata is not accessible.
        roots = [Path(r"D:\miniconda")]
        paths = []
        for root in roots:
            if root.is_dir():
                paths.append(root)
                envdir = root / "envs"
                if envdir.is_dir():
                    paths.extend(p for p in envdir.iterdir() if p.is_dir())
        if not paths:
            print("无法得到Conda环境目录。诊断：", " | ".join(problems))
        return [("base" if p.name.lower() == "miniconda" else p.name, p) for p in paths]

    base = Path(data.get("root_prefix") or r"D:\miniconda")
    envs = []
    for val in data.get("envs", []):
        path = Path(val)
        name = "base" if os.path.normcase(os.path.normpath(str(path))) == os.path.normcase(os.path.normpath(str(base))) else path.name
        envs.append((name, path))
    return envs


def check_one(name, path):
    py = path / "python.exe"
    row = {"environment": name, "path": str(path), "python": str(py),
           "torch": "-", "torchvision": "-", "transformers": "-", "huggingface_hub": "-",
           "cuda": "-", "gpu": "-", "status": ""}
    if not py.is_file():
        row["status"] = "无python.exe（非Python环境）"
        return row
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["CONDA_PREFIX"] = str(path)
    env["CONDA_DEFAULT_ENV"] = name
    # Make Conda runtime DLLs visible, without activating or changing the user's shell.
    env["PATH"] = os.pathsep.join([
        str(path), str(path / "Library" / "mingw-w64" / "bin"),
        str(path / "Library" / "usr" / "bin"), str(path / "Library" / "bin"),
        str(path / "Scripts"), str(path / "bin"), env.get("PATH", "")
    ])
    try:
        proc = subprocess.run([str(py), "-c", PROBE], env=env, capture_output=True,
                              text=True, errors="replace", timeout=85)
    except subprocess.TimeoutExpired:
        row["status"] = "检查超时（85秒）"
        return row
    except Exception as e:
        row["status"] = f"进程启动失败：{type(e).__name__}: {e}"
        return row
    marker = "PYTORCH_SCAN_V2="
    matching = [s.split(marker, 1)[1] for s in proc.stdout.splitlines() if marker in s]
    if not matching:
        diag = (proc.stderr or proc.stdout or "没有输出").strip().replace("\n", " ").replace("\r", " ")
        row["status"] = f"python退出码{proc.returncode}: {diag[:230]}"
        return row
    try:
        report = json.loads(matching[-1])
    except ValueError as e:
        row["status"] = f"结果解析失败：{e}"
        return row
    failures = []
    for pkg in ("torch", "torchvision", "transformers", "huggingface_hub"):
        info = report["packages"][pkg]
        row[pkg] = "OK " + info["version"] if info["imports"] else ("未安装" if not info["installed"] else "导入失败")
        if info.get("error"):
            failures.append(f"{pkg}: {info['error']}")
        if pkg == "torch" and info["imports"]:
            row["cuda"] = "YES" if info.get("cuda") else "NO"
            row["gpu"] = info.get("gpu", "-")
    row["status"] = " | ".join(failures) or "正常"
    return row


def main():
    envs = get_envs()
    if not envs:
        return 1
    print(f"发现{len(envs)}个Conda环境，直接调用各自python.exe（不使用conda run）。", flush=True)
    print("只读检测，不安装软件，不需要联网。", flush=True)
    rows = []
    for name, path in envs:
        print(f"正在检查 {name} ...", flush=True)
        row = check_one(name, path)
        rows.append(row)
        packages = f"torch={row['torch']}; vision={row['torchvision']}; transformers={row['transformers']}; HF={row['huggingface_hub']}"
        print(f"  {packages}; CUDA={row['cuda']}", flush=True)
        if row["status"] != "正常":
            print("  诊断：" + row["status"][:350], flush=True)
    output = Path(__file__).resolve().parent / "Conda_PyTorch_检查结果_v2.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ready = [r for r in rows if r["torch"].startswith("OK")]
    print("=" * 70)
    if ready:
        print("找到能够导入torch的环境：" + "，".join(r["environment"] for r in ready))
        for r in ready:
            print(f"  {r['environment']}: CUDA={r['cuda']}; GPU={r['gpu']}")
    else:
        print("未找到可导入的torch，但请优先查看上面的具体导入失败原因。")
    print(f"检查结果已保存：{output}")
    print("请把检查结果或这个CSV发给我。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
