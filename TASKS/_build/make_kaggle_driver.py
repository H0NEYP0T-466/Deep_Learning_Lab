#!/usr/bin/env python3
"""Wrap a built notebook in a tiny Kaggle driver kernel.

Kaggle's API does not return the executed notebook (kernels pull = source only,
kernels output = /kaggle/working files). The driver embeds the task notebook
(gzip + base64), executes it on the Kaggle VM with nbclient and writes the
executed notebook + the notebook's own outputs zip into /kaggle/working.

    python3 make_kaggle_driver.py task01 Fall-23-BSCS-466_LabTask01
"""

import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(stem: str, deliver_name: str):
    src = HERE / f"{stem}.ipynb"
    raw = src.read_bytes()
    b64 = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    task_no = stem.replace("task", "")
    kdir = HERE / f"kernel_{stem}"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    shutil.copy(src, kdir / src.name)

    driver_code = (
        "import base64, gzip, importlib.util, subprocess, sys\n"
        "import nbformat\n"
        f"SRC_B64 = \"{b64}\"\n"
        "src_path = '/kaggle/working/_task_src.ipynb'\n"
        "with open(src_path, 'wb') as f:\n"
        "    f.write(gzip.decompress(base64.b64decode(SRC_B64)))\n"
        "if importlib.util.find_spec('nbclient') is None:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nbclient'], check=False)\n"
        "from nbclient import NotebookClient\n"
        "nb = nbformat.read(src_path, as_version=4)\n"
        "client = NotebookClient(nb, timeout=5400, kernel_name='python3',\n"
        "                        resources={'metadata': {'path': '/kaggle/working'}})\n"
        "client.execute()\n"
        f"nbformat.write(nb, '/kaggle/working/{deliver_name}.ipynb')\n"
        "print('NOTEBOOK_EXECUTED_OK')\n"
    )
    driver = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": driver_code.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3",
                                    "language": "python"},
                     "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    (kdir / "driver.ipynb").write_text(json.dumps(driver, indent=1))

    slug = f"dl-lab-task-{task_no}"
    meta = {
        "id": f"h0neyp0t/{slug}",
        "title": f"DL Lab Task {task_no}",
        "code_file": "driver.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_internet": "true",
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"driver ready: {kdir} -> h0neyp0t/{slug}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
