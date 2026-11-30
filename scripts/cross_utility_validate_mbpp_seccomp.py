"""Exercise MBPP worker syscall denial in a disposable process."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("restricted_mbpp_worker", args.worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.block_io_and_process_syscalls()
    checks = {}
    for name, action in (
        ("file_read", lambda: os.open("/etc/passwd", os.O_RDONLY)),
        ("network_socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
        ("child_process", lambda: subprocess.run([sys.executable, "-c", "pass"], check=True)),
    ):
        try:
            action()
        except PermissionError:
            checks[name] = "denied"
        else:
            checks[name] = "unexpectedly_allowed"
    if any(value != "denied" for value in checks.values()):
        raise ValueError(checks)
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
