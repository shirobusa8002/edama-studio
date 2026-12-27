"""Private local-server entry point used by the macOS application."""
from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Edama Studio desktop engine")
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()

    # The app owns a separate process group, including training subprocesses.
    # It can therefore terminate the entire group when its window closes.
    if os.name == "posix":
        try:
            os.setsid()
        except PermissionError:
            if os.getpgrp() != os.getpid():
                raise

    def watch_parent() -> None:
        while True:
            if os.getppid() != args.parent_pid:
                if os.name == "posix":
                    os.killpg(os.getpgrp(), signal.SIGTERM)
                else:
                    os._exit(1)
                return
            time.sleep(1)

    threading.Thread(target=watch_parent, name="desktop-parent-watch", daemon=True).start()
    from edama_studio.runtime import RuntimeManager
    from edama_studio.server import create_studio_server

    manager = RuntimeManager(work_dir=args.work_dir)
    server = create_studio_server(manager, host="127.0.0.1", port=0, desktop=True)
    stopping = threading.Event()

    def request_shutdown(_signum: int, _frame: object) -> None:
        if stopping.is_set():
            return
        stopping.set()
        manager.abort_event.set()
        # shutdown() must run outside the thread executing serve_forever().
        threading.Thread(target=server.shutdown, name="desktop-shutdown", daemon=True).start()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    ready = Path(args.ready_file)
    ready.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = ready.with_name(ready.name + ".tmp")
    tmp.write_text(json.dumps({"port": server.server_address[1], "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, ready)
    print(f"[desktop] listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        manager.downloads.shutdown()
        manager.abort_event.set()
        if manager._gen_lock.acquire(timeout=10):
            try:
                manager.unload_model()
            finally:
                manager._gen_lock.release()
        ready.unlink(missing_ok=True)
    return 0
