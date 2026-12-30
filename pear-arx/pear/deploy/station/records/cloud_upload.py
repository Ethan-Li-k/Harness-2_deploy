"""Retry execution records from disk; never send observations or block the robot's control loop."""

import argparse
import json
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path

from pear.deploy.recording import canonical, checked_id, digest
from pear.utils.file_lock import FileLock
from pear.utils.file_utils import write_text_atomically

logger = logging.getLogger(__name__)
TARGET_FILE = "cloud-upload.json"
STATE_FILE = "cloud-upload-state.json"


def configure_task(directory: Path, target: dict):
    """Persist routing once, so restarting station can replay unfinished uploads."""
    path = Path(directory) / TARGET_FILE
    if path.exists() and json.loads(path.read_text()) != target:
        raise ValueError("A recorded task cannot change its cloud archive endpoint")
    write_text_atomically(path, canonical(target).decode() + "\n")


class ResultUploader:
    def __init__(self, root: Path, interval_s=5.0, timeout_s=3.0):
        self.root = Path(root)
        self.interval_s, self.timeout_s = interval_s, timeout_s
        self.stop_event = threading.Event()
        self.thread = None
        self.last_errors = {}

    def start(self):
        self.thread = threading.Thread(target=self.run, name="cloud-execution-uploader", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=self.timeout_s + 1)

    def run(self):
        owner = None
        try:
            owner = FileLock(self.root / ".cloud-uploader.lock")
            while not self.stop_event.is_set():
                self.scan_once()
                self.stop_event.wait(self.interval_s)
        except Exception:
            logger.exception("Cloud uploader stopped; saved result files remain available for replay")
        finally:
            if owner is not None:
                owner.close()

    def scan_once(self):
        failed_endpoints = set()
        for target_path in sorted(self.root.glob("*/" + TARGET_FILE)):
            if self.stop_event.is_set():
                break
            directory = target_path.parent
            endpoint = None
            try:
                target = json.loads(target_path.read_text())
                endpoint = target["base_url"].rstrip("/")
                if endpoint in failed_endpoints:
                    continue
                state_path = directory / STATE_FILE
                state = json.loads(state_path.read_text()) if state_path.exists() else {"uploaded": {}}
                for result_path in sorted(directory.glob("*-result.json")):
                    if self.stop_event.is_set():
                        break
                    # The open descriptor binds bytes and mtime to the same atomic file revision.
                    with result_path.open("rb") as result_file:
                        revision = os.fstat(result_file.fileno()).st_mtime_ns
                        result = json.load(result_file)
                    attempt = checked_id(result_path.name.removesuffix("-result.json"))
                    task = checked_id(directory.name)
                    envelope = {"task_id": task, "attempt_id": attempt, "revision_ns": revision, "result": result}
                    checksum = digest(envelope)
                    if state["uploaded"].get(attempt) == checksum:
                        continue
                    receipt = self.upload(endpoint, target.get("api_key_file"), task, attempt, envelope)
                    if receipt.get("stored") is not True or receipt.get("sha256") != checksum:
                        raise RuntimeError("Cloud did not acknowledge this exact execution revision")
                    state["uploaded"][attempt] = checksum
                    state["last_success_at"] = time.time()
                    state.pop("error", None)
                    write_text_atomically(state_path, canonical(state).decode() + "\n")
                self.last_errors.pop(endpoint, None)
            except Exception as error:
                if endpoint is not None:
                    failed_endpoints.add(endpoint)
                message = str(error)
                if self.last_errors.get(endpoint) != message:
                    logger.warning("Execution upload pending for %s: %s", directory.name, message)
                    self.last_errors[endpoint] = message
                # This is background bookkeeping, never an exception in robot execution.
                try:
                    state_path = directory / STATE_FILE
                    state = json.loads(state_path.read_text()) if state_path.exists() else {"uploaded": {}}
                    state.update(error=message, last_attempt_at=time.time())
                    write_text_atomically(state_path, canonical(state).decode() + "\n")
                except (OSError, ValueError, TypeError):
                    logger.exception("Could not save upload status")

    def upload(self, endpoint, api_key_file, task, attempt, envelope):
        headers = {"Content-Type": "application/json"}
        if api_key_file:
            headers["Authorization"] = "Bearer " + Path(api_key_file).read_text().strip()
        request = urllib.request.Request(
            endpoint + f"/pear/tasks/{task}/attempts/{attempt}/execution",
            data=canonical(envelope),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    uploader = ResultUploader(args.tasks_dir)
    if args.once:
        owner = FileLock(args.tasks_dir / ".cloud-uploader.lock")
        try:
            uploader.scan_once()
        finally:
            owner.close()
        if uploader.last_errors:
            raise SystemExit(1)
    else:
        try:
            uploader.run()
        except KeyboardInterrupt:
            uploader.close()


if __name__ == "__main__":
    main()
