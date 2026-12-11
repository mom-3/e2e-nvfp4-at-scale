"""Atomic checkpoint publishing with a local cache and an optional GCS mirror."""

import json
import os
from pathlib import Path
import subprocess

import torch


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as handle:
        json.dump(data, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


class Storage:
    def __init__(self, root, remote=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.remote = remote.rstrip("/") if remote else None

    def uri(self, name):
        return f"{self.remote}/{name}"

    def cp(self, src, dst):
        subprocess.run(["gcloud", "storage", "cp", "--quiet", str(src), str(dst)], check=True)

    def get(self, name, refresh=False):
        path = self.root / name
        if self.remote and (refresh or not path.exists()):
            temp = path.with_suffix(".download")
            self.cp(self.uri(name), temp)
            temp.replace(path)
        return path

    def has(self, name):
        if (self.root / name).exists():
            return True
        if not self.remote:
            return False
        result = subprocess.run(["gcloud", "storage", "objects", "describe", self.uri(name), "--format=value(name)"],
                                text=True, capture_output=True)
        if result.returncode and not any(x in result.stderr for x in ("NOT_FOUND", "not found: 404", "HTTPError 404", "status code 404", "matched no objects")):
            raise RuntimeError(result.stderr.strip())
        return result.returncode == 0

    def checkpoint(self, name, data):
        path = self.root / name
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as file:
            torch.save(data, file)
            file.flush()
            os.fsync(file.fileno())
        if self.remote:
            self.cp(temp, self.uri(name))
        temp.replace(path)

    def json(self, name, data):
        path = self.root / name
        if self.remote:
            staged = self.root / (name + ".pending")
            atomic_json(staged, data)
            self.cp(staged, self.uri(name))
            staged.replace(path)
        else:
            atomic_json(path, data)

    def read_json(self, name):
        return json.loads(self.get(name, refresh=True).read_text())

    def drop(self, name):
        if self.remote:
            subprocess.run(["gcloud", "storage", "rm", "--quiet", self.uri(name)], check=True)
        (self.root / name).unlink(missing_ok=True)
