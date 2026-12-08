import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path


def environment() -> dict:
    import psutil

    def git(*args):
        result = subprocess.run(["git", *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    packages = {}
    for name in ("av", "faster-whisper", "ctranslate2", "openai-whisper", "torch",
                 "silero-vad", "webrtcvad-wheels", "onnxruntime", "numpy", "psutil",
                 "SudachiPy", "sudachidict-core", "jiwer", "soundfile", "scipy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if not cpu and info.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name")), "")
    dirty = git("status", "--porcelain")
    return dict(git_sha=git("rev-parse", "HEAD"), git_dirty=bool(dirty) if dirty is not None else None,
                python=platform.python_version(), os=platform.platform(), cpu=cpu or None,
                cpu_threads=os.cpu_count(), memory_bytes=psutil.virtual_memory().total,
                packages=packages)
