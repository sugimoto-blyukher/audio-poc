import fcntl
import multiprocessing
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


class Cancelled(Exception):
    pass


@contextmanager
def exclusive_job(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".active.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A benchmark job is already running") from error
        yield


def _child(target, args, channel):
    with channel:
        try:
            target(*args)
        except Exception:
            channel.send(traceback.format_exc())


def run_isolated(target, args, cancel_file: Path):
    if cancel_file.exists():
        raise Cancelled("Cancellation requested")
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(target, args, send))
    process.start()
    send.close()
    error = None
    try:
        with receive:
            while process.is_alive():
                if cancel_file.exists():
                    raise Cancelled("Cancellation requested")
                if receive.poll(0.1):
                    try:
                        error = receive.recv()
                    except EOFError:
                        time.sleep(0.02)
            process.join()
            if error is None and receive.poll():
                try:
                    error = receive.recv()
                except EOFError:
                    pass
    finally:
        if process.is_alive():
            process.terminate()
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join()
        exitcode = process.exitcode
        process.close()
    if error:
        raise RuntimeError(error)
    if exitcode != 0:
        raise RuntimeError(f"Worker exited with code {exitcode}")
