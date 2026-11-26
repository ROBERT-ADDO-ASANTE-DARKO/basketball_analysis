"""
Helpers for driving Modal from a local notebook over an unreliable connection.

- retry():   retries a call on transient connection errors (StreamTerminatedError,
             "'Connection' object has no attribute '_transport'", timeouts), with backoff.
- wait():    waits for a spawned FunctionCall, riding out dropped connections.
- upload():  resumable upload to a Volume in small batches; skips files already there, and
             retries a batch that hangs for more than batch_timeout seconds.
- download(), read_text(): read files back from a Volume, with retries.
"""
import concurrent.futures
import glob
import os
import time

import grpclib.exceptions
import modal


def is_transient(e):
    """Connection problems worth retrying, as opposed to real errors."""
    if isinstance(e, getattr(modal.exception, "FunctionTimeoutError", ())):
        return False                                     # the remote function itself ran out of time
    transient = (TimeoutError, ConnectionError, OSError, grpclib.exceptions.StreamTerminatedError,
                 getattr(modal.exception, "TimeoutError", TimeoutError),
                 getattr(modal.exception, "ConnectionError", ConnectionError))
    return isinstance(e, transient) or (isinstance(e, AttributeError) and "_transport" in str(e))


def _with_timeout(fn, timeout):
    """Run fn in a worker thread; raise TimeoutError if it hasn't finished after `timeout` seconds.

    A stalled connection can make a Modal call hang without ever raising, so without a limit the
    retry below would never get a chance to run. A timed-out worker is abandoned, not killed;
    that's harmless for idempotent calls such as uploads with force=True.
    """
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"no response after {timeout}s") from None
    finally:
        pool.shutdown(wait=False)


def retry(fn, attempts=6, timeout=None):
    """Call fn, retrying on transient connection errors. With `timeout`, a call that hangs longer counts as one."""
    for i in range(attempts):
        try:
            return _with_timeout(fn, timeout) if timeout else fn()
        except Exception as e:
            if not is_transient(e) or i == attempts - 1:
                raise
            delay = 5 * 2 ** i
            print(f"  connection problem ({type(e).__name__}), retrying in {delay}s")
            time.sleep(delay)


def wait(call, progress=None, poll=30):
    """Wait for a spawned Modal call; calls progress() between polls."""
    while True:
        try:
            return call.get(timeout=poll)
        except Exception as e:
            if not is_transient(e):
                raise
            if progress:
                progress()


def local_files(local_dir, remote_dir):
    """(local path, volume path) pairs for every file under local_dir."""
    return [(p, remote_dir + "/" + os.path.relpath(p, local_dir).replace(os.sep, "/"))
            for p in glob.glob(os.path.join(local_dir, "**", "*"), recursive=True) if os.path.isfile(p)]


def _remote_files(vol):
    try:
        return {e.path.lstrip("/") for e in vol.listdir("/", recursive=True)}
    except Exception as e:
        if is_transient(e):
            raise
        return set()                                     # empty Volume


def upload(vol, pairs, always=(), batch_size=25, batch_timeout=120):
    """Upload (local, remote) pairs, skipping remote paths that already exist unless they start with a prefix in `always`."""
    existing = retry(lambda: _remote_files(vol), timeout=120)
    todo = [(l, r) for l, r in pairs if r.lstrip("/") not in existing or r.lstrip("/").startswith(tuple(always))]
    print(f"{len(pairs) - len(todo)} of {len(pairs)} files already in the Volume, uploading {len(todo)}")
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]

        def put():
            with vol.batch_upload(force=True) as batch:
                for local, remote in chunk:
                    batch.put_file(local, "/" + remote.lstrip("/"))
        retry(put, timeout=batch_timeout)
        print(f"  {min(i + batch_size, len(todo))}/{len(todo)}")


def read_bytes(vol, remote_path):
    return retry(lambda: b"".join(vol.read_file(remote_path)), timeout=600)


def download(vol, remote_path, local_path):
    data = read_bytes(vol, remote_path)
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(data)
    print(remote_path, "->", local_path)


def epoch_printer(vol, results_csv, metrics):
    """Returns a progress() callback that prints one line per finished epoch from a results.csv in the Volume."""
    seen = {"epoch": None}

    def progress():
        try:
            rows = b"".join(vol.read_file(results_csv)).decode().strip().splitlines()
        except Exception:
            return                                       # no epoch finished yet, or a connection blip
        header = [h.strip() for h in rows[0].split(",")]
        last = dict(zip(header, (v.strip() for v in rows[-1].split(","))))
        if last.get("epoch") != seen["epoch"]:
            seen["epoch"] = last.get("epoch")
            values = ", ".join(f"{label} {float(last.get(col, 'nan')):.3f}" for label, col in metrics.items())
            print(f"{time.strftime('%H:%M:%S')}  epoch {last.get('epoch')}: {values}")
    return progress
