"""Reliable Kaggle watcher: fetches fresh live stream snapshot each check (never hangs!) and exits immediately on COMPLETE."""
import datetime
import sys
import threading
import time
from kaggle.api.kaggle_api_extended import KaggleApi

CST = datetime.timezone(datetime.timedelta(hours=8))


def now_cst():
    return datetime.datetime.now(CST).strftime("%H:%M:%S CST")


def fetch_stream_snapshot(api, slug, timeout_s=3.0) -> str:
    chunks = []

    def _reader():
        try:
            for m in api.kernels_logs_stream(slug):
                chunks.append(m.get("data", ""))
        except Exception:
            pass

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    th.join(timeout=timeout_s)
    return "".join(chunks)


def main():
    slug = sys.argv[1]
    poll_s = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    api = KaggleApi()
    api.authenticate()
    seen_len = 0
    t0 = time.time()

    while True:
        st = api.kernels_status(slug)
        status = str(getattr(st, "status", "")).upper().split(".")[-1]

        if status == "RUNNING":
            snap = fetch_stream_snapshot(api, slug, timeout_s=2.8)
            if len(snap) > seen_len:
                delta = snap[seen_len:].replace("\r", "\n")
                lines = [ln for ln in delta.splitlines() if ln.strip()]
                for ln in lines[-6:]:
                    print(f"[{now_cst()}] {ln}", flush=True)
                seen_len = len(snap)
            else:
                print(f"[{now_cst()} | +{time.time()-t0:5.0f}s] {slug} RUNNING", flush=True)
        else:
            print(f"[{now_cst()} | +{time.time()-t0:5.0f}s] {slug} status={status}", flush=True)

        if status == "COMPLETE":
            raw = api.kernels_logs(slug)
            if raw:
                print(raw[-3500:], flush=True)
            print(f"[{now_cst()}] >>> COMPLETE: {slug}", flush=True)
            sys.exit(0)
        if status in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            fail = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
            print(f"[{now_cst()}] >>> FAILED: {slug} ({fail})", flush=True)
            sys.exit(1)

        time.sleep(poll_s)


if __name__ == "__main__":
    main()
