"""
InfluenceIQ - platform launcher: `python run_app.py` starts the Flask API (port 5001) and the
Streamlit app (port 8501). Ctrl+C, or either process exiting, stops both.
"""
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from config import API_HOST, API_PORT

STREAMLIT_PORT = 8501


def _stop(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def start_platform():
    print("=" * 65)
    print("      INFLUENCEIQ - AI MARKETING INTELLIGENCE PLATFORM")
    print("=" * 65)
    from database.crud import bootstrap_database
    bootstrap_database()  # creates database/influenceiq.db and sample data on first run

    print(f"[1/2] Flask REST API      -> http://{API_HOST}:{API_PORT}")
    procs = [subprocess.Popen([sys.executable, str(BASE_DIR / "backend" / "app.py")], cwd=BASE_DIR)]
    print(f"[2/2] Streamlit dashboard -> http://localhost:{STREAMLIT_PORT}")
    procs.append(subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app.py"),
         "--server.headless=true", f"--server.port={STREAMLIT_PORT}"], cwd=BASE_DIR))
    print("Press Ctrl+C to stop both.\n")
    if hasattr(signal, "SIGBREAK"):  # Windows Ctrl+Break / console close: shut down the same way as Ctrl+C
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        print("\nA process exited; stopping the platform...")
    except KeyboardInterrupt:
        print("\nShutting down...")
        _stop(procs)
        return 0  # user-requested stop is a clean exit
    _stop(procs)
    return 1


if __name__ == "__main__":
    sys.exit(start_platform())
