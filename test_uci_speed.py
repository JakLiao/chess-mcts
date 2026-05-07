#!/usr/bin/env python3
"""测试 UCI 引擎速度和深度"""
import socket, time, subprocess, sys, os, select

script_dir = os.path.dirname(os.path.abspath(__file__))
engine_cmd = [sys.executable, "src/uci_engine.py", "--server", "--port", "9878", "--workers", "8", "--sims", "8000"]

# 启动引擎
print("Starting engine...")
proc = subprocess.Popen(
    engine_cmd,
    cwd=script_dir,
    env={**os.environ, "PYTHONPATH": script_dir},
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    bufsize=1,
    universal_newlines=True,
)
time.sleep(4)

# 实时打印引擎输出
import threading
def print_output():
    for line in proc.stdout:
        print(f"[engine] {line}", end="")
output_thread = threading.Thread(target=print_output, daemon=True)
output_thread.start()

if proc.poll() is not None:
    print("Engine exited early!")
    sys.exit(1)

print("Engine started, connecting...")

try:
    s = socket.socket()
    s.connect(("127.0.0.1", 9878))
    s.settimeout(30)

    def cmd(c):
        print(f"[cmd] {c}")
        s.sendall(c.encode() + b"\n")

    def recv_until_bestmove():
        buf = ""
        bestmove = None
        start = time.time()
        last_print = start
        while time.time() - start < 25:
            r, _, _ = select.select([s], [], [], 0.1)
            if r:
                d = s.recv(8192)
                if not d:
                    break
                buf += d.decode("utf-8", errors="replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("bestmove"):
                        print(f"[bestmove] {line}")
                        bestmove = line
                    elif line.startswith("info"):
                        if time.time() - last_print > 1.0:
                            print(f"[info] {line[:120]}")
                            last_print = time.time()
            if bestmove:
                break
        return bestmove

    cmd("uci")
    time.sleep(0.5)
    cmd("isready")
    time.sleep(0.2)
    cmd("position startpos")
    time.sleep(0.2)

    print("\n=== go depth 10 ===")
    t0 = time.time()
    cmd("go depth 10")
    bm = recv_until_bestmove()
    t1 = time.time()
    print(f"\nDone in {t1-t0:.1f}s, bestmove={bm}")
    s.close()

finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except:
        proc.kill()
    print("\nEngine stopped")
