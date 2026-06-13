# Copyright 2026 JakLiao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tcp_bridge.py - UCI TCP Bridge for Windows Nibbler
====================================================

Bridges stdin/stdout (UCI protocol from GUI) to a remote TCP UCI engine.
Runs uci_engine.py as a subprocess locally and bridges its I/O to TCP.

Architecture:
    [Nibbler/any UCI GUI] --stdin/stdout--> [tcp_bridge.py] --TCP--> [uci_engine.py (WSL)]

bridge.cfg (same directory):
    host=<WSL_IP>
    port=9876
"""
import sys
import os
import socket
import select
import subprocess
import threading
import time


def get_config_path():
    if getattr(sys, 'frozen', False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, 'bridge.cfg')


def load_config():
    config_path = get_config_path()
    if not os.path.exists(config_path):
        sys.stderr.write(f"[bridge] Config not found: {config_path}\n")
        return None, None
    host, port = None, None
    with open(config_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                k, v = line.split('=', 1)
                if k.strip() == 'host':
                    host = v.strip()
                elif k.strip() == 'port':
                    try:
                        port = int(v.strip())
                    except ValueError:
                        pass
    return host, port


def read_fd(fd, size=4096):
    """Read available bytes from fd until would block."""
    result = b''
    while True:
        r, _, _ = select.select([fd], [], [], 0)
        if not r:
            break
        chunk = os.read(fd, size)
        if not chunk:
            break
        result += chunk
    return result


def main():
    host, port = load_config()
    if host is None or port is None:
        return 1

    # Connect to WSL TCP server
    sys.stderr.write(f"[bridge] Connecting to {host}:{port}...\n")
    sys.stderr.flush()
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect((host, port))
        sock.settimeout(None)
    except Exception as e:
        sys.stderr.write(f"[bridge] Connection failed: {e}\n")
        return 1

    sys.stderr.write("[bridge] Connected.\n")
    sys.stderr.flush()

    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()

    def stdin_to_sock_loop():
        """Forward stdin (GUI -> bridge) to TCP socket (WSL engine)."""
        try:
            while True:
                r, _, _ = select.select([stdin_fd], [], [], 0.5)
                if r:
                    ch = os.read(stdin_fd, 1)
                    if not ch:
                        # EOF - GUI closed
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except Exception:
                            pass
                        sock.close()
                        break
                    # Forward byte-by-byte, accumulate lines
                    buf = ch
                    while b'\n' not in buf and ch:
                        ch = os.read(stdin_fd, 1)
                        if not ch:
                            break
                        buf += ch
                    if buf:
                        sock.sendall(buf)
                        # Check for quit
                        if b'quit' in buf:
                            time.sleep(0.2)
                            break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            sock.close()

    def sock_to_stdout_loop():
        """Forward TCP socket (WSL engine -> bridge) to stdout (GUI)."""
        try:
            while True:
                r, _, _ = select.select([sock], [], [], 0.5)
                if r:
                    data = sock.recv(8192)
                    if not data:
                        break
                    # Write to stdout as raw bytes (no encoding)
                    while data:
                        written = os.write(stdout_fd, data)
                        data = data[written:]
                # Also check if stdin is closed (GUI exited)
                r2, _, _ = select.select([stdin_fd], [], [], 0)
                if r2:
                    # stdin closed by peer, stop
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    t1 = threading.Thread(target=stdin_to_sock_loop, daemon=True)
    t2 = threading.Thread(target=sock_to_stdout_loop, daemon=True)
    t1.start()
    t2.start()
    t1.join()
    time.sleep(0.3)
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
