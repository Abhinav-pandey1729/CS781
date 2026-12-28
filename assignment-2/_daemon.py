"""Detach a long-running command from this shell's process group.

Usage:  python3 _daemon.py <logfile> -- <cmd> [args...]

Double-forks + os.setsid() so the child is not killed when the invoking
shell (and its process group) is torn down.
"""
import os, sys

log_path = sys.argv[1]
assert sys.argv[2] == "--", "usage: _daemon.py <logfile> -- <cmd> [args...]"
cmd = sys.argv[3:]

if os.fork() > 0:
    os._exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)

devnull = os.open(os.devnull, os.O_RDWR)
log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
os.dup2(devnull, 0)
os.dup2(log, 1)
os.dup2(log, 2)

os.execvpe(cmd[0], cmd, os.environ)
