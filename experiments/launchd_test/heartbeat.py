import time
import datetime
import os

log_path = os.path.join(os.path.dirname(__file__), "heartbeat.log")
pid_path = os.path.join(os.path.dirname(__file__), "heartbeat.pid")

with open(pid_path, "w") as f:
    f.write(str(os.getpid()))

while True:
    with open(log_path, "a") as f:
        f.write(f"{datetime.datetime.now().isoformat()} pid={os.getpid()} alive\n")
    time.sleep(2)
