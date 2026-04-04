#!/usr/bin/env python3
import datetime
import os
import signal
import subprocess
import time


ROOT = "/home/admin/ych/nanogpt_learned_order"
WATCH_RANDOM_PID = 461319
WATCH_LEARNED_PID = 460369


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def main():
    os.chdir(ROOT)
    print(f"[{now()}] daemon supervisor started")
    print(
        f"[{now()}] watching random pid={WATCH_RANDOM_PID}, learned pid={WATCH_LEARNED_PID}",
        flush=True,
    )

    while True:
        random_alive = alive(WATCH_RANDOM_PID)
        learned_alive = alive(WATCH_LEARNED_PID)
        print(
            f"[{now()}] waiting... random_alive={int(random_alive)}, learned_alive={int(learned_alive)}",
            flush=True,
        )
        if not random_alive and not learned_alive:
            break
        time.sleep(60)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[{now()}] both runs finished, launching reruns at {ts}", flush=True)

    random_run_name = f"wikitext103-random-bs128-rerun-{ts}"
    random_out_dir = f"out-wikitext103-random-bs128-rerun-{ts}"
    random_log = f"exp_logs/random_bs128_gpu0_rerun_{ts}.log"

    learned_run_name = f"wikitext103-learned-bs128-warmup300-rerun-{ts}"
    learned_out_dir = f"out-wikitext103-learned-bs128-warmup300-rerun-{ts}"
    learned_log = f"exp_logs/learned_bs128_gpu1_warmup300_rerun_{ts}.log"

    random_f = open(random_log, "w")
    learned_f = open(learned_log, "w")

    random_env = os.environ.copy()
    random_env["CUDA_VISIBLE_DEVICES"] = "0"
    learned_env = os.environ.copy()
    learned_env["CUDA_VISIBLE_DEVICES"] = "1"

    random_cmd = [
        "python",
        "train.py",
        "config/WikiText103/random.py",
        f"--wandb_run_name={random_run_name}",
        f"--out_dir={random_out_dir}",
    ]
    learned_cmd = [
        "python",
        "train.py",
        "config/WikiText103/learned.py",
        f"--wandb_run_name={learned_run_name}",
        f"--out_dir={learned_out_dir}",
    ]

    random_proc = subprocess.Popen(
        random_cmd,
        cwd=ROOT,
        env=random_env,
        stdout=random_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    learned_proc = subprocess.Popen(
        learned_cmd,
        cwd=ROOT,
        env=learned_env,
        stdout=learned_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )

    print(
        f"[{now()}] reruns launched: random_pid={random_proc.pid}, learned_pid={learned_proc.pid}",
        flush=True,
    )
    print(f"[{now()}] random_log={random_log}", flush=True)
    print(f"[{now()}] learned_log={learned_log}", flush=True)

    random_f.flush()
    learned_f.flush()
    random_f.close()
    learned_f.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
