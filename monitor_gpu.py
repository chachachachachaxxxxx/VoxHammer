"""
GPU & 系统资源实时监控脚本
使用 wandb 绘制实时曲线，支持多卡
监控内容：GPU 利用率、显存、CPU、内存
"""
import time
import argparse
import subprocess
import psutil
import wandb


def get_gpu_stats():
    """通过 nvidia-smi 获取所有 GPU 的当前状态"""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    gpus = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "gpu_util": float(parts[2]),
                "mem_util": float(parts[3]),
                "mem_used_mib": float(parts[4]),
                "mem_total_mib": float(parts[5]),
                "temperature": float(parts[6]),
                "power_w": float(parts[7]) if parts[7] != "[N/A]" else 0.0,
            })
        except ValueError:
            continue
    return gpus


def get_system_stats():
    """获取 CPU 和内存使用情况"""
    mem = psutil.virtual_memory()
    return {
        "cpu_util": psutil.cpu_percent(interval=None),
        "ram_used_gb": mem.used / 1024 ** 3,
        "ram_total_gb": mem.total / 1024 ** 3,
        "ram_util": mem.percent,
    }


def build_log_dict(gpus, sys_stats):
    """把采集的数据整理成 wandb log 字典"""
    log = {}

    # 系统指标
    log["system/cpu_util_%"] = sys_stats["cpu_util"]
    log["system/ram_util_%"] = sys_stats["ram_util"]
    log["system/ram_used_gb"] = sys_stats["ram_used_gb"]

    # 每块 GPU 的指标
    for g in gpus:
        idx = g["index"]
        log[f"gpu{idx}/compute_util_%"] = g["gpu_util"]
        log[f"gpu{idx}/memory_util_%"] = g["mem_util"]
        log[f"gpu{idx}/memory_used_mib"] = g["mem_used_mib"]
        log[f"gpu{idx}/memory_used_%"] = g["mem_used_mib"] / g["mem_total_mib"] * 100
        log[f"gpu{idx}/temperature_C"] = g["temperature"]
        log[f"gpu{idx}/power_W"] = g["power_w"]

    return log


def print_summary(history: list[dict]):
    """打印统计摘要"""
    if not history:
        return

    print("\n" + "=" * 60)
    print(f"{'指标':<35} {'最大':>8} {'平均':>8} {'最小':>8}")
    print("-" * 60)

    all_keys = sorted(history[0].keys())
    for key in all_keys:
        vals = [h[key] for h in history if key in h]
        if not vals:
            continue
        print(f"{key:<35} {max(vals):>8.1f} {sum(vals)/len(vals):>8.1f} {min(vals):>8.1f}")

    print("=" * 60)
    print(f"采样点数：{len(history)}")


def main():
    parser = argparse.ArgumentParser(description="GPU & 系统资源实时监控")
    parser.add_argument("--interval", type=float, default=2.0, help="采样间隔（秒），默认 2s")
    parser.add_argument("--duration", type=float, default=0, help="监控时长（秒），0 表示一直运行")
    parser.add_argument("--project", type=str, default="gpu-monitor", help="wandb 项目名")
    parser.add_argument("--run-name", type=str, default=None, help="wandb run 名称")
    args = parser.parse_args()

    # 初始化 wandb
    run = wandb.init(
        project=args.project,
        name=args.run_name,
        config={
            "interval_sec": args.interval,
            "duration_sec": args.duration if args.duration > 0 else "unlimited",
        },
    )
    print(f"\n wandb 监控已启动: {run.url}\n")
    print(f"采样间隔: {args.interval}s  |  按 Ctrl+C 停止\n")

    history = []
    step = 0
    start_time = time.time()

    try:
        while True:
            gpus = get_gpu_stats()
            sys_stats = get_system_stats()
            log = build_log_dict(gpus, sys_stats)
            log["elapsed_sec"] = time.time() - start_time

            wandb.log(log, step=step)
            history.append(log)
            step += 1

            # 控制台简单输出
            gpu_parts = "  ".join(
                f"GPU{g['index']} {g['gpu_util']:.0f}%/{g['mem_used_mib']:.0f}MiB"
                for g in gpus
            )
            print(
                f"\r[{step:4d}] CPU {sys_stats['cpu_util']:4.1f}%  "
                f"RAM {sys_stats['ram_util']:4.1f}%  |  {gpu_parts}",
                end="",
                flush=True,
            )

            if args.duration > 0 and (time.time() - start_time) >= args.duration:
                break

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n\n监控已停止。")

    print_summary(history)
    wandb.finish()
    print(f"\n查看完整曲线: {run.url}")


if __name__ == "__main__":
    main()
