"""Run the full acceptance pass from the command line.

    python3 -m app.check

Trains both plans for three rounds, checks the left/right swap tolerance over
the 36 built-in pairs, and measures four-core read throughput.
"""

from __future__ import annotations

import sys

from . import samples, training, validation


def main() -> int:
    print(f"内置成对样本: 验证 {len(samples.validation_pairs())} 组 "
          f"(同日 {samples.BUSINESS_DATE}, 同店 {samples.STORE_ID})")

    central = training.run_training(plan="central")
    print("\n单进程集中训练 (3 轮)")
    for r in central.rounds:
        print(f"  第 {r.round} 轮  loss {r.loss:.4f}  acc {r.accuracy:.3f}  {r.seconds:.3f}s")
    print(f"  用时 {central.elapsed:.2f}s")

    parallel = training.run_training(plan="parallel")
    print("\n两席并行训练 (3 轮)")
    for r in parallel.rounds:
        print(f"  第 {r.round} 轮  loss {r.loss:.4f}  acc {r.accuracy:.3f}  {r.seconds:.3f}s")
    print(f"  用时 {parallel.elapsed:.2f}s")

    print("\n左右对调得分校验")
    check = validation.run_swap_check(central.weights, parallel.weights)
    status = "通过" if check.passed else "未通过"
    print(f"  {check.regions} 个票区, 最大偏差 {check.max_delta:.3e}, "
          f"容差 {check.tolerance} -> {status}")
    for s in sorted(check.scores, key=lambda x: x.delta, reverse=True)[:3]:
        print(f"    票对 {s.pair_id:02d} {s.side_label}半 {s.layout}: "
              f"两席 {s.parallel:.6f} / 集中 {s.central:.6f} Δ {s.delta:.2e}")

    print("\n四核吞吐")
    bench = validation.benchmark_throughput(parallel.weights, seconds=2.0)
    print(f"  {bench['cores']} 核, {bench['regions_per_second']:.0f} 区/秒 "
          f"(目标 {bench['minimum']}) -> {'达标' if bench['passed'] else '未达标'}")

    ok = check.passed and bench["passed"]
    print("\n总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
