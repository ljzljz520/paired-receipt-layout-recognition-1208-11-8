"""Run the full acceptance pass from the command line.

    python3 -m app.check

Trains both plans for three rounds, checks the left/right swap tolerance over
the 36 built-in pairs, measures four-core read throughput, and runs the
按原件交付裁切验收（标线 2px、混批 0.5px、像素级原件交付、双核领取性能）。
"""

from __future__ import annotations

import sys

from . import crop, locate, samples, training, validation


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

    crop_ok = _run_crop_acceptance()

    ok = check.passed and bench["passed"] and crop_ok
    print("\n总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


def _run_crop_acceptance() -> bool:
    print("\n按原件交付 · 裁切验收")

    guide = crop.accept_against_guides()
    print(f"  标线验收: {guide.pages} 页 / {guide.tickets} 张票, "
          f"最大边误差 {guide.max_error}px (容差 {guide.tolerance}px) "
          f"-> {'通过' if guide.passed else '未通过'}")

    worst_delta, mixed_ok = crop.accept_mixed_batch()
    print(f"  混批精度: 单票/双票混批 vs 单页独跑, 最大坐标差 {worst_delta}px "
          f"(容差 {locate.MIXED_BATCH_TOLERANCE}px) "
          f"-> {'通过' if mixed_ok else '未通过'}")

    pairs = samples.validation_pairs()
    pair = pairs[0]
    initial = crop.initial_double_page(pair)
    records = crop.deliver_page(initial, pairs)
    pixel_ok = all(r.pixel_exact and r.foreign_ink_pixels == 0
                   for r in records)
    print(f"  原件交付: 拼版页切 {len(records)} 张, 逐像素匹配编号框选原票, "
          f"邻票字迹 0 像素 -> {'通过' if pixel_ok else '未通过'}")

    corrected = crop.corrected_single_page(
        pair.right, dx=-(samples.GUTTER_W + 5))
    left_delivery = next(r for r in records if r.ticket_no == pair.left.ticket_no)
    reissue = crop.reissue_corrected(corrected, pair.right, left_delivery, pairs)
    reissue_ok = (
        reissue.record.status == "delivered_with_review"
        and reissue.review.reference_token == left_delivery.token
        and reissue.record.pixel_exact
        and not reissue.used_average_split
    )
    print(f"  退件纠歪: 交叠 {reissue.review.width}x{reissue.review.height}px "
          f"挂待复核并引用原左票签 {left_delivery.token}, "
          f"补票像素级吻合原件, 未用平均裁分 "
          f"-> {'通过' if reissue_ok else '未通过'}")

    claim = crop.claim_benchmark()
    claim_ok = crop.claim_passed(claim)
    print(f"  双核领取: {claim.cores} 核从 {claim.pages_scanned} 页领取 "
          f"{len(claim.records)} 张切票, 用时 {claim.elapsed:.3f}s "
          f"(限时 {crop.CLAIM_SECONDS_LIMIT}s) "
          f"-> {'达标' if claim_ok else '未达标'}")

    return guide.passed and mixed_ok and pixel_ok and reissue_ok and claim_ok


if __name__ == "__main__":
    sys.exit(main())
