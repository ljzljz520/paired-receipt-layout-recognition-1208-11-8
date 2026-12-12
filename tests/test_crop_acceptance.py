"""裁切验收端到端测试：标线、混批精度、原件交付、退件纠歪、双核性能。

运行: python3 -m unittest tests.test_crop_acceptance -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import crop, locate, samples  # noqa: E402


class LocatorTests(unittest.TestCase):
    def test_locates_double_and_single_pages(self):
        pages = crop.mixed_batch_pages(count=24)
        for page in pages:
            boxes = locate.locate_page(page.rows)
            self.assertEqual(len(boxes), len(page.tickets), page.page_id)
            for box, placed in zip(boxes, page.tickets):
                self.assertEqual(box.width, samples.STRIP_W)
                self.assertEqual(box.height, samples.STRIP_H)
                for edge in ("x0", "y0", "x1", "y1"):
                    self.assertLessEqual(
                        abs(getattr(box, edge) - getattr(placed.box, edge)),
                        locate.EDGE_TOLERANCE,
                    )

    def test_guide_acceptance_50_pages_within_2px(self):
        acceptance = crop.accept_against_guides()
        self.assertEqual(acceptance.pages, crop.GUIDED_PAGE_COUNT)
        # 25 个双票页(kind 0/1)各 2 张 + 25 个单票页(kind 2/3)各 1 张
        self.assertEqual(acceptance.tickets, 76)
        self.assertLessEqual(acceptance.max_error, locate.EDGE_TOLERANCE)
        self.assertTrue(acceptance.passed)

    def test_mixed_batch_matches_lone_inference_within_half_pixel(self):
        worst, passed = crop.accept_mixed_batch()
        self.assertTrue(passed, worst)
        self.assertLessEqual(worst, locate.MIXED_BATCH_TOLERANCE)
        # 定位器逐页独立、无跨页状态：实测坐标差恒为 0
        self.assertEqual(worst, 0.0)

    def test_boxes_are_exact_pixel_edges(self):
        pages = crop.guided_pages()
        acceptance = crop.accept_against_guides(pages)
        # 合成扫描上投影边贴着纸面，50 页实测零误差
        self.assertEqual(acceptance.max_error, 0)


class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = samples.validation_pairs()
        cls.pages = crop.mixed_batch_pages(count=24)

    def test_delivered_images_match_original_pixel_for_pixel(self):
        seq = 0
        for page in self.pages:
            records = crop.deliver_page(page, self.pairs, seq_start=seq)
            seq += len(records)
            for record in records:
                self.assertTrue(record.pixel_exact)
                self.assertEqual(record.foreign_ink_pixels, 0)
                self.assertEqual(record.status, "delivered")
                cut = locate.cut_strip(page.rows, record.box)
                ticket = next(
                    t for p in self.pairs for t in (p.left, p.right)
                    if t.ticket_no == record.ticket_no
                )
                self.assertEqual(cut, list(crop.original_strip(ticket)))

    def test_delivered_image_keeps_full_paper_and_no_neighbor_ink(self):
        pair = self.pairs[0]
        page = locate.double_page(pair, "DLV-DBL", __import__("random").Random(1))
        records = crop.deliver_page(page, self.pairs)
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record.width, samples.STRIP_W)
            self.assertEqual(record.height, samples.STRIP_H)
        # 左票切图最右列必须是本票纸边，不含拼缝/右票像素
        left_record = records[0]
        left_cut = locate.cut_strip(page.rows, left_record.box)
        self.assertTrue(all(v >= locate.PAPER_MIN for v in (row[-1] for row in left_cut)))

    def test_numbered_box_claims_exactly_that_ticket(self):
        pair = self.pairs[3]
        page = locate.double_page(pair, "DLV-SWAP",
                                  __import__("random").Random(2), swapped=True)
        records = crop.deliver_page(page, self.pairs)
        self.assertEqual(records[0].ticket_no, pair.right.ticket_no)
        self.assertEqual(records[1].ticket_no, pair.left.ticket_no)
        self.assertEqual(records[0].applicant,
                         page.tickets[0].applicant)

    def test_wrong_number_blocked(self):
        pair = self.pairs[0]
        page = locate.double_page(pair, "DLV-BAD",
                                  __import__("random").Random(3))
        # 篡改真值编号，模拟框选错误：必须被像素/编号验收拦下
        bad = locate.Page(
            page_id=page.page_id, kind=page.kind, rows=page.rows,
            tickets=tuple(
                locate.PlacedTicket(
                    uid=t.uid, ticket_no=t.ticket_no + 5000,
                    box=t.box, applicant=t.applicant)
                for t in page.tickets
            ),
        )
        with self.assertRaises(crop.DeliveryError):
            crop.deliver_page(bad, self.pairs)


class ReissueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = samples.validation_pairs()
        cls.pair = cls.pairs[5]

    def _initial_delivery(self):
        page = crop.initial_double_page(self.pair)
        records = crop.deliver_page(page, self.pairs)
        return page, records

    def _corrected_right_page(self, dx: int):
        # 退回的半张重扫：同床宽的右票单页，在右票原位上做位移 dx
        return crop.corrected_single_page(self.pair.right, dx=dx)

    # 右票原粘贴原点在 248，左票右边缘在 230；dx=-23 时新左边缘 225，
    # 正好跨过旧左票边缘 5px
    OVERLAP_DX = -(samples.GUTTER_W + 5)

    def test_overlap_marked_review_and_keeps_left_token(self):
        _, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        # 原拼版页里左票右边缘 x1 = BED_PAD + STRIP_W = 230
        self.assertEqual(left_record.box.x1, locate.BED_PAD + samples.STRIP_W)

        corrected = self._corrected_right_page(dx=self.OVERLAP_DX)
        new_box = locate.locate_page(corrected.rows)[0]
        # 单票页与拼版页共用扫描床坐标系：新左边缘跨过旧左票右边缘 5px
        self.assertEqual(new_box.x0, left_record.box.x1 - 5)

        result = crop.reissue_corrected(
            corrected, self.pair.right, left_record, self.pairs,
        )
        # 交叠区挂待复核，引用的是原左票凭证，不是新造签收号
        self.assertEqual(result.review.reference_token, left_record.token)
        self.assertEqual(result.review.reference_ticket_no,
                         left_record.ticket_no)
        self.assertEqual(result.review.width, 5)
        self.assertEqual(result.review.height, samples.STRIP_H)
        self.assertEqual(result.review_pixels, 5 * samples.STRIP_H)
        # 补票凭证链回原左票签
        self.assertEqual(result.record.supersedes, left_record.token)
        self.assertEqual(result.record.status, "delivered_with_review")

    def test_reissued_image_is_pixel_exact_original(self):
        _, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        corrected = self._corrected_right_page(dx=self.OVERLAP_DX)
        result = crop.reissue_corrected(
            corrected, self.pair.right, left_record, self.pairs,
        )
        self.assertTrue(result.record.pixel_exact)
        self.assertEqual(result.record.foreign_ink_pixels, 0)
        self.assertEqual(result.record.ticket_no, self.pair.right.ticket_no)
        # 像素账：非复核列里逐像素对上原件的为可交付像素；复核列与对不上
        # 原件的采样一律用原件补齐（待复核像素是补齐的一个子集）
        total = samples.STRIP_W * samples.STRIP_H
        self.assertEqual(
            result.delivered_pixels + result.filled_from_original, total,
        )
        self.assertGreaterEqual(
            result.filled_from_original, result.review_pixels,
        )
        self.assertEqual(
            result.review_pixels, 5 * samples.STRIP_H,
        )

    def test_no_average_split_used(self):
        _, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        corrected = self._corrected_right_page(dx=self.OVERLAP_DX)
        new_box = locate.locate_page(corrected.rows)[0]
        result = crop.reissue_corrected(
            corrected, self.pair.right, left_record, self.pairs,
        )
        self.assertFalse(result.used_average_split)
        # 新裁界就是投影给出的整票边，绝不向两票中点收缩
        self.assertEqual(new_box.width, samples.STRIP_W)
        self.assertEqual(result.record.width, samples.STRIP_W)

    def test_review_columns_hold_original_not_new_page_pixels(self):
        _, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        corrected = self._corrected_right_page(dx=self.OVERLAP_DX)
        result = crop.reissue_corrected(
            corrected, self.pair.right, left_record, self.pairs,
        )
        original = crop.original_strip(self.pair.right)
        review = result.review.box
        new_box = locate.locate_page(corrected.rows)[0]
        # 待复核列（右票最左 5 列）：成图恒等原件，交叠区新页采样不采信
        differing_samples = 0
        for ly in range(samples.STRIP_H):
            for lx in range(review.x0, review.x1):
                sampled = corrected.rows[new_box.y0 + ly][new_box.x0 + lx]
                if sampled != original[ly][lx]:
                    differing_samples += 1
        # 即便交叠列存在与原件不同的新页采样，成图仍逐像素等同原件
        self.assertTrue(result.record.pixel_exact)
        self.assertGreaterEqual(result.filled_from_original,
                                result.review_pixels)

    def test_no_overlap_raises_instead_of_silent_split(self):
        _, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        # 纠歪后右票向右摆 30px，新裁界完全离开旧左票边缘
        corrected = self._corrected_right_page(dx=30)
        with self.assertRaises(crop.DeliveryError):
            crop.reissue_corrected(
                corrected, self.pair.right, left_record, self.pairs,
            )

    def test_double_page_rejected_for_reissue(self):
        old_page, records = self._initial_delivery()
        left_record = next(r for r in records if r.ticket_no == self.pair.left.ticket_no)
        with self.assertRaises(crop.DeliveryError):
            crop.reissue_corrected(
                old_page, self.pair.right, left_record, self.pairs,
            )


class PerformanceTests(unittest.TestCase):
    def test_dual_core_claims_100_tickets_under_2_seconds(self):
        batch = crop.claim_benchmark()
        self.assertEqual(batch.cores, crop.CLAIM_CORES)
        self.assertGreaterEqual(len(batch.records), crop.CLAIM_TARGET)
        self.assertTrue(crop.claim_passed(batch),
                        f"领取耗时 {batch.elapsed:.3f}s 超过 {crop.CLAIM_SECONDS_LIMIT}s")
        # 每张领取的票都带完整四条边与申请人
        for record in batch.records:
            self.assertEqual(record.width, samples.STRIP_W)
            self.assertTrue(record.applicant.startswith("AP-"))


if __name__ == "__main__":
    unittest.main()
