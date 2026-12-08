import unittest

from fusion import (
    EdgeMember,
    FrozenCluster,
    clip_r10_original_box,
    fuse_frozen_cluster,
    r10_edge_visibility,
    r10_member_from_raw_row,
    r10_raw_row_visibility,
    r10_windows,
)


class EdgeVisibilityContracts(unittest.TestCase):
    def test_internal_right_edge_only_is_unobservable(self):
        visible = r10_edge_visibility((20, 20, 99, 60), (0, 0), (160, 100), tile=100)
        self.assertEqual(visible, (True, True, False, True))

    def test_real_image_right_border_remains_visible(self):
        visible = r10_edge_visibility((20, 20, 99, 60), (60, 0), (160, 100), tile=100)
        self.assertEqual(visible, (True, True, True, True))

    def test_r10_windows_and_raw_row_sidecar_mapping(self):
        windows = r10_windows(160, 100, tile=100, overlap=0.2)
        self.assertEqual(windows, [(0, 0), (60, 0)])
        left_row = [0, 1, 0.8, 20, 20, 99, 60, 20, 20, 99, 60, 1, 0]
        right_row = [1, 1, 0.8, 20, 20, 99, 60, 80, 20, 159, 60, 0, 1]
        self.assertEqual(r10_raw_row_visibility(left_row, (160, 100), tile=100),
                         (True, True, False, True))
        self.assertEqual(r10_raw_row_visibility(right_row, (160, 100), tile=100),
                         (True, True, True, True))
        member = r10_member_from_raw_row(left_row, (160, 100), "tile-0", tile=100)
        self.assertEqual(member.xyxy, (20.0, 20.0, 99.0, 60.0))

    def test_r10_fallback_has_no_tile_windows(self):
        self.assertEqual(r10_windows(99, 100, tile=100), [])
        with self.assertRaisesRegex(ValueError, "invalid for image"):
            r10_raw_row_visibility([0, 1, .8, 1, 1, 20, 20, 1, 1, 20, 20, 0, 0],
                                   (99, 100), tile=100)

    def test_reversed_tile_box_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "reversed or zero-area"):
            r10_edge_visibility((20, 20, 10, 60), (0, 0), (160, 100), tile=100)

    def test_r10_integer_identity_and_explicit_historical_clipping(self):
        row = [0.5, 1, .8, 20, 20, 99, 60, 20, 20, 99, 60, 1, 0]
        with self.assertRaisesRegex(ValueError, "non-integer tile_id"):
            r10_raw_row_visibility(row, (160, 100), tile=100)
        row[0] = 0
        row[1] = 1.5
        with self.assertRaisesRegex(ValueError, "non-integer category"):
            r10_raw_row_visibility(row, (160, 100), tile=100)
        clipped = clip_r10_original_box((-2, 4, 102, 50), (100, 100))
        self.assertEqual(clipped.xyxy, (0.0, 4.0, 100.0, 50.0))
        self.assertEqual(clipped.clipped_sides, ("left", "right"))
        dropped = clip_r10_original_box((-10, 4, -1, 50), (100, 100))
        self.assertIsNone(dropped.xyxy)
        self.assertEqual(dropped.clipped_sides, ("left", "right"))


class FrozenClusterContracts(unittest.TestCase):
    def test_anchor_supplies_edge_without_visible_tile_observation(self):
        anchor = EdgeMember("full", 1, .9, 1.0, (10, 10, 60, 60), (True,) * 4, True)
        tile = EdgeMember("tile", 1, .8, 1.0, (12, 12, 59, 62),
                          (True, True, False, True), False)
        cluster = FrozenCluster(1, .731, (10.94, 10.94, 59.53, 60.94), (anchor, tile))

        result = fuse_frozen_cluster(cluster, (100, 100))

        self.assertEqual(result.xyxy[2], 60)
        self.assertEqual(result.anchor_fallback_edges, ("right",))
        self.assertEqual(result.edge_observation_counts, (2, 2, 1, 2))
        self.assertEqual(result.recomputed_edges, ("right",))
        self.assertEqual(result.xyxy[0], 10.94)
        self.assertEqual(result.xyxy[1], 10.94)
        self.assertEqual(result.xyxy[3], 60.94)
        self.assertEqual(result.confidence, .731)
        self.assertEqual(result.member_count, 2)
        self.assertIsNone(result.drop_reason)

    def test_no_anchor_with_unrecoverable_edge_drops_cluster(self):
        tile = EdgeMember("tile", 1, .8, 1.0, (10, 10, 60, 50),
                          (True, True, False, True), False)
        result = fuse_frozen_cluster(FrozenCluster(1, .8, tile.xyxy, (tile,)), (100, 100))
        self.assertIsNone(result.xyxy)
        self.assertEqual(result.drop_reason, "unrecoverable_edges:right")

    def test_no_anchor_with_all_edges_visible_is_retained(self):
        tile = EdgeMember("tile", 1, .8, 1.0, (10, 10, 60, 50), (True,) * 4, False)
        baseline = (11.0, 11.0, 59.0, 49.0)
        result = fuse_frozen_cluster(FrozenCluster(1, .8, baseline, (tile,)), (100, 100))
        self.assertEqual(result.xyxy, baseline)
        self.assertEqual(result.confidence, .8)

    def test_only_visible_observations_contribute_to_each_edge(self):
        anchor = EdgeMember("full", 1, .5, 1.0, (10, 10, 60, 50), (True,) * 4, True)
        tile_visible = EdgeMember("tile-visible", 1, .5, 3.0, (20, 20, 70, 60),
                                  (True, True, True, True), False)
        tile_cut = EdgeMember("tile-cut", 1, .5, 5.0, (12, 12, 59, 62),
                              (True, True, False, True), False)
        baseline = (16, 16, 65, 55)
        result = fuse_frozen_cluster(
            FrozenCluster(1, .6, baseline, (anchor, tile_visible, tile_cut)), (100, 100))
        self.assertEqual(result.xyxy, (16, 16, 67.5, 55))
        self.assertEqual(result.recomputed_edges, ("right",))
        self.assertEqual(result.edge_observation_counts, (3, 3, 2, 3))
        self.assertEqual(result.anchor_fallback_edges, ())

    def test_out_of_bounds_reversal_and_class_mismatch_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "out-of-image"):
            fuse_frozen_cluster(FrozenCluster(1, .8, (0, 1, 10, 10), (
                EdgeMember("bad", 1, .8, 1, (-1, 1, 10, 10), (True,) * 4),)), (100, 100))
        with self.assertRaisesRegex(ValueError, "reversed or zero-area"):
            fuse_frozen_cluster(FrozenCluster(1, .8, (9, 1, 10, 10), (
                EdgeMember("bad", 1, .8, 1, (10, 1, 9, 10), (True,) * 4),)), (100, 100))
        with self.assertRaisesRegex(ValueError, "class mismatch"):
            fuse_frozen_cluster(FrozenCluster(1, .8, (1, 1, 10, 10), (
                EdgeMember("wrong-class", 2, .8, 1, (1, 1, 10, 10), (True,) * 4),)), (100, 100))

    def test_fused_boundary_reversal_fails_fast(self):
        left = EdgeMember("left", 1, .9, 1.0, (70, 10, 80, 50),
                          (True, True, False, True), False)
        right = EdgeMember("right", 1, .9, 1.0, (20, 10, 60, 50),
                           (False, True, True, True), False)
        with self.assertRaisesRegex(ValueError, "reversed or collapsed"):
            fuse_frozen_cluster(FrozenCluster(1, .8, (20, 10, 80, 50), (left, right)), (100, 100))


if __name__ == "__main__":
    unittest.main()
