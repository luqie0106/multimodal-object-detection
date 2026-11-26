import unittest

from r7_f2_recipe import registration


class TestR7F2Recipe(unittest.TestCase):
    def test_pre_registers_replace_and_add_without_mutating_frozen_f1(self):
        recipe = registration()
        replace = recipe["variants"]["F2-replace"]["members"]
        add = recipe["variants"]["F2-add"]["members"]
        ids = recipe["r1_full_cache_ids"]
        replaced = [row for row in replace if row["source"] == "r1_full"]
        added = [row for row in add if row["source"] == "r1_full"]
        self.assertEqual([row["cache_id"] for row in replaced], ids)
        self.assertEqual([row["cache_id"] for row in added], ids)
        self.assertEqual([row["weight"] for row in replaced], [2.0, 1.0, 1.0, 0.5])
        self.assertEqual([row["weight"] for row in added], [2.0, 1.0, 1.0, 0.5])
        self.assertEqual(len(replace), 12)
        self.assertEqual(len(add), 16)
        self.assertEqual(recipe["variants"]["F2-replace"]["members"][0]["weight"], 0.5)
        self.assertIsNone(recipe["checkpoint_sha256"])


if __name__ == "__main__":
    unittest.main()
