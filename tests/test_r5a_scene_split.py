import unittest

from r5a_scene_split import assign_groups


class SceneSplitTests(unittest.TestCase):
    def test_assignment_is_deterministic_and_keeps_components_intact(self):
        groups = {}
        sizes = [180, 33, 28, 24, 24, 22, *([1] * 390)]
        for index, size in enumerate(sizes):
            for frame in range(size):
                groups[f"image_{index}_{frame}"] = f"scene_{index}"

        first = assign_groups(groups)
        second = assign_groups(groups)

        self.assertEqual(first, second)
        self.assertEqual(sorted(stem for stems in first.values() for stem in stems), sorted(groups))
        role_by_stem = {stem: role for role, stems in first.items() for stem in stems}
        for group_id in set(groups.values()):
            roles = {role_by_stem[stem] for stem, group in groups.items() if group == group_id}
            self.assertEqual(len(roles), 1)


if __name__ == "__main__":
    unittest.main()
