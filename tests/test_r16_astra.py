"""Mechanism invariants for the independently implemented R16 association."""
import unittest
import numpy as np
from r16_astra_research import complete_clusters, hungarian_clusters


def candidate(source, x, identity):
    return [0,1,1,source,x,0,x+1,1,identity]


class AssociationTests(unittest.TestCase):
    def test_complete_link_rejects_transitive_bridge(self):
        a = np.array([candidate(i,x,i) for i,x in enumerate([0,.1,.2])],float)
        groups = complete_clusters(a,.8)
        self.assertEqual(sorted(map(len,groups)),[1,2])

    def test_source_exclusion_and_conservation(self):
        a = np.array([candidate(0,0,0),candidate(0,0,1),candidate(1,0,2)],float)
        for groups in [complete_clusters(a,.5),hungarian_clusters(a,.5,[1]*15)]:
            self.assertEqual(sorted(int(i) for g in groups for i in g),[0,1,2])
            self.assertEqual(sorted(map(len,groups)),[1,2])
            self.assertTrue(all(len(set(a[g,3]))==len(g) for g in groups))

    def test_assignment_resolves_two_object_collision(self):
        # The strongest first edge would strand the second incoming box.
        a = np.array([candidate(0,0,0),candidate(0,.2,1),
                      candidate(1,.05,2),candidate(1,-.1,3)],float)
        groups = hungarian_clusters(a,.6,[1]*15)
        self.assertEqual({frozenset(map(int,g)) for g in groups},
                         {frozenset([0,3]),frozenset([1,2])})


if __name__ == '__main__':
    unittest.main()
