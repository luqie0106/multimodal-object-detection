import unittest
from types import SimpleNamespace
from r12_rf_export_recovery import convert_detections


def det(box, cls=0, score=.5):
    return SimpleNamespace(xyxy=[box], class_id=[cls], confidence=[score])


class ExportTests(unittest.TestCase):
    def test_clips_original_nonsquare_coordinates(self):
        b=convert_detections(det([-20,40,900,500]),800,400)[0]
        self.assertEqual(b.xywh, (.5,.55,1.,.9))

    def test_clipped_and_original_zero_area_are_dropped(self):
        for xyxy in ([810,0,900,20],[0,20,10,20],[0,-5,10,0]):
            self.assertEqual(convert_detections(det(xyxy),800,400),[])

    def test_bad_values_still_fail(self):
        for xyxy,category,confidence in [([2,0,1,2],0,.5),([0,0,2,2],13,.5),([0,0,2,2],.5,.5),([0,0,2,2],0,1.1),([0,0,float('nan'),2],0,.5)]:
            with self.assertRaises(ValueError): convert_detections(det(xyxy,category,confidence),10,10)

    def test_reserved_slot_removed_and_interior_unchanged(self):
        self.assertEqual(convert_detections(det([1,1,2,2],12),10,10),[])
        self.assertEqual(convert_detections(det([1,2,3,6]),10,10)[0].xywh,(.2,.4,.2,.4))

if __name__=='__main__': unittest.main()
