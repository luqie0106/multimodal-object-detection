"""R9-B fixed CPU fusion rules. No fitting, data access or model inference."""
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms


def fuse_rows(yolo_views, weights, rt_rows, *, rt_weight=1., nms_iou=.7):
    cleaned = nms(rt_rows, nms_iou)
    return submit(fuse([*yolo_views, cleaned], .75, [*weights, rt_weight]), 0)
