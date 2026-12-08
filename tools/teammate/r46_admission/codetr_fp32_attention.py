"""FP32 deformable attention for the MMCV 1.5.0 CUDA wheel under Torch AMP."""
import torch
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.ops import MultiScaleDeformableAttention


@ATTENTION.register_module()
class FP32MultiScaleDeformableAttention(MultiScaleDeformableAttention):
    """Keep autocast enabled outside this module and retain FP32 model weights."""

    def forward(
        self, query, key=None, value=None, identity=None, query_pos=None,
        key_padding_mask=None, reference_points=None, spatial_shapes=None,
        level_start_index=None, **kwargs
    ):
        if self.value_proj.weight.dtype != torch.float32:
            raise TypeError("The FP32 attention adapter requires FP32 parameters under Torch AMP.")

        with torch.cuda.amp.autocast(enabled=False):
            output = super().forward(
                query.float(),
                key=None if key is None else key.float(),
                value=None if value is None else value.float(),
                identity=None if identity is None else identity.float(),
                query_pos=None if query_pos is None else query_pos.float(),
                key_padding_mask=key_padding_mask,
                reference_points=None if reference_points is None else reference_points.float(),
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                **kwargs
            )
        return output.to(dtype=query.dtype)
