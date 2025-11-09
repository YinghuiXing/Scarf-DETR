import random
import mmcv
from mmcv.transforms import BaseTransform, TRANSFORMS
import numpy as np


@TRANSFORMS.register_module()
class SplitRGBT(BaseTransform):
    def __init__(self):
        super().__init__()
    def transform(self, results: dict) -> dict:
        img = results.pop('img')
        assert img.shape[-1] == 6 , "Wrong RGBT shape"
        rgb = img[:,:,:3]
        t = img[:,:,3:]
        results['visible_img'] = rgb
        results['infrared_img'] = t
        return results

