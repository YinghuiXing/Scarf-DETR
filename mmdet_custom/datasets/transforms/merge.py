import random
import mmcv
from mmcv.transforms import BaseTransform, TRANSFORMS
import numpy as np


# @TRANSFORMS.register_module()
# class MergeRGBT(BaseTransform):
#     def __init__(self):
#         super().__init__()
#     def transform(self, results: dict) -> dict:
#         v_img = results.pop('visible_img')
#         t_img = results.pop('infrared_img')
#         assert v_img.shape[:2] == t_img.shape[:2], "Image dimensions must match"
#         merge = np.concatenate((v_img, t_img), axis=-1)
#         results['img'] = merge
#         return results


@TRANSFORMS.register_module()
class MergeRGBT(BaseTransform):
    def __init__(self, drop_probability=0.2,  drop_weights=[0.5 ,0.5]):
        super().__init__()
        self.drop_probability = drop_probability
        self.drop_weights = drop_weights

    def transform(self, results: dict) -> dict:
        v_img = results.pop('visible_img')
        t_img = results.pop('infrared_img')
        
        assert v_img.shape[:2] == t_img.shape[:2], "Image dimensions must match"
        seed = random.random()
        # Randomly decide whether to drop a modality
        if seed < self.drop_probability: # start to drop
            # Use random.choices to decide which modality to drop
            modality_to_drop = random.choices(
                population=['visible', 'infrared'],
                weights=self.drop_weights,
                k=1
            )[0]

            if modality_to_drop == 'infrared':
                # Drop infrared_img modality
                merge = v_img
            else:
                # Drop visible_img modality
                merge = t_img
        else: # Keep both modalities
            merge = np.concatenate((v_img, t_img), axis=-1)
        
        # Ensure 'merge' is a 3-channel or 6-channel image
        if len(merge.shape) == 3 and merge.shape[-1] == 3:
            # If merge is already a 3-channel image, just assign to 'img'
            results['img'] = merge
            results['modality_flag'] = False 
        elif len(merge.shape) == 3 and merge.shape[-1] == 6:
            # If merge is a 6-channel image, keep it as is
            results['img'] = merge
            results['modality_flag'] = True
        else:
            raise ValueError("Unexpected number of channels in merged image")
        
        return results
    
    


@TRANSFORMS.register_module()
class MergeRGBT2(BaseTransform):
    '''
        不会直接动vis和tir两个图片
        而是依据概率向results添加modality_flag
        modality_flag=True  表示不丢失模态
        modality_flag=False 表示丢失模态  但是是一种伪丢失 会指导modality_dropout_collate将图片拼接在bs维度上
    '''
    def __init__(self, drop_probability=0.2):
        super().__init__()
        self.drop_probability = drop_probability

    def transform(self, results: dict) -> dict:
        v_img = results.pop('visible_img')
        t_img = results.pop('infrared_img')
        
        
        seed = random.random()
        # Randomly decide whether to drop a modality
        if seed < self.drop_probability: # start to drop
            results['modality_flag'] = False 
        else: # Keep both modalities
            results['modality_flag'] = True
        merge = np.concatenate((v_img, t_img), axis=-1)  # 拼成6通道
        results['img'] = merge
        
        return results