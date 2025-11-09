import random
import mmcv
from mmcv.transforms import BaseTransform, TRANSFORMS
import numpy as np
import cv2
import torch 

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
class RGB_to_Gray(BaseTransform):
    def __init__(self , is_BGR = True):
        super().__init__()
        self.is_BGR = is_BGR

    def transform(self, results: dict) -> dict:
        v_img = results['visible_img']
        
        if self.is_BGR :
            v_img = cv2.cvtColor(v_img, cv2.COLOR_BGR2GRAY)
            v_img = cv2.cvtColor(v_img, cv2.COLOR_GRAY2BGR) # 输入是和输出格式一致
        else :  # 按照rgb处理
            v_img = cv2.cvtColor(v_img, cv2.COLOR_RGB2GRAY)
            v_img = cv2.cvtColor(v_img, cv2.COLOR_GRAY2RGB) # 输入是和输出格式一致
        results["visible_img"] = v_img
    
        return results
    

@TRANSFORMS.register_module()
class T_to_Pseudo(BaseTransform):
    
    COLOR_MAPS = [
            # cv2.COLORMAP_AUTUMN ,
            cv2.COLORMAP_BONE,
            cv2.COLORMAP_JET,
            # cv2.COLORMAP_WINTER , 
            # cv2.COLORMAP_RAINBOW,
            cv2.COLORMAP_OCEAN,
            # cv2.COLORMAP_SUMMER,
            # cv2.COLORMAP_SPRING,
            cv2.COLORMAP_COOL,
            # cv2.COLORMAP_HSV ,
            cv2.COLORMAP_PINK,
            # cv2.COLORMAP_HOT,
        ]
    def __init__(self, is_BGR=True):
        super().__init__()
        self.is_BGR = is_BGR
        self.weights = [1./len(T_to_Pseudo.COLOR_MAPS)] * len(T_to_Pseudo.COLOR_MAPS)  # 权重列表，总和应为1
        
    def transform(self, results: dict) -> dict:
        t_img = results.pop('infrared_img')
        colormap = random.choices(T_to_Pseudo.COLOR_MAPS ,  weights=self.weights, k=1)[0]
        if self.is_BGR :
            t_img = cv2.cvtColor(t_img, cv2.COLOR_RGB2GRAY)
            t_img = cv2.applyColorMap(t_img, colormap)  # 此时是BGR
        else : # 按照RGB处理
            grayscale_image = cv2.cvtColor(grayscale_image, cv2.COLOR_RGB2GRAY)
            pseudo_color_image = cv2.applyColorMap(grayscale_image, colormap)
            pseudo_color_image = cv2.cvtColor(pseudo_color_image, cv2.COLOR_BGR2RGB)  # 此时是RGB
        results['infrared_img'] = t_img
        return results