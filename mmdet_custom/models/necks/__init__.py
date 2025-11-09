from .channel_mapper_baseline import *
from .channel_mapper_mix_feat_baseline import * 
# from .extra_attention import *
from .prompting_decoder import * 
from .mixfeat_channel_mapper import * 
from .addbaseline_channel_mapper import * 
from .scarf import RGBT_Scarf
from .scarf_noresize import RGBT_Scarf_noresize
from .scarf_next import RGBT_Scarf_Next  # 2024.7.20 
from .scarf_next2 import RGBT_Scarf_Next2  # 2024.7.21
from .scarf_unimodal_adapter import RGBT_Scarf_Unimodal_Adapter # 2024.7.22
from .scarf_modal_discrepancy_eliminator import RGBT_Scarf_Modal_Discrepancy_Eliminator # 2024.7.23
from .scarf_bimodal_adapter import RGBT_Scarf_Bimodal_Adapter  # 2024.7.24
from .scarf_modal_discrepancy_eliminator_v2 import RGBT_Scarf_Modal_Discrepancy_Eliminator_V2  # 2024.7.25
from .scarf_backbone_helper import RGBT_Scarf_Backbone_Helper # 2024.7.25
from .scarf_backbone_helper_ConvNextBlock import RGBT_Scarf_Backbone_Helper_ConvNextBlock
from .modality_agnostic_fusion import RGBT_ModalityAgnosticFusion
from .modality_agnostic_fusion_aux import RGBT_ModalityAgnosticFusionAux
from .modality_agnostic_fusion_minus import RGBT_ModalityAgnosticFusionMinus  # 剔除lowest level feature process but got worse performance
from .modality_agnostic_fusion_aux2 import RGBT_ModalityAgnosticFusionAux2 # type: ignore
from .modality_agnostic_fusion2 import RGBT_ModalityAgnosticFusion2
from .modality_agnostic_fusion3 import RGBT_ModalityAgnosticFusion3
from .modality_agnostic_fusion4 import RGBT_ModalityAgnosticFusion4
from .maf import RGBT_MAFNeck
from .scarf_varient2 import RGBT_Scarf_Varient2
from .rgbt_channel_mapper import RGBT_ChannelMapper
__all__= [
    'RGBT_ChannelMapperBaseline',
    "RGBT_HierarchicalPromptingDecoder",
    "RGBT_ChannelMapperMixFeatBaseline",
    "RGBT_MixFeatChannelMapper" , 
    "RGBT_AddBaselineChannelMapper" , 
    "RGBT_Scarf",
    "RGBT_Scarf_noresize" , 
    "RGBT_Scarf_Next" , 
    "RGBT_Scarf_Next2" , 
    "RGBT_Scarf_Unimodal_Adapter" , 
    "RGBT_Scarf_Bimodal_Adapter" , 
    "RGBT_Scarf_Modal_Discrepancy_Eliminator" , 
    "RGBT_Scarf_Modal_Discrepancy_Eliminator_V2" , 
    "RGBT_Scarf_Backbone_Helper" , 
    "RGBT_Scarf_Backbone_Helper_ConvNextBlock" , 
    'RGBT_ModalityAgnosticFusion' , 
    'RGBT_ModalityAgnosticFusionAux' ,
    'RGBT_ModalityAgnosticFusionMinus' ,
    'RGBT_ModalityAgnosticFusionAux2' , # aux分 SA独立优化group-auxq
    'RGBT_ModalityAgnosticFusion2' , 
    'RGBT_ModalityAgnosticFusion3' , 
    'RGBT_ModalityAgnosticFusion4', 
    'RGBT_MAFNeck' , 
    "RGBT_ChannelMapper" , 
]