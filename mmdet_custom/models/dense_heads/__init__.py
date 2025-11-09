from .makima_head import MakimaHead
from .makima_head_2style import MakimaHead2
from .makima_head3 import MakimaHead3 # type: ignore  # 分组求loss
from .makima_head4 import MakimaHead4 # type: ignore  # 分组求loss且独立预测


__all__ = [
    'MakimaHead' ,
    'MakimaHead2',
    'MakimaHead3',
    'MakimaHead4' ,
]