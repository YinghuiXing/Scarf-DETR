

from mmengine.registry import OPTIMIZERS
from torch.distributed.optim import ZeroRedundancyOptimizer
from mmdet_custom.utils.util_distribution import ddp_factory   # noqa: F401,F403
from mmdet.core.optimizers import Lion, Adan


try:
    import apex
    OPTIMIZERS.register_module(apex.optimizers.FusedAdam)

    @OPTIMIZERS.register_module()
    class ZeroFusedAdamW(ZeroRedundancyOptimizer):
        def __init__(self, params, optimizer_class=apex.optimizers.FusedAdam, **kwargs):
            super().__init__(params[0]['params'],
                                optimizer_class=optimizer_class,
                                parameters_as_bucket_view=True,
                                **kwargs)
            for i in range(1, len(params)):
                self.add_param_group(params[i])
except:
    print("please install apex for fused_adamw")



@OPTIMIZERS.register_module()
class ZeroAdamW(ZeroRedundancyOptimizer):
    def __init__(self, params, optimizer_class=torch.optim.AdamW, **kwargs):
        super().__init__(params[0]['params'],
                            optimizer_class=optimizer_class,
                            parameters_as_bucket_view=True,
                            **kwargs)
        for i in range(1, len(params)):
            self.add_param_group(params[i])


@OPTIMIZERS.register_module()
class ZeroLion(ZeroRedundancyOptimizer):
    def __init__(self, params, optimizer_class=Lion, **kwargs):
        super().__init__(params[0]['params'],
                            optimizer_class=optimizer_class,
                            parameters_as_bucket_view=True,
                            **kwargs)
        for i in range(1, len(params)):
            self.add_param_group(params[i])


@OPTIMIZERS.register_module()
class ZeroAdan(ZeroRedundancyOptimizer):
    def __init__(self, params, optimizer_class=Adan, **kwargs):
        super().__init__(params[0]['params'],
                            optimizer_class=optimizer_class,
                            parameters_as_bucket_view=True,
                            **kwargs)
        for i in range(1, len(params)):
            self.add_param_group(params[i])

