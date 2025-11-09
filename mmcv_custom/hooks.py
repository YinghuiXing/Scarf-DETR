from mmengine.hooks import Hook
from mmengine.registry import HOOKS
import torch

@HOOKS.register_module()
class ZeroHook(Hook):
    def __init__(self, interval):
        self.interval = interval

    def after_epoch(self, runner):
        runner.optimizer.consolidate_state_dict(to=0)

    def after_train_iter(self, runner):
        if self.every_n_iters(runner, self.interval):
            runner.optimizer.consolidate_state_dict(to=0)


@HOOKS.register_module()
class ToBFloat16Hook(Hook):

    def to_type(self, runner, name, type):
        if hasattr(runner.model.module, name):
            getattr(runner.model.module, name).to(type)
            runner.model.module.fp16_enabled = False
            print(f"Set: {name} to {type}")

    def before_run(self, runner):
        self.to_type(runner, 'backbone', torch.bfloat16)
        self.to_type(runner, 'decode_head', torch.float32)
        self.to_type(runner, 'neck', torch.float32)
        self.to_type(runner, 'rpn_head', torch.float32)
        self.to_type(runner, 'roi_head', torch.float32)


@HOOKS.register_module()
class ToFloat16Hook(Hook):

    def to_type(self, runner, name, type):
        if hasattr(runner.model.module, name):
            getattr(runner.model.module, name).to(type)
            runner.model.module.fp16_enabled = True   # 原来是false
            print(f"Set: {name} to {type}")

    def before_run(self, runner):
        self.to_type(runner, 'backbone', torch.float16)
        self.to_type(runner, 'neck', torch.float32)
        self.to_type(runner, 'rpn_head', torch.float32)
        self.to_type(runner, 'roi_head', torch.float32)
        
        # all set to float16
        # self.to_type(runner, 'neck', torch.float16)
        # self.to_type(runner, 'rpn_head', torch.float16)
        # self.to_type(runner, 'roi_head', torch.float16)