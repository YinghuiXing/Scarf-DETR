
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29510 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/work3/flir/aligndetr/fusion_decoder.py\
#  1\
#  --work-dir /data/yangshuo/work/work_dir/20251022/flir/fd-test/


# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29501 \
#   bash /data/yangshuo/work/tools/dist_train.sh \
#  /data/yangshuo/work/configs/work3/flir/aligndetr/fusion_decoder2.py\
#  4\
#  --work-dir /data/yangshuo/work/work_dir/20251104/flir/fd2-nodynloss/

# # vis test
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=29501 bash /data/yangshuo/work/tools/dist_test.sh \
 /data/yangshuo/work/configs/work3/flir/aligndetr/fusion_decoder2.py\
 /data/yangshuo/work/work_dir/20251104/flir/fd2-nodynloss/epoch_12.pth\
 4\
 --work-dir /data/yangshuo/work/work_dir/20251104/flir/fd2-nodynloss-inf/




