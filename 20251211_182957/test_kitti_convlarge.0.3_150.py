batch_size = 1
batchsize_per_gpu = 2
cudnn_benchmark = True
data_basic = dict(
    canonical_space=dict(focal_length=1000.0, img_size=(
        512,
        960,
    )),
    clip_depth_range=(
        0.9,
        150,
    ),
    crop_size=(
        512,
        1088,
    ),
    depth_normalize=(
        0.3,
        150,
    ),
    depth_range=(
        0,
        1,
    ))
distributed = False
load_from = './weight/convlarge_hourglass_0.3_150_step750k_v1.1.pth'
log_file = './show_dirs\\test_kitti_convlarge.0.3_150\\20251211_182957\\20251211_182957.log'
mldb_info = dict(
    NYU=dict(
        data_root='nyu',
        mldb_root='/mnt/nas/share/home/xugk/data/',
        test_annotations_path='nyu/test_annotation.json'),
    checkpoint=dict(
        convnext_base='convnext/convnext_base_22k_1k_384.pth',
        convnext_large='convnext/convnext_large_22k_1k_384.pth',
        convnext_small='convnext/convnext_small_22k_1k_384.pth',
        convnext_tiny='convnext/convnext_tiny_22k_1k_384.pth',
        mldb_root='/mnt/nas/share/home/xugk/ckpt',
        vit_giant2_reg='vit/dinov2_vitg14_reg4_pretrain.pth',
        vit_large='vit/dinov2_vitl14_pretrain.pth',
        vit_large_reg='vit/dinov2_vitl14_reg4_pretrain.pth',
        vit_small_reg='vit/dinov2_vits14_reg4_pretrain.pth'))
model = dict(
    backbone=dict(
        checkpoint=
        '/mnt/nas/share/home/xugk/ckpt/convnext/convnext_large_22k_1k_384.pth',
        drop_path_rate=0.4,
        in_22k=True,
        layer_scale_init_value=1.0,
        out_channels=[
            192,
            384,
            768,
            1536,
        ],
        out_indices=[
            0,
            1,
            2,
            3,
        ],
        prefix='backbones.',
        pretrained=False,
        type='convnext_large'),
    decode_head=dict(
        decoder_channel=[
            128,
            128,
            256,
            512,
        ],
        in_channels=[
            192,
            384,
            768,
            1536,
        ],
        prefix='decode_heads.',
        type='HourglassDecoder'),
    type='DensePredModel')
show_dir = './show_dirs\\test_kitti_convlarge.0.3_150\\20251211_182957'
test_metrics = [
    'abs_rel',
    'rmse',
    'silog',
    'delta1',
    'delta2',
    'delta3',
    'rmse_log',
    'log10',
    'sq_rel',
]
thread_per_gpu = 4
