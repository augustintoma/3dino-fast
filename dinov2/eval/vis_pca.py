# Author: Tony Xu
#
# This code is licensed under the CC BY-NC-ND 4.0 license
# found in the LICENSE file in the root directory of this source tree.

from concurrent.futures import ThreadPoolExecutor
import os
import torch
import numpy as np
from dinov2.eval.setup import setup_and_build_model_3d
import argparse
from monai.transforms import (
    Compose, LoadImage, ScaleIntensityRangePercentiles, Lambda, CropForeground, Resize, Identity
)
from monai.inferers import sliding_window_inference
import nibabel


# Set random seed for reproducibility
torch.manual_seed(42)


def get_args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file",
        type=str,
        help="Model configuration file",
    )
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        help="Pretrained model weights",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        type=str,
        help="Output directory to write results and logs",
    )
    parser.add_argument(
        "--image-path",
        default="",
        type=str,
        help="Path to image to visualize",
    )
    parser.add_argument(
        "--opts",
        help="Extra configuration options",
        default=[],
        nargs="+",
    )
    parser.add_argument(
        "--cache-dir",
        help="Cache directory (not needed)",
        default=None
    )
    parser.add_argument(
        "--vis-type",
        help="Type of visualization to perform",
        type=str,
        default='pca'
    )
    parser.add_argument(
        "--input-type",
        help="Type of input to use for visualization",
        type=str,
        default='full_image'
    )
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Save uncompressed .nii files instead of gzip-compressed .nii.gz for faster I/O",
    )

    return parser


def get_pca_feat_vector(
    tensor_input=None,
    feature_size=1024,
    img_shape=(512, 512, 512),
    patch_size=(16, 16, 16),
    n_components=10,
):
    patch_num = tuple(img_shape[i] // patch_size[i] for i in range(3))
    print("Patch Number:", patch_num)
    return_numpy = False
    if tensor_input is None:
        tensor_input = torch.randn(*patch_num, feature_size)
    elif isinstance(tensor_input, np.ndarray):
        return_numpy = True
        tensor_input = torch.from_numpy(tensor_input)

    # Reshape to (N_patches, feature_size) and run PCA directly on tensor_input.device (GPU if CUDA)
    reshaped_input = tensor_input.reshape(-1, feature_size).float()
    q = min(n_components, reshaped_input.shape[0], reshaped_input.shape[1])
    q_oversampled = min(q + 8, reshaped_input.shape[0], reshaped_input.shape[1])
    mean = reshaped_input.mean(dim=0, keepdim=True)
    centered = reshaped_input - mean
    _, _, v = torch.pca_lowrank(centered, q=q_oversampled, center=False, niter=4)
    v = v[:, :q]

    # Match sklearn deterministic sign convention using max-abs entry per principal component
    max_abs_idx = v.abs().argmax(dim=0)
    signs = torch.sign(v[max_abs_idx, torch.arange(q, device=v.device)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    v = v * signs.unsqueeze(0)

    pca_feat_vector = (centered @ v).reshape(*patch_num, q)
    print("PCA Feature Vector Shape:", tuple(pca_feat_vector.shape))

    vmin = pca_feat_vector.min()
    vmax = pca_feat_vector.max()
    pca_feat_vector = (pca_feat_vector - vmin) / (vmax - vmin).clamp(min=1e-8)
    print(pca_feat_vector.max().item(), pca_feat_vector.min().item())

    if return_numpy:
        return pca_feat_vector.cpu().numpy(), patch_num
    return pca_feat_vector, patch_num


@torch.inference_mode()
def visualize(args):
    # get pretrained model
    model, autocast_dtype = setup_and_build_model_3d(args)

    def random_select_time(x):
        # if time axis exists, select random time slice
        if x.shape[0] > 1:
            t = torch.randint(0, x.shape[0] - 1).item()
            x = x[t:t + 1]
        return x

    if args.input_type == 'resize':
        resize_transform = Resize((96, 96, 96))
    else:
        resize_transform = Identity()

    data_transform = Compose(
        [
            LoadImage(ensure_channel_first=True),
            Lambda(func=random_select_time),
            Lambda(func=lambda x: torch.nan_to_num(x, torch.nanmean(x).item())),  # replace NaNs with mean
            ScaleIntensityRangePercentiles(lower=0.05, upper=99.95, b_min=-1, b_max=1, clip=True),
            CropForeground(select_fn=lambda x: x > -1, k_divisible=16),
            resize_transform,
        ]
    )

    # load image
    img = data_transform(args.image_path)

    def model_forward(x):
        with torch.cuda.amp.autocast(dtype=autocast_dtype):
            if args.vis_type == 'pca':
                output = model.get_intermediate_layers(x, reshape=True)[0]
            elif args.vis_type == 'mhsa':
                output = model.get_self_attention(x, reshape=True)
            else:
                raise ValueError(f'Unknown vis_type {args.vis_type}')
        return output

    # get volume of mhsa or pca, resize to original image size with interpolation on GPU
    img = img.cuda()
    if args.input_type == 'full_image' or args.input_type == 'resize':
        output = model_forward(img.unsqueeze(0))
    elif args.input_type == 'sliding_window':
        output = sliding_window_inference(img.unsqueeze(0), (96, 96, 96), 4, model_forward, overlap=0.)
    else:
        raise ValueError(f'Unknown input_type {args.input_type}')

    # get PCA directly on GPU
    if args.vis_type == 'pca':
        tokens = output[0].permute(1, 2, 3, 0).contiguous()  # (H_p, W_p, D_p, C) on GPU
        pca_feat_vector, patch_num = get_pca_feat_vector(
            tokens, feature_size=tokens.shape[-1], img_shape=img.shape[1:], patch_size=(16, 16, 16)
        )
        vis_volume = torch.nn.functional.interpolate(
            pca_feat_vector.permute(3, 0, 1, 2).unsqueeze(0),
            size=img.shape[1:],
            mode="nearest",
        ).squeeze(0).cpu().numpy()

    # get MHSA interpolation directly on GPU
    elif args.vis_type == 'mhsa':
        vis_volume = torch.nn.functional.interpolate(
            output.float(),
            size=img.shape[1:],
            mode="nearest",
        ).squeeze(0).cpu().numpy()

    else:
        raise ValueError(f'Unknown vis_type {args.vis_type}')

    os.makedirs(args.output_dir, exist_ok=True)
    ext = "nii" if args.uncompressed else "nii.gz"
    affine = img.meta['affine']

    def _save_nifti(vol_and_path):
        vol, out_path = vol_and_path
        nibabel.save(nibabel.Nifti1Image(vol, affine=affine), out_path)

    save_jobs = [
        (vis_volume[h], f"{args.output_dir}/nifti_{h}.{ext}") for h in range(vis_volume.shape[0])
    ]
    save_jobs.append((img.cpu().numpy()[0], f"{args.output_dir}/orig.{ext}"))

    # Parallelize NIfTI serialization & gzip compression across threads
    with ThreadPoolExecutor(max_workers=min(8, len(save_jobs))) as pool:
        list(pool.map(_save_nifti, save_jobs))


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    visualize(args)
