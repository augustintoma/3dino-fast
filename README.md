# A generalizable 3D framework and model for self-supervised learning in medical imaging

***npj Digital Medicine (2025)***

<img src="assets/3dino_logo.png" alt="3DINO logo" width="200px"/>

Tony Xu, 
Sepehr Hosseini, 
Chris Anderson, 
Anthony Rinaldi, 
Rahul G. Krishnan, 
Anne Martel,
Maged Goubran

[Paper](https://doi.org/10.1038/s41746-025-02035-w) | [Preprint](https://arxiv.org/abs/2501.11755) | [HF Weights](https://huggingface.co/AICONSlab/3DINO-ViT)

This codebase contains PyTorch code and our 3DINO-ViT pretrained model for the 3DINO self-supervised framework for training networks on unlabled 3D medical images, developed at Sunnybrook Research Institute.   

**Abstract:** Current self-supervised learning methods for 3D medical imaging rely on simple pretext formulations and organ- or modality-specific datasets, limiting their generalizability and scalability. We present 3DINO, a cutting-edge SSL method adapted to 3D datasets, and use it to pretrain 3DINO-ViT: a general-purpose medical imaging model, on an exceptionally large, multimodal, and multi-organ dataset of ~100,000 3D medical imaging scans from over 10 organs. We validate 3DINO-ViT using extensive experiments on numerous medical imaging segmentation and classification tasks. Our results demonstrate that 3DINO-ViT generalizes across modalities and organs, including out-of-distribution tasks and datasets, outperforming state-of-the-art methods on the majority of evaluation metrics and labeled dataset sizes. Our 3DINO framework and 3DINO-ViT will be made available to enable research on 3D foundation models or further finetuning for a wide range of medical imaging applications.  

![Gif of 3DINO PCA visualization on brain MRI](assets/pca_example.gif)

## Installation

3DINO code runs on Python 3.9. Clone the codebase, then use the provided `requirements.txt` file and [pip](https://pip.pypa.io/en/stable/getting-started/) to install the necessary libraries for this repo:

```shell
pip install -r requirements.txt
```

For faster gzip reads, install `isal` with `pip install isal`. To read DICOM series, install `itk` or `pydicom`. NIfTI inputs require neither DICOM reader.

## 3DINO-ViT Model

The 3DINO-ViT pretrained weights are now available for download on [HuggingFace](https://huggingface.co/AICONSlab/3DINO-ViT)! 

A barebones example for loading the pretrained network and applying it to an image to extract a feature vector representation is provided in [this notebook](notebooks/basic_model_use.ipynb).

## Pretraining

We provide code to pretrain 3DINO on general 3D medical imaging datasets. We use [MONAI](https://monai.io/) for data loading, so any format that can be loaded by the [LoadImage](https://docs.monai.io/en/stable/transforms.html#loadimage) transform can be used.
Datasets that we pretrained on can be found in the paper.

### Pretraining Dataset

Datasets should be formatted as a list of dictionaries with the following format. 
The `image` key should point to the path of the image file, the `shape` key should contain the shape of the image (e.g. when calling `loaded_img.shape`), and the `spacing` key should contain the voxel spacing of the image in arbitrary units (but consistent per image).
The `shape` and `spacing` keys are needed for 3D random resized cropping.  

```python
[
    {
        "image": "path/to/image1.nii.gz",
        "shape": [128, 128, 64],
        "spacing": [0.5, 0.5, 1.0],
    },
    {
        "image": "path/to/image2.nii.gz",
        "shape": [256, 256, 128],
        "spacing": [0.7, 0.7, 1.0],
    },
    ...
]
```

Save this as a JSON file, and adjust `dataset_path` in the config file to point to this JSON file.

### Standard Pretraining

Standard pretraining can be run using the following command for a single node with 4 A100-80GB GPUs:

```shell
PYTHONPATH=. python -m torch.distributed.launch --nproc_per_node 4 --master_port 29501 dinov2/train/train3d.py \
  --config-file 'dinov2/configs/ssl3d_default_config.yaml' \
  --output-dir 'path/to/output_dir' \
  --cache-dir 'path/to/cache_dir' 
```

The `cache-dir` argument is used for MONAI [CacheNTransDataset](https://docs.monai.io/en/stable/data.html#cachentransdataset) caching.
This dataset saves images after a few preprocessing transforms to disk (potentially in a faster temporary storage system if training on a SLURM cluster).
Omitting `--cache-dir` uses the cache setting from the YAML file. Pass `--cache-dir None` to disable caching for a run.
Pretraining for 125000 iterations with a ViT-Large took approximately 10 days on 4 A100-80GB GPUs.

Training checkpoints follow `train.saveckp_freq` in epochs. Both shipped configurations save every 3,750 iterations. Standard pretraining also saves the teacher weights in the `eval` folder every 12,500 iterations.

### Pre-building the cache

The first time a volume is used, it is decompressed, intensity-scaled, cropped to its foreground and written to `cache-dir`.
When this happens inside the training job, the GPUs wait while the data loader workers do that work, and no iteration is logged until a worker has finished a whole batch.
The cache can instead be built beforehand, on CPU only:

```shell
PYTHONPATH=. python dinov2/data/precache3d.py \
  --config-file 'dinov2/configs/ssl3d_default_config.yaml' \
  --cache-dir 'path/to/cache_dir' \
  --num-workers 32
```

The script uses the same transforms and cache file names as training, so a training run with the same `cache-dir` reads the prepared files.
Volumes that are already cached are skipped, so the script can be interrupted and re-run.
Volumes that fail to load are listed at the end (and written to `--failures-file` if given), and the exit code is then non-zero; this includes a volume whose worker process dies, for example for lack of memory.
To spread the work over several jobs that share the cache directory, give each one a different `--shard-index` out of `--num-shards`.
Each worker processes one volume at a time, the largest volumes first; a 512x512x300 volume needs about 0.8 GB of memory while it is processed.

A cache file is written in a staging directory inside `cache-dir` (`.precache-*`) and only gets its name once it is complete.
The script never replaces or removes a file that has the name of a cache file: several runs, and a training job, can use the same `cache-dir` at the same time, and the file that is there first stays.
An empty or truncated file under the name of a cache file is reported as a failure and left alone; delete it and run again.
Of a 4D volume one randomly chosen frame is cached; `--seed` makes that choice reproducible.

For `.nii` and `.nii.gz` volumes the cached preprocessing is computed by `dinov2/data/fast_preprocess.py`, which returns what the original chain of MONAI transforms returns (the same voxels bit for bit, the same metadata) in a fraction of the time; other formats go through the original transforms.
This also applies when the cache is built during training instead of beforehand.
Decompression is faster with the optional `isal` package installed.

A datalist entry can also point to a directory that holds one DICOM series (one file per slice).
MONAI reads it with `itk` if that package is installed, and the same single-pass preprocessing is applied to the volume the reader returns.
Without `itk` MONAI uses `pydicom`, which works but takes several times longer to read a series.
`shape` and `spacing` of such an entry follow the loaded volume: columns, rows, slices.

`tools/precache_3d.py --mode monai` accepts a datalist directly and calls the same CPU builder.
Use `--num-readers` to set its worker count. It preserves existing cache files unless you pass `--no-skip-existing`.

Use `--mode fast-npy` for sharded NumPy arrays. Pass the resulting `precached_datalist.json` to training as `train.dataset_path`.
This mode also supports segmentation and classification (`--task`), GPU transforms (`--device`), and half-size image files (`--dtype float16`).
For segmentation, rebuild manifests made before the affine resampling fix. Rerunning the builder writes new arrays on the image's voxel grid and updates the manifest.

### Measuring how fast the storage delivers the cache

Every sample that training uses is one cache file of tens to hundreds of MB: when the cache is on slow storage, a network mount for example, the GPUs wait for these files.
`tools/benchmark_read_throughput.py` measures how many bytes per second the storage delivers while 1, 4, 16 and 64 files are read at the same time (20 seconds each, no GPU needed).
It is given the cache directory, or a datalist, for which it also estimates the size of all entries and the hours that one pass over them takes:

```shell
python tools/benchmark_read_throughput.py 'path/to/cache_dir'
python tools/benchmark_read_throughput.py 'path/to/precached_datalist.json' --streams 8 32 --cold
```

The summary names the number of parallel readers that was fastest and the number of files per second that its rate amounts to.
Training cannot read more samples per second than that from this storage: if it is far below what the GPUs consume (their batch size together, divided by the seconds of an iteration that does not wait for data), training is storage-bound.
Files that were read before, by an earlier run or by training, may be served from memory and look faster than the storage is; `--cold` asks the kernel to drop each file from memory before it is read.

### Training from slow storage with a small local disk

Pretraining reads one cache file per sample, picked at random from the whole dataset.
When the cache is on storage that is slow to read (a mounted bucket, a network file system) and the local SSD is too small to hold it, every sample is a cold read and the GPUs wait for the storage.
For that case, set `train.local_window.dir` to a directory on the local disk:

```shell
PYTHONPATH=. python -m torch.distributed.launch --nproc_per_node 4 --master_port 29501 dinov2/train/train3d.py \
  --config-file 'dinov2/configs/ssl3d_default_config.yaml' \
  --output-dir 'path/to/output_dir' \
  --cache-dir 'path/to/cache_dir' \
  train.local_window.dir='/mnt/local_ssd/3dino_window'
```

Training then keeps a part of the cache, the window, in that directory and draws only volumes that are in it:

- A copier process, which the first training process of a machine starts, copies the cache to the window in chunks of volumes. It reads every file once, from start to end, `train.local_window.threads` files at a time.
- The data loader workers read the local copies. Training waits for the first chunk and never for the copier after that: it keeps drawing from what is there.
- When the window is full (`train.local_window.budget_gb`; by default 90% of the free space), the oldest chunk whose volumes were used at least `train.local_window.reuse` times makes room for the next one. After the last chunk the copier starts over, in another order.

The storage is then read once per pass, at the speed it has for whole files, instead of once per sample.
How often a volume is used while it is in the window follows from the two speeds: if the GPUs consume samples 16 times faster than the storage delivers volumes, a volume is used about 16 times, with other random crops each time, before it leaves.
The copier logs that number every minute, with its copy speed and the size of the window.

What this changes for training: a batch is drawn from the volumes in the window instead of the whole dataset, the uses of a volume are close together in time, and the order of the samples depends on timing, so two runs do not see the same sequence.
A higher `reuse` reads less from the storage. Without `train.local_window.dir` every sample is read from the cache, as before.

The cache has to exist before (see above): the copier copies cache files, it does not build them. Both kinds of cache work, the `.pt` files of `cache-dir` and the `.npy` files of a `precached_datalist.json`.
A copy gets its name when it is complete, and a volume whose copy is not in the window is read from the cache, so training reads the same data whatever the copier does.
The window directory belongs to the copier, which removes what it finds there.

To fill the window before training starts:

```shell
PYTHONPATH=. python dinov2/data/local_window.py \
  --config-file 'dinov2/configs/ssl3d_default_config.yaml' \
  --cache-dir 'path/to/cache_dir' \
  --exit-when-full \
  train.local_window.dir='/mnt/local_ssd/3dino_window'
```

Without `--exit-when-full` the script keeps the window rolling like the copier of a training job does; a training job that finds a copier at work uses it.

### Several training samples per loaded volume

To make a training sample, a data loader worker reads the whole cached volume, converts it to float32, and then cuts out and resizes the crops.
For a large volume most of that time goes into the first part: on one core, a 512x512x300 float16 volume takes about 0.17 s to read and convert, and 0.05 s to crop.

`train.crop_sets_per_volume=4` makes four training samples from every volume a worker loads.
The worker still loads a batch of volumes, and makes four batches from it, each with one random set of crops of every volume, so a batch holds as many different volumes as before.
Training gets the batches one at a time, mixed with the batches made from the volumes before and after them.

With 3 workers on a 4-core machine, 512x512x300 volumes that are in memory and workers that only crop (`train.gpu_augmentations=true`), the data loader delivers 10.9 samples per second with one crop set per volume, 16.5 with two and 25.7 with four (9.5, 15.3 and 23.3 with the crop sizes of the high-resolution stage).
With the CPU augmentations, which take longer than reading the volume, it is 7.2, 9.5 and 10.7.

What this changes for training: a volume is used four times within a few iterations, with other random crops each time, and the sampler goes through the dataset a quarter as fast.
With a local window, drawing a volume counts once toward `train.local_window.reuse`, however many crop sets the worker makes from it.
When upgrading a running job, restart the training ranks before replacing a standalone copier. Earlier samplers reported only crop sets, so the new copier waits for the updated ranks to report volume draws before retiring their chunks.
A worker returns four batches at a time, and up to eight wait in the training process: use fewer workers, and expect each to hold more memory.
The default is 1, which is the pipeline as it was.

### High Resolution Adaptation

To perform high resolution adaptation on the pretrained network, use the following command. 
Adjust `full_pretrained_weights` in the config file to point to the saved teacher weights from standard pretraining.

```shell
PYTHONPATH=. python -m torch.distributed.launch --nproc_per_node 4 --master_port 29501 dinov2/train/train3d.py \
  --config-file 'dinov2/configs/train/vit3d_highres.yaml' \
  --output-dir 'path/to/highres_output_dir' \
  --cache-dir 'path/to/cache_dir' 
```

High-res adaption for 12500 iterations with a ViT-Large took approximately 1 day on 4 A100-80GB GPUs.

This stage reads the same cache files as standard pretraining.
With `train.local_window.dir` set to the directory standard pretraining used, the copier keeps the chunks that are there (the stage leaves out more small volumes; their copies go when their chunk does), so the stage starts with a full window.
The stage draws 12500 x 64 samples per GPU. To estimate how many volumes that represents, divide the sample count by the crop sets per volume and by the mean volume draws per stay in the copier log.

## Finetuning

The training code regularly saves the teacher weights. In order to evaluate the model, run the following evaluation on a single node:

### Finetuning dataset setup

Datasets should be formatted as a dict with `training`, `validation`, and `test` keys each with a list of dictionaries, as in the following format:
    
```python
{
    "training": [
        {
            "image": "path/to/train/image1.nii.gz",
            "label": "path/to/train/label1.nii.gz",  # or int for classification
        },
        ...
    ],
    "validation": [
        {
            "image": "path/to/val/image1.nii.gz",
            "label": "path/to/val/label1.nii.gz",
        },
        ...
    ],
    "test": [
        {
            "image": "path/to/test/image1.nii.gz",
            "label": "path/to/test/label1.nii.gz",
        },
        ...
    ]
}
```

Save this as a JSON file with name `<dataset_name>_100_datalist.json`, and adjust the `base-data-dir` argument below to point to the directory where it is saved.

### Segmentation finetuning

To finetune the model for segmentation, use the following command.
There are `UNETR`, `ViTAdapterUNETR`, and `Linear` segmentation heads available.

`ViTAdapterUNETR` uses our 3D adaptation of the original [ViT-Adapter](https://github.com/czczup/ViT-Adapter) module, which injects spatial information into pretrained ViTs. 
This module was also used in the original DINOv2 when performing segmentation tasks.  

```shell
PYTHONPATH=. python dinov2/eval/segmentation3d.py \
  --config-file 'dinov2/configs/train/vit3d_highres.yaml' \
  --output-dir  'path/to/output_dir' \
  --pretrained-weights 'path/to/eval/training_12499/teacher_checkpoint.pth' \
  --dataset-name 'BraTS' \
  --dataset-percent 100 \
  --base-data-dir 'path/to/finetuning/jsonfile/base_dir' \
  --segmentation-head 'ViTAdapterUNETR' \
  --epochs 100 \
  --epoch-length 300 \
  --eval-iters 600 \
  --warmup-iters 3000 \
  --image-size 112 \
  --batch-size 2 \
  --num-workers 20 \
  --learning-rate 1e-4 \
  --cache-dir 'path/to/cache_dir' \
  --resize-scale 1.0
```

To finetune on several GPUs of one node, start one process per GPU with `torchrun` and the same arguments:

```shell
PYTHONPATH=. torchrun --nproc_per_node 4 --master_port 29501 dinov2/eval/segmentation3d.py \
  ...
```

`--batch-size` is then the batch size of each GPU and the learning rate is used as given; `--epochs` times `--epoch-length` remains the number of updates.
The gradients are averaged over the GPUs, every validation and test case is counted once, and only the first process writes `best_model.pth` and `results.json`.
Every pass over the training cases is dealt out among the processes in a new random order, so every case is used once per pass, also when their number is not a multiple of the number of processes.
With fewer training cases than processes, or than `--batch-size`, the list is filled up with copies of its first cases, which are then used more often than the others.

### Adding custom segmentation datasets

Adding new segmentation datasets for finetuning requires the following steps:

1. Create a new dataset name and save the json file as described.   
2. Create training and validation transforms for the dataset in: `dinov2/eval/segmentation_3d/augmentations.py`
3. Create new evaluation metrics for the dataset in: `dinov2/eval/segmentation_3d/metrics.py`
4. Create a loss function to train the network in: `dinov2/eval/segmentation3d.py` (line 214)
5. Create a new segmentation dataset in: `dinov2/data/loaders.py`

### Classification finetuning

To finetune the model for classification, use the following command.

```shell
PYTHONPATH=. python dinov2/eval/linear3d.py \
  --config-file 'dinov2/configs/train/vit3d_highres.yaml' \
  --output-dir 'path/to/output_dir' \
  --pretrained-weights 'path/to/eval/training_12499/teacher_checkpoint.pth' \
  --dataset-name 'COVID-CT-MD' \
  --dataset-percent 100 \
  --base-data-dir 'path/to/finetuning/jsonfile/base_dir' \
  --epochs 100 \
  --epoch-length 125 \
  --save-checkpoint-frequency 50 \
  --eval-period-iterations 50 \
  --image-size 112 \
  --batch-size 32 \
  --num-workers 10 \
  --dataset-seed 0 \
  --cache-dir 'path/to/cache_dir'
```

### Adding new classification datasets

Adding new classification datasets for finetuning requires the following steps:
1. Create a new dataset name and save the json file as described.
2. Create training and validation transforms for the dataset in: `dinov2/data/transforms.py`
3. Create a new classification dataset in: `dinov2/data/loaders.py`

## Unsupervised Visualization

We provide example codes to generate unsupervised visualizations on an input image.
First, run the following command using the pretrained model to generate 3D representations of the image (`vis-type` can be `mhsa` or `pca`):
Then, use the provided [notebook](notebooks/unsupervised_vis.ipynb) to visualize the outputs. 

```shell
PYTHONPATH=. python dinov2/eval/vis_pca.py \
  --config-file 'dinov2/configs/train/vit3d_highres.yaml' \
  --output-dir 'path/to/output_vis_dir' \
  --pretrained-weights 'path/to/eval/training_12499/teacher_checkpoint.pth' \
  --image-path 'path/to/image.nii.gz' \
  --vis-type 'mhsa' \
  --input-type 'full_image'
```

## License
3DINO code and 3DINO-ViT weights are released under the CC BY-NC-ND 4.0 license.

✅ **You MAY:**

- Use this framework for **academic, research, and educational purposes**.
- Share or redistribute the original, **unmodified** version of this framework with proper attribution as detailed below.

❌ **You MAY NOT:**

- Use this framework for **commercial purposes** (as defined below).
- Modify, adapt, or create derivative works based on this framework.
- Distribute a modified version of this framework.

For full license details, refer to the official **[CC BY-NC-ND 4.0 License](https://creativecommons.org/licenses/by-nc-nd/4.0/)**

By Commercial Purposes, we mean that this framework **may not** be used:

- By **for-profit entities** for internal research, product development, or services.
- In **industry-funded** or **corporate-sponsored** research.
- As part of **commercially funded academic projects** without prior approval.
- In any project where the results will be used for **monetary gain** (e.g., patent filings, proprietary software development, licensing to industry).

If you are unsure whether your use qualifies as non-commercial, contact **maged.goubran@utoronto.ca**.

## Disclaimer

This software is provided **"as is"** without warranty of any kind. Sunnybrook Research Institute makes no representations or guarantees regarding its accuracy, reliability, performance, or suitability for any particular purpose. Users assume full responsibility for its use and application.

## Contact

For inquiries regarding permissions, exceptions, or licensing, contact **maged.goubran@utoronto.ca**.

## Acknowledgements

This repo builds upon the excellent work from the original [DINOv2](https://github.com/facebookresearch/dinov2) and [ViT-Adapter](https://github.com/czczup/ViT-Adapter) for 2D natural images.

## Citing 3DINO

If you find this repository useful or use 3DINO-ViT in your research, please consider giving a star and citing the following paper:

```
@article{xu3dino2025,
  title={A generalizable 3D framework and model for self-supervised learning in medical imaging},
  author={Xu, Tony and Hosseini, Sepehr and Anderson, Chris and Rinaldi, Anthony and Krishnan, Rahul G. and Martel, Anne L. and Goubran, Maged},
  journal={npj Digital Medicine},
  year={2025},
  doi={10.1038/s41746-025-02035-w},
}
```
