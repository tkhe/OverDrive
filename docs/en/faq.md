# FAQ

[Back to README](../../README.md) | English | [简体中文](../zh/faq.md)

| Symptom | What to check |
| --- | --- |
| Installation cannot find `torch` | Install PyTorch in the current virtual environment first, then install OverDrive with `--no-build-isolation` |
| `torchvision::nms` is missing or ROIAlign cannot load | Check that PyTorch and TorchVision versions and CPU/CUDA builds match, then reinstall them in the same environment |
| `overdrive._C` cannot be imported or reports unresolved symbols | Check the C++ toolchain and rebuild after changing PyTorch or CUDA. If the accelerated COCO evaluator cannot be imported, COCO evaluation falls back to `pycocotools` |
| `torch.cuda.is_available()` returns `False` | Check the driver, PyTorch build, and device visibility. Set `train.device=cpu` for CPU inference and disable AMP for CPU training and evaluation |
| Deformable DETR reports `OverDrive is not compiled with GPU support` | Run the [installation checks](get_started.md#verify-installation). If `_C.has_cuda()` is false, verify `CUDA_HOME` and `nvcc`, then rebuild with CUDA enabled |
| Images or annotations cannot be found | Set `OVERDRIVE_DATASETS` before importing `overdrive.data`. Check the working directory and [dataset layout](../../datasets/README.md). ADE20K requires `annotations_overdrive` |
| A custom dataset is not registered | [Register it](data.md#custom-datasets) in the configuration or entry point before each process builds its dataloader |
| PanopticFPN reports missing `metadata` | Use the configured `PanopticDatasetMapper` or `DefaultPredictor`. For direct calls, include the dataset metadata with each image during training and inference |
| PanopticFPN semantic channels differ from the dataset classes | Channel 0 merges all things. Unpack the [panoptic prediction](get_started.md#python-inference-api) and match each segment ID in `panoptic_seg` to its `id` in `segments_info`. The corresponding `category_id` is the dataset training ID |
| GPU runs out of memory | Reduce `dataloader.train.total_batch_size` or the input resolution. Use [gradient accumulation](advanced_usage.md#mixed-precision-and-gradient-accumulation) to preserve the effective batch size, or enable AMP |
| `model_best.pth` is missing | Check that evaluation ran and that `train.best_checkpointer.val_metric` matches a [reported metric](advanced_usage.md#output-files), including the dataset prefix when evaluating multiple datasets |
| Remote initialization weights cannot be downloaded | Check network access and the weight catalog entry, or set `train.init_checkpoint` to a local file. Set `OVERDRIVE_CACHE` to change the cache directory; the default is `~/.cache/overdrive_cache` |
| Missing parameters or mismatched shapes when loading weights | Missing task heads can be expected during backbone initialization. For evaluation with a complete model checkpoint, ensure the architecture, class counts, and weights match |
| Demo cannot open a window on a server without a display | Use `--output` for image or video inference and create the output directory beforehand |
| Command-line overrides fail | Use `key=value`. Put training overrides at the end and demo overrides after `--opts`. Quote lists with single quotes. To adjust the [demo score threshold](get_started.md#image-video-and-webcam-inference), override the model’s threshold field |

When reporting a problem in the [project issue tracker](https://github.com/tkhe/OverDrive/issues), include environment information, the full command, the configuration, and the error log.
