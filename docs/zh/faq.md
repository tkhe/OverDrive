# 常见问题

[返回 README](../../README_zh.md) | [English](../en/faq.md) | 简体中文

| 现象 | 排查方式 |
| --- | --- |
| 安装时提示找不到 `torch` | 先在当前虚拟环境安装 PyTorch，再使用 `--no-build-isolation` 安装 OverDrive |
| `torchvision::nms` 不存在或 ROIAlign 加载失败 | 检查 PyTorch、TorchVision 版本及 CPU/CUDA 构建是否匹配，并在同一环境重新安装 |
| 无法导入 `overdrive._C` 或出现符号解析错误 | 检查 C++ 编译工具链，更换 PyTorch 或 CUDA 后重新构建扩展。无法导入加速版 COCO 评估器时，COCO 评估会回退到 `pycocotools` |
| `torch.cuda.is_available()` 为 `False` | 检查驱动、PyTorch 构建与设备可见性。CPU 推理设置 `train.device=cpu`，在 CPU 上训练和评估时关闭 AMP |
| Deformable DETR 报错 `OverDrive is not compiled with GPU support` | 执行[安装检查](get_started.md#检查安装)。若 `_C.has_cuda()` 为假，请检查 `CUDA_HOME` 和 `nvcc`，再启用 CUDA 重新编译扩展 |
| 找不到图片或标注 | 在导入 `overdrive.data` 前设置 `OVERDRIVE_DATASETS`，检查当前工作目录和[数据集目录结构](../../datasets/README_zh.md)。ADE20K 需先生成 `annotations_overdrive` |
| 自定义数据集未注册 | 在配置或入口中[注册自定义数据集](data.md#自定义数据集)，确保每个进程在构建数据加载器之前完成注册 |
| PanopticFPN 提示缺少 `metadata` | 使用配置中的 `PanopticDatasetMapper` 或 `DefaultPredictor`。直接调用模型时，训练和推理都要为每张图像传入数据集元数据 |
| PanopticFPN 的语义通道与数据集类别不对应 | 通道 0 合并了所有 Thing。按[推理示例](get_started.md#python-推理接口)读取全景结果，用 `panoptic_seg` 中的区域 ID 匹配 `segments_info` 中的 `id`，对应的 `category_id` 就是数据集的训练 ID |
| 显存不足 | 减小 `dataloader.train.total_batch_size` 或输入分辨率。可使用[梯度累积](advanced_usage.md#混合精度与梯度累积)保持有效批量大小，或启用 AMP |
| 找不到 `model_best.pth` | 检查是否执行了评估，确认 `train.best_checkpointer.val_metric` 与[评估指标](advanced_usage.md#输出文件)一致。评估多个数据集时，需包含数据集名称前缀 |
| 远程初始化权重下载失败 | 检查网络与权重目录条目，或将 `train.init_checkpoint` 设置为本地文件；缓存目录可通过 `OVERDRIVE_CACHE` 指定，默认为 `~/.cache/overdrive_cache` |
| 权重加载提示参数缺失或形状不匹配 | 骨干网络初始化时任务头缺失可以是预期行为；完整模型评估时需确认架构、类别数和权重匹配 |
| 无图形界面的服务器无法打开 Demo 窗口 | 图片或视频推理指定 `--output` 保存结果，并提前创建输出目录 |
| 命令行覆盖参数报错 | 使用 `key=value` 格式。训练参数放在命令末尾，Demo 参数放在 `--opts` 后，列表值用单引号包住。调整 [Demo 分数阈值](get_started.md#图片视频与摄像头推理)时，覆盖对应模型的阈值字段 |

遇到问题时，可以附上环境信息、完整命令、所用配置和错误日志，在[项目 Issues](https://github.com/tkhe/OverDrive/issues)中反馈。
