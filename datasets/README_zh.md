# 使用内置数据集

[English](README.md) | 简体中文

你可以通过 [DatasetCatalog](../overdrive/data/catalog.py#L14) 获取数据集中的数据，或通过 [MetadataCatalog](../overdrive/data/catalog.py#L146) 获取其元数据（如类别名称）。本文介绍如何配置内置数据集，以便通过上述 API 使用它们。

OverDrive 内置了对多个数据集的支持。这些数据集应存放在环境变量 `OVERDRIVE_DATASETS` 指定的目录中。需要时，OverDrive 会在该目录下按以下结构查找数据集。
```
$OVERDRIVE_DATASETS/
  coco/
  lvis/
  cityscapes/
  VOC20{07,12}/
  ADEChallengeData2016/
  imagenet/
  VisDrone/
```

你可以通过 `export OVERDRIVE_DATASETS=/path/to/datasets` 指定内置数据集的存放位置。如果未设置该变量，默认使用当前工作目录下的 `./datasets`。

导入 `overdrive.data` 时，OverDrive 会注册[内置数据集及其划分](../overdrive/data/datasets/builtin.py)。

## [COCO 2017](https://cocodataset.org/#download)

所有任务共用同一套图像。请下载任务所需的图像和标注，并按以下目录结构解压。

```
coco/
  annotations/
    instances_{train,val}2017.json         # 目标检测与实例分割
    person_keypoints_{train,val}2017.json  # 人体关键点检测
    panoptic_{train,val}2017.json          # 全景分割
    image_info_test2017.json
    image_info_test-dev2017.json
  {train,val,test}2017/
    # 对应 JSON 文件中列出的图像文件
  panoptic_{train,val}2017/  # PNG 格式的全景分割标注
```

要在 COCO 上进行全景分割，请安装 `panopticapi`。

```
pip install git+https://github.com/cocodataset/panopticapi.git
```

## [LVIS 实例分割](https://www.lvisdataset.org/dataset)

```
coco/
  {train,val,test}2017/
lvis/
  lvis_v1_{train,val}.json
  lvis_v1_image_info_test_{dev,challenge}.json
```

安装 LVIS API。
```
pip install git+https://github.com/lvis-dataset/lvis-api.git
```

## [Cityscapes](https://www.cityscapes-dataset.com/downloads/)

```
cityscapes/
  gtFine/
    train/
      aachen/
        *_gtFine_instanceIds.png
        *_gtFine_labelIds.png
        *_gtFine_polygons.json
        *_gtFine_labelTrainIds.png
      ...
    val/
    test/
    # 生成的 Cityscapes 全景分割标注
    cityscapes_panoptic_train.json
    cityscapes_panoptic_train/
    cityscapes_panoptic_val.json
    cityscapes_panoptic_val/
  leftImg8bit/
    train/
    val/
    test/
```
安装 Cityscapes 脚本和 Shapely。
```
pip install cityscapesscripts shapely
```

要生成 `*_gtFine_labelTrainIds.png`，请运行以下命令。
```
CITYSCAPES_DATASET=/path/to/datasets/cityscapes python -m cityscapesscripts.preparation.createTrainIdLabelImgs
```
只有语义分割需要这些文件。

如需进行全景分割，请先安装 `panopticapi`，再生成训练集和验证集的全景分割标注。

```
pip install git+https://github.com/cocodataset/panopticapi.git
CITYSCAPES_DATASET=/path/to/datasets/cityscapes python -m cityscapesscripts.preparation.createPanopticImgs --set-names train val
```

## [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/)

```
VOC20{07,12}/
  Annotations/
  ImageSets/
    Main/
      trainval.txt
      test.txt  # 仅 VOC2007
      # train.txt 或 val.txt（使用相应划分时）
    Segmentation/  # 仅 VOC2012
      trainval.txt
      # train.txt 或 val.txt（使用相应划分时）
  JPEGImages/
  SegmentationClass/  # 仅 VOC2012
```

## [ADE20K 场景解析](https://ade20k.csail.mit.edu/)

```
ADEChallengeData2016/
  annotations/{training,validation}/
  annotations_overdrive/{training,validation}/
  images/{training,validation}/
```
`annotations_overdrive` 目录由 `python datasets/prepare_ade20k_sem_seg.py` 命令生成。

## [ImageNet-1K 图像分类](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php)

```
imagenet/
  train/
    n01440764/
    ...
  val/
    n01440764/
    ...
```
训练集和验证集分别注册为 `imagenet_1k_train` 和 `imagenet_1k_val`。训练集和验证集应使用相同的类别目录名。

## [VisDrone 2019 目标检测](https://github.com/VisDrone/VisDrone-Dataset#task-1-object-detection-in-images)

```
VisDrone/
  VisDrone2019-DET-{train,val}/
    images/
      <image_id>.jpg
    annotations/
      <image_id>.txt
```
