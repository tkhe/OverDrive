import argparse
import os
from itertools import chain

import cv2
import numpy as np
from tqdm import tqdm

from overdrive.config import LazyConfig
from overdrive.config import instantiate
from overdrive.data import utils
from overdrive.data.build import filter_images_with_few_keypoints
from overdrive.data.catalog import DatasetCatalog
from overdrive.data.catalog import MetadataCatalog
from overdrive.utils.logger import setup_logger
from overdrive.utils.visualizer import Visualizer


def setup(args):
    cfg = LazyConfig.load(args.config_file)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)
    cfg.dataloader.train.num_workers = 0
    cfg.dataloader.train.pin_memory = False
    cfg.dataloader.train.persistent_workers = False
    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize ground-truth data")
    parser.add_argument(
        "--source",
        choices=["annotation", "dataloader"],
        required=True,
        help="visualize the annotations or the data loader (with pre-processing)",
    )
    parser.add_argument("--config-file", metavar="FILE", help="path to config file")
    parser.add_argument("--output-dir", default="./", help="path to output directory")
    parser.add_argument("--show", action="store_true", help="show output in a window")
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser.parse_args()


def draw_dataloader_sample(visualizer, per_image):
    """
    Draw augmented semantic and instance targets on the same image.
    """
    metadata = visualizer.metadata
    sem_seg = per_image.get("sem_seg")
    instances = per_image.get("instances")

    if sem_seg is None and instances is None:
        raise ValueError("Expected 'sem_seg' or 'instances' in the training sample.")

    if sem_seg is not None:
        sem_seg = sem_seg.cpu().numpy()
        valid = sem_seg != metadata.get("ignore_label", -1)
        if instances is not None:
            # Panoptic class maps also contain things, including crowd regions.
            stuff_ids = list(metadata.stuff_dataset_id_to_contiguous_id.values())
            valid &= np.isin(sem_seg, stuff_ids)

        # draw_sem_seg skips IDs outside the upper bound of the class list.
        sem_seg = np.where(valid, sem_seg, len(metadata.stuff_classes))
        visualizer.draw_sem_seg(sem_seg, area_threshold=0, alpha=0.5)

    if instances is not None:
        target_fields = instances.get_fields()
        labels = [metadata.thing_classes[i] for i in target_fields["gt_classes"]]
        visualizer.overlay_instances(
            labels=labels,
            boxes=target_fields.get("gt_boxes"),
            masks=target_fields.get("gt_masks"),
            keypoints=target_fields.get("gt_keypoints"),
        )

    return visualizer.get_output()


if __name__ == "__main__":
    args = parse_args()
    logger = setup_logger()
    logger.info(f"Arguments: {str(args)}")
    cfg = setup(args)

    dirname = args.output_dir
    os.makedirs(dirname, exist_ok=True)
    if isinstance(cfg.dataloader.train.dataset.names, str):
        names = [cfg.dataloader.train.dataset.names]
    else:
        names = cfg.dataloader.train.dataset.names

    metadata = MetadataCatalog.get(names[0])

    def output(vis, fname):
        if args.show:
            print(fname)
            cv2.imshow("window", vis.get_image()[:, :, ::-1])
            cv2.waitKey()
        else:
            filepath = os.path.join(dirname, fname)
            print(f"Saving to {filepath} ...")
            vis.save(filepath)

    scale = 1.0
    if args.source == "dataloader":
        train_dataloader = instantiate(cfg.dataloader.train)
        for batch in train_dataloader:
            for per_image in batch:
                # Pytorch tensor is in (C, H, W) format
                image = per_image["image"].permute(1, 2, 0).cpu().detach().numpy()
                image = utils.convert_image_to_rgb(image, cfg.dataloader.train.mapper.image_format)

                visualizer = Visualizer(image, metadata=per_image.get("metadata", metadata), scale=scale)
                vis = draw_dataloader_sample(visualizer, per_image)
                fname = f"{per_image['image_id']}.jpg" if "image_id" in per_image else os.path.basename(per_image["file_name"])
                output(vis, fname)
    else:
        dicts = list(chain.from_iterable([DatasetCatalog.get(k) for k in names]))
        if cfg.dataloader.train.mapper.get("use_keypoint", False):
            dicts = filter_images_with_few_keypoints(dicts, 1)
        for dic in tqdm(dicts):
            image = utils.read_image(dic["file_name"], "RGB")
            visualizer = Visualizer(image, metadata=metadata, scale=scale)
            vis = visualizer.draw_dataset_dict(dic)
            output(vis, os.path.basename(dic["file_name"]))
