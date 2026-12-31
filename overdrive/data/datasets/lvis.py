import logging
import os

from overdrive.data.catalog import DatasetCatalog
from overdrive.data.catalog import MetadataCatalog
from overdrive.structures import BoxMode
from overdrive.utils.file_io import PathManager
from overdrive.utils.timer import Timer
from .lvis_categories import LVIS_CATEGORIES
from .lvis_category_image_count import LVIS_CATEGORY_IMAGE_COUNT

__all__ = [
    "get_lvis_instances_meta",
    "load_lvis_json",
    "register_lvis_instances",
]

logger = logging.getLogger(__name__)


def register_lvis_instances(name, metadata, json_file, image_root):
    """
    Register a dataset in LVIS JSON format for instance detection and segmentation.

    Args:
        name (str): a name that identifies the dataset, e.g. "lvis_v1_train".
        metadata (dict): extra metadata associated with this dataset. For custom datasets,
            provide "thing_dataset_id_to_contiguous_id" to map category IDs to zero-based
            training IDs and "thing_classes" in training ID order.
        json_file (str): path to the JSON instance annotation file.
        image_root (str or path-like): directory containing the image split folders.
    """
    DatasetCatalog.register(name, lambda: load_lvis_json(json_file, image_root, name))
    MetadataCatalog.get(name).set(
        json_file=json_file,
        image_root=image_root,
        evaluator_type="lvis",
        **metadata,
    )


def load_lvis_json(json_file, image_root, dataset_name=None, extra_annotation_keys=None):
    """
    Load a JSON file in LVIS annotation format.

    Args:
        json_file (str): full path to the LVIS JSON annotation file.
        image_root (str or path-like): directory containing the image split folders.
        dataset_name (str or None): the dataset name (e.g., "lvis_v1_train").
            A registered category ID mapping takes precedence over built-in LVIS v1
            metadata. If omitted, category IDs are assumed to start at 1.
        extra_annotation_keys (list[str]): list of per-annotation keys that should also be
            loaded into the dataset dict (besides "bbox", "bbox_mode", "category_id",
            "segmentation"). The values for these keys will be returned as-is.

    Returns:
        list[dict]: a list of dicts in overdrive standard format.

    Notes:
        1. This function does not read the image files.
           The results do not have the "image" field.
    """
    from lvis import LVIS

    json_file = PathManager.get_local_path(json_file)

    timer = Timer()
    lvis_api = LVIS(json_file)
    if timer.seconds() > 1:
        logger.info(f"Loading {json_file} takes {timer.seconds():.2f} seconds.")

    id_map = None
    if dataset_name is not None:
        meta = MetadataCatalog.get(dataset_name)
        id_map = meta.get("thing_dataset_id_to_contiguous_id")
        if id_map is None:
            meta.set(**get_lvis_instances_meta())

    # sort indices for reproducible results
    img_ids = sorted(lvis_api.imgs.keys())
    # imgs is a list of dicts, each looks something like:
    # {'license': 4,
    #  'url': 'http://farm6.staticflickr.com/5454/9413846304_881d5e5c3b_z.jpg',
    #  'file_name': '000000001268.jpg',
    #  'height': 427,
    #  'width': 640,
    #  'date_captured': '2013-11-17 05:57:24',
    #  'id': 1268}
    imgs = lvis_api.load_imgs(img_ids)
    # anns is a list[list[dict]], where each dict is an annotation
    # record for an object. The inner list enumerates the objects in an image
    # and the outer list enumerates over images. Example of anns[0]:
    # [{'segmentation': [[192.81,
    #     247.09,
    #     ...
    #     219.03,
    #     249.06]],
    #   'area': 1035.749,
    #   'image_id': 1268,
    #   'bbox': [192.81, 224.8, 74.73, 33.43],
    #   'category_id': 16,
    #   'id': 42986},
    #  ...]
    anns = [lvis_api.img_ann_map[img_id] for img_id in img_ids]

    # Sanity check that each annotation has a unique id
    ann_ids = [ann["id"] for anns_per_image in anns for ann in anns_per_image]
    if len(set(ann_ids)) != len(ann_ids):
        raise ValueError(f"Annotation ids in '{json_file}' are not unique")

    imgs_anns = list(zip(imgs, anns, strict=True))

    logger.info(f"Loaded {len(imgs_anns)} images in the LVIS format from {json_file}")

    if extra_annotation_keys:
        logger.info(f"The following extra annotation keys will be loaded: {extra_annotation_keys}")
    else:
        extra_annotation_keys = []

    def get_file_name(img_root, img_dict):
        # Determine the path including the split folder ("train2017", "val2017", "test2017") from
        # the coco_url field. Example:
        #   'coco_url': 'http://images.cocodataset.org/train2017/000000155379.jpg'
        split_folder, file_name = img_dict["coco_url"].split("/")[-2:]
        return os.path.join(img_root, split_folder, file_name)

    dataset_dicts = []

    for img_dict, anno_dict_list in imgs_anns:
        record = {}
        record["file_name"] = get_file_name(image_root, img_dict)
        record["height"] = img_dict["height"]
        record["width"] = img_dict["width"]
        record["not_exhaustive_category_ids"] = img_dict.get("not_exhaustive_category_ids", [])
        record["neg_category_ids"] = img_dict.get("neg_category_ids", [])
        image_id = record["image_id"] = img_dict["id"]

        objs = []
        for anno in anno_dict_list:
            # Check that the image_id in this annotation is the same as
            # the image_id we're looking at.
            # This fails only when the data parsing logic or the annotation file is buggy.
            if anno["image_id"] != image_id:
                raise ValueError("Expected anno['image_id'] == image_id")

            obj = {"bbox": anno["bbox"], "bbox_mode": BoxMode.XYWH_ABS}
            if id_map is not None:
                obj["category_id"] = id_map[anno["category_id"]]
            else:
                obj["category_id"] = anno["category_id"] - 1  # Convert 1-indexed to 0-indexed
            segm = anno["segmentation"]  # list[list[float]]
            # filter out invalid polygons (< 3 points)
            valid_segm = [poly for poly in segm if len(poly) % 2 == 0 and len(poly) >= 6]

            if len(segm) != len(valid_segm):
                raise ValueError("Annotation contains an invalid polygon with < 3 points")

            if len(segm) == 0:
                raise ValueError("Expected len(segm) > 0")

            obj["segmentation"] = segm
            for extra_ann_key in extra_annotation_keys:
                obj[extra_ann_key] = anno[extra_ann_key]
            objs.append(obj)
        record["annotations"] = objs
        dataset_dicts.append(record)

    return dataset_dicts


def get_lvis_instances_meta():
    """
    Return the built-in LVIS metadata.

    Returns:
        dict: LVIS metadata with keys "thing_classes" and "class_image_count".
    """
    cat_ids = [k["id"] for k in LVIS_CATEGORIES]
    if min(cat_ids) != 1 or max(cat_ids) != len(cat_ids):
        raise ValueError("Category ids are not in [1, #categories], as expected")

    # Ensure that the category list is sorted by id
    lvis_categories = sorted(LVIS_CATEGORIES, key=lambda x: x["id"])
    thing_classes = [k["synonyms"][0] for k in lvis_categories]
    meta = {"thing_classes": thing_classes, "class_image_count": LVIS_CATEGORY_IMAGE_COUNT}
    return meta
