import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.datasets import ImageFolder
import torch.utils.data
from torch.utils.data.dataset import Subset
import timm
from loguru import logger

from config import Config
from .ImageNetMask import r_to_origin, a_to_origin

COMMON_CORRUPTIONS_15 = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]

COMMON_CORRUPTIONS_4 = [
    "speckle_noise",
    "spatter",
    "gaussian_blur",
    "saturate",
]

COMMON_CORRUPTIONS = COMMON_CORRUPTIONS_15 + COMMON_CORRUPTIONS_4


def get_data(corruption, config: Config):
    model = timm.create_model(config.model.model, pretrained=False)
    normalize = transforms.Normalize(
        mean=timm.data.resolve_data_config({}, model=model)["mean"],
        std=timm.data.resolve_data_config({}, model=model)["std"],
    )
    del model
    test_transforms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_transforms_imagenet_C = transforms.Compose(
        [transforms.CenterCrop(224), transforms.ToTensor(), normalize]
    )

    match corruption:
        case "original":
            test_set = ImageFolder(
                root=os.path.join(os.path.expanduser(config.env.original_data_path), "val"),
                transform=test_transforms,
            )
        case corruption if corruption in COMMON_CORRUPTIONS:
            test_set = ImageFolder(
                root=os.path.join(
                    os.path.expanduser(config.env.corruption_data_path),
                    corruption,
                    str(config.data.level),
                ),
                transform=test_transforms_imagenet_C,
            )
        case "rendition":
            test_set = ImageFolder(
                root=os.path.expanduser(config.env.rendition_data_path),
                transform=test_transforms,
                target_transform=lambda idx: r_to_origin[idx],
            )
        case "sketch":
            test_set = datasets.ImageFolder(
                root=os.path.expanduser(config.env.sketch_data_path),
                transform=test_transforms,
            )
        case "imagenet_a":
            test_set = datasets.ImageFolder(
                root=os.path.expanduser(config.env.adv_data_path),
                transform=test_transforms,
                target_transform=lambda idx: a_to_origin[idx],
            )

    return test_set


def prepare_test_data(config: Config):
    match config.data.corruption:
        case "original" | "rendition" | "sketch" | "imagenet_a":
            test_set = get_data(config.data.corruption, config)
        case corruption if corruption in COMMON_CORRUPTIONS:
            test_set = get_data(corruption, config)
        case "imagenet_c_test_mix":
            dataset_list = [
                get_data(corruption, config) for corruption in COMMON_CORRUPTIONS_15
            ]
            test_set = torch.utils.data.ConcatDataset(dataset_list)  # 合并多个dataset
            if config.data.used_data_num != -1:
                logger.info(
                    f"Creating subset of {config.data.used_data_num} samples from imagenet_c_test_mix"
                )
                test_set = Subset(
                    test_set, torch.randperm(len(test_set))[: config.data.used_data_num]
                )
        case "imagenet_c_val_mix":
            dataset_list = [
                get_data(corruption, config) for corruption in COMMON_CORRUPTIONS_4
            ]
            test_set = torch.utils.data.ConcatDataset(dataset_list)  # 合并多个dataset
            if config.data.used_data_num != -1:
                # create subset
                logger.info(
                    f"Creating subset of {config.data.used_data_num} samples from imagenet_c_val_mix"
                )
                test_set = Subset(
                    test_set, torch.randperm(len(test_set))[: config.data.used_data_num]
                )
        case "potpourri":
            dataset_list = [
                get_data(corruption, config) for corruption in COMMON_CORRUPTIONS_15
            ]
            dataset_list.append(get_data("rendition", config))
            dataset_list.append(get_data("sketch", config))
            dataset_list.append(get_data("imagenet_a", config))
            test_set = torch.utils.data.ConcatDataset(dataset_list)  # 合并多个dataset
        case "potpourri+":
            dataset_list = [
                get_data(corruption, config) for corruption in COMMON_CORRUPTIONS_15
            ]
            dataset_list.append(get_data("rendition", config))
            dataset_list.append(get_data("sketch", config))
            dataset_list.append(get_data("imagenet_a", config))
            dataset_list.append(get_data("original", config))
            test_set = torch.utils.data.ConcatDataset(dataset_list)  # 合并多个dataset
        case "camelyon17":
            from .camelyon17 import Camelyon17StreamDataset

            test_set = Camelyon17StreamDataset(
                root_dir=config.env.camelyon17_data_path,
                manifest_path=config.data.stream_manifest_path,
                seed=config.train.seed,
                max_per_hospital=config.data.max_per_hospital,
            )
            if config.data.used_data_num != -1:
                take = min(config.data.used_data_num, len(test_set))
                logger.info(f"Restricting Camelyon17 stream prefix to first {take} samples")
                test_set = Subset(test_set, list(range(take)))
        case _:
            raise ValueError("Corruption not found!")

    # Preserve exact deterministic stream ordering whenever Camelyon17 or an explicit stream manifest is used
    use_shuffle = (
        False
        if (config.data.corruption == "camelyon17" or config.data.stream_manifest_path)
        else config.data.shuffle
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=config.train.batch_size,
        shuffle=use_shuffle,
        num_workers=config.train.workers,
        pin_memory=torch.cuda.is_available(),
    )
    return test_set, test_loader
