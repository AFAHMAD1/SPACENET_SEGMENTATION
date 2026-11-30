"""One architecture definition for training, evaluation and inference."""
import segmentation_models_pytorch as smp

NAMES = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer"}


def build_model(name, encoder_weights=None):
    constructor, encoder = {
        "unet": (smp.Unet, "resnet34"),
        "deeplabv3plus": (smp.DeepLabV3Plus, "resnet34"),
        "segformer": (smp.Segformer, "mit_b1"),
    }[name]
    return constructor(encoder, encoder_weights=encoder_weights, classes=3)
