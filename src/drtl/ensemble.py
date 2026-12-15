"""The four pretrained model configurations used in the team ensemble."""

ENSEMBLE_MODELS = {
    "MobileNetV4": "mobilenetv4__partial_finetuning",
    "DenseNet-201": "densenet201__full_finetuning",
    "VGG19-BN": "vgg19__full_finetuning",
    "ViT-B/16": "vit_b16__full_finetuning",
}
ENSEMBLE_FOLDS = (0, 1, 2)
