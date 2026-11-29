from enum import StrEnum

from .cnn import EMGNet
from .temgnet import TEMGNET_OPTIONS, TEMGNet4
from .transformer import TRANSFORMER_OPTIONS, EMGPatchTransformer


class Architecture(StrEnum):
    CNN = "emgnet"
    PATCH = "transformer"
    TEMG = "temgnet4"
    CAT = "catboost"


def build_model(architecture, info, width=64, *, options=None):
    channels, classes = info["channels"], len(info["classes"])
    match Architecture(architecture):
        case Architecture.CNN:
            return EMGNet(channels, classes, width)
        case Architecture.PATCH:
            return EMGPatchTransformer(channels, classes, width, info["window"], **(TRANSFORMER_OPTIONS | (options or {})))
        case Architecture.TEMG:
            return TEMGNet4(channels, classes, width, info["window"], **(TEMGNET_OPTIONS | (options or {})))
        case Architecture.CAT:
            raise ValueError("CatBoost создаётся в model.catboost.")
