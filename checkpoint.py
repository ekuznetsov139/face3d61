"""Versioned checkpoints.

A checkpoint file is a ``torch.save``'d dict (loadable with ``torch.load(..., weights_only=True)``):

    format           "face3d61"
    format_version   int, the layout of this dict (FORMAT_VERSION)
    arch_version     int, the network definition the weights belong to (model.ARCH_VERSION when written)
    variant          "compact" | "high" | ... (a variant of that architecture version)
    weights_version  str, identifies the trained weights themselves (a retrain of the same variant gets a new one)
    keypoint_names   list of str, the output-channel order the weights were trained for
    state_dict       the network's parameters and buffers

Two independent versions are recorded on purpose.  ``format_version`` changes when this dict's layout changes;
``arch_version`` changes when the network definition changes.  A reader accepts any format version up to its own and
builds the recorded architecture version through ``model.build_model``, so a later package can still load checkpoints
written for older networks.  A file from a NEWER format or architecture than this package knows is refused with a
message saying so, rather than loaded into the wrong network.  Unknown extra keys are ignored, so a format version can
gain optional fields without a bump.

Format version 0 is a bare state dict, as written by the training code: architecture version 1, the variant inferred
from the tensor shapes, no weights version.
"""
import torch

from .constants import KEYPOINT_NAMES
from .model import ARCH_VERSION, ARCHITECTURES, build_model

FORMAT = "face3d61"
FORMAT_VERSION = 1


def checkpoint_dict(model, weights_version):
    """The format-1 dict for a model (its parameters and buffers moved to the CPU; bf16 models are stored as float32)."""
    state = {k: v.detach().to("cpu", torch.float32 if v.is_floating_point() else v.dtype).clone()
             for k, v in model.state_dict().items()}
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "arch_version": int(getattr(model, "arch_version", ARCH_VERSION)),
        "variant": model.variant,
        "weights_version": str(weights_version),
        "keypoint_names": list(KEYPOINT_NAMES),
        "state_dict": state,
    }


def save_checkpoint(model, path, weights_version):
    """Write ``model`` to ``path`` in the current checkpoint format."""
    torch.save(checkpoint_dict(model, weights_version), path)


def infer_variant(state, arch_version=1):
    """The variant of ``arch_version`` whose parameter names and shapes match a state dict exactly."""
    _, variants = ARCHITECTURES[arch_version]
    for v in variants:
        ref = build_model(v, arch_version).state_dict()
        if set(ref) == set(state) and all(ref[k].shape == state[k].shape for k in ref):
            return v
    raise ValueError(f"checkpoint matches none of the variants of architecture version {arch_version} "
                     f"({sorted(variants)})")


def read_checkpoint(path):
    """Load a checkpoint file of any supported format -> (state_dict, info).

    info: {"format_version", "arch_version", "variant", "weights_version"} (weights_version None for format 0).
    Raises ValueError for a file this package cannot load correctly."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: not a checkpoint (a {type(obj).__name__})")
    if "format" not in obj:                                     # format 0: a bare state dict
        if not all(isinstance(v, torch.Tensor) for v in obj.values()):
            raise ValueError(f"{path}: neither a versioned checkpoint nor a plain state dict")
        info = dict(format_version=0, arch_version=1, variant=infer_variant(obj, 1), weights_version=None)
        return obj, info
    if obj["format"] != FORMAT:
        raise ValueError(f"{path}: checkpoint format {obj['format']!r}, expected {FORMAT!r}")
    fv = int(obj["format_version"])
    if fv > FORMAT_VERSION:
        raise ValueError(f"{path}: checkpoint format version {fv} is newer than this package reads "
                         f"(up to {FORMAT_VERSION}); upgrade the package")
    arch = int(obj["arch_version"])
    if arch not in ARCHITECTURES:
        raise ValueError(f"{path}: architecture version {arch} is not supported by this package (it builds "
                         f"{sorted(ARCHITECTURES)}); upgrade the package")
    names = tuple(obj["keypoint_names"])
    if names != tuple(KEYPOINT_NAMES):
        raise ValueError(f"{path}: the checkpoint's keypoint order differs from this package's KEYPOINT_NAMES")
    info = dict(format_version=fv, arch_version=arch, variant=obj["variant"], weights_version=obj.get("weights_version"))
    return obj["state_dict"], info
