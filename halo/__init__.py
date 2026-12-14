"""Process-wide defaults that must be set before torch and transformers import."""

import os

from wrapt import when_imported

from halo.env import env_positive_int
from halo.log import configure_root_logging

# Tokenizer parallelism deadlocks against dataset multiprocessing; setdefault so a user export wins.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
configure_root_logging()


@when_imported("torch")
def _configure_torch(torch):
    # Ranks share a host and compute on the GPU. CPU-only tools need no torch runtime.
    torch.set_num_threads(env_positive_int("HALO_TORCH_NUM_THREADS", 1))


@when_imported("transformers")
def _configure_transformers(transformers):
    transformers.logging.set_verbosity_info()
    transformers.logging.enable_default_handler()
    transformers.logging.enable_explicit_format()

    # Modeling modules bind the fallback factory on first import.
    import halo.kernels.hub_kernel_dispatch  # noqa: F401, PLC0415
