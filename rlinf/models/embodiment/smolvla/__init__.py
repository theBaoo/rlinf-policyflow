# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import torch
from omegaconf import DictConfig

from rlinf.utils.logging import get_logger


def get_model(cfg: DictConfig, torch_dtype=None):
    """Build SmolVLA model for RL with weight loading and processor setup.

    Args:
        cfg: Hydra config (actor.model).
        torch_dtype: Optional torch dtype override.

    Returns:
        SmolVLAForRLActionPrediction instance with loaded weights and processor.
    """
    import safetensors
    from rlinf.models.embodiment.smolvla.processor_smolvla import (
        make_smolvla_pre_post_processors,
    )

    from rlinf.models.embodiment.smolvla.smolvla_action_model import (
        SmolVLAForRLConfig,
        SmolVLAForRLActionPrediction,
    )

    logger = get_logger()

    # Build config — merge SmolVLA config with RL overrides from YAML
    smolvla_cfg = cfg.get("smolvla", {})
    model_config = SmolVLAForRLConfig(
        vlm_model_name=smolvla_cfg.get("vlm_model_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"),
        chunk_size=cfg.num_action_chunks,
        n_action_steps=cfg.num_action_chunks,
        num_steps=smolvla_cfg.get("num_steps", 10),
    )
    # Apply all RL-specific overrides
    for key in (
        "noise_level", "action_chunk", "train_expert_only",
        "action_env_dim", "noise_method", "safe_get_logprob",
        "joint_logprob", "detach_critic_input", "chunk_critic_input",
        "add_value_head", "noise_anneal", "noise_params",
        "ignore_last", "value_after_vlm", "value_vlm_mode",
        "cast_inputs_to_model_dtype", "simulator_type",
    ):
        val = smolvla_cfg.get(key)
        if val is not None:
            setattr(model_config, key, val)

    # Instantiate model
    model: SmolVLAForRLActionPrediction = SmolVLAForRLActionPrediction(model_config)

    if model_config.train_expert_only:
        model.freeze_vlm()

    # Load weights
    model_path = str(cfg.model_path)
    if os.path.isdir(model_path):
        weight_files = sorted([
            os.path.join(model_path, f)
            for f in os.listdir(model_path)
            if f.endswith(".safetensors")
        ])
        if not weight_files:
            ckpt_path = os.path.join(model_path, "model_state_dict", "full_weights.pt")
            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"Loaded checkpoint weights from {ckpt_path}")
            else:
                logger.warning(f"No weights found at {model_path}, using random init")
        else:
            for wf in weight_files:
                state_dict = safetensors.torch.load_file(wf, device="cpu")
                model.load_state_dict(state_dict, strict=False)
            logger.info(f"Loaded safetensors from {len(weight_files)} files")
    else:
        logger.warning(f"Model path {model_path} not found, using random init")

    # Set up pre/post processors (null stats → identity normalization)
    preprocessor, postprocessor = make_smolvla_pre_post_processors(model_config, dataset_stats=None)
    model.setup_wrappers(preprocessor, postprocessor)

    return model
