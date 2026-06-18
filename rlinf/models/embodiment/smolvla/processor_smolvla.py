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

import torch
from transformers import AutoTokenizer

from rlinf.models.embodiment.smolvla.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)
from rlinf.models.embodiment.smolvla.configuration_smolvla import SmolVLAConfig


class SmolVLAPreprocessor:
    """Preprocessor for SmolVLA: tokenizes task descriptions and normalizes inputs.

    With dataset_stats=None, normalization is identity.
    """

    def __init__(self, config: SmolVLAConfig, dataset_stats: dict | None = None):
        self.config = config
        self.dataset_stats = dataset_stats
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.vlm_model_name,
            padding_side="right",
        )

    def __call__(self, batch: dict) -> dict:
        """Apply preprocessing to a batch dict.

        Input batch keys: observation.state, observation.images.image (etc.), task
        Output adds: observation.language.tokens, observation.language.attention_mask
        """
        batch = dict(batch)

        # Add batch dimension if single sample
        if isinstance(batch.get("task"), str):
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.ndim == 3:
                    batch[k] = v.unsqueeze(0)
            batch["task"] = [batch["task"]]

        # Ensure task ends with newline
        tasks = batch.get("task", [""])
        if isinstance(tasks, list):
            tasks = [t if t.endswith("\n") else t + "\n" for t in tasks]
        else:
            tasks = [tasks + "\n"]

        # Tokenize
        tokenized = self.tokenizer(
            tasks,
            padding=self.config.pad_language_to,
            max_length=self.config.tokenizer_max_length,
            truncation=True,
            return_tensors="pt",
        )
        batch[OBS_LANGUAGE_TOKENS] = tokenized["input_ids"]
        batch[OBS_LANGUAGE_ATTENTION_MASK] = tokenized["attention_mask"]

        # Move inputs to device
        device = torch.device(self.config.device)
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        return batch


class SmolVLAPostprocessor:
    """Postprocessor for SmolVLA: unnormalizes actions.

    With dataset_stats=None, this is an identity pass-through.
    """

    def __init__(self, config: SmolVLAConfig, dataset_stats: dict | None = None):
        self.config = config
        self.dataset_stats = dataset_stats

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.cpu()


def make_smolvla_pre_post_processors(
    config: SmolVLAConfig,
    dataset_stats: dict | None = None,
) -> tuple[SmolVLAPreprocessor, SmolVLAPostprocessor]:
    """Construct preprocessor and postprocessor for SmolVLA."""
    return (
        SmolVLAPreprocessor(config, dataset_stats=dataset_stats),
        SmolVLAPostprocessor(config, dataset_stats=dataset_stats),
    )
