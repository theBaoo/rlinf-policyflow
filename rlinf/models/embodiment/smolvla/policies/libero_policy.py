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

import einops
import numpy as np


def make_libero_inputs() -> dict:
    """Create a random input example for SmolVLA + LIBERO."""
    return {
        "observation.state": np.random.rand(8),
        "observation.images.image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation.images.image2": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "task": "do something",
    }


def libero_inputs(data: dict) -> dict:
    """Convert RLinf LIBERO env observations to SmolVLA processor format.

    The RLinf LIBERO env returns:
        main_images: [B, 3, H, W] torch.uint8
        wrist_images: [B, 3, H, W] torch.uint8
        states: [B, 8] torch.float32
        task_descriptions: list[str]

    SmolVLA's processor expects:
        observation.state: [B, 8]
        observation.images.image: [B, C, H, W] in [0, 255] range
        observation.images.image2: [B, C, H, W] in [0, 255] range
        task: list[str]
    """
    batch = {}
    batch["observation.state"] = data["observation/state"]
    batch["observation.images.image"] = _parse_image(data["observation/image"])
    batch["observation.images.image2"] = _parse_image(data["observation/wrist_image"])
    batch["task"] = data["prompt"]
    return batch


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image
