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

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from rlinf.models.embodiment.smolvla.configuration_smolvla import SmolVLAConfig
from rlinf.models.embodiment.smolvla.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from rlinf.models.embodiment.smolvla.modeling_smolvla import (
    VLAFlowMatching,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.utils.logging import get_logger


def _to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


@dataclass
class SmolVLAForRLConfig(SmolVLAConfig):
    """Configuration for SmolVLA adapted for RL training.

    Extends SmolVLAConfig with RL-specific parameters following the
    same pattern as OpenPi0Config.
    """
    noise_level: float = 0.5
    action_chunk: int = 5
    train_expert_only: bool = False
    action_env_dim: int = 7
    num_steps: int = 10
    noise_method: str = "flow_cps"
    safe_get_logprob: bool = False
    joint_logprob: bool = False
    double_layer: bool = False
    detach_critic_input: bool = False
    chunk_critic_input: bool = False
    add_value_head: bool = False
    noise_anneal: bool = False
    noise_params: list = field(
        default_factory=lambda: [0.7, 0.3, 400]
    )
    ignore_last: bool = False
    value_after_vlm: bool = False
    value_vlm_mode: str = "mean_token"
    cast_inputs_to_model_dtype: bool = True


class SmolVLAForRLActionPrediction(VLAFlowMatching, BasePolicy):
    """SmolVLA adapted for reinforcement learning action prediction.

    Inherits from both VLAFlowMatching (LeRobot's SmolVLA base) and
    BasePolicy (RLinf's RL interface), following the OpenPI pattern.
    """

    def __init__(self, config: SmolVLAForRLConfig):
        super().__init__(config)
        self.config = config
        self.logger = get_logger()
        self.global_step = 0

        proj_width = 480

        if self.config.add_value_head:
            self.value_head = ValueHead(
                input_dim=proj_width,
                hidden_sizes=[256, 128],
                output_dim=1,
                activation="tanh",
                bias_last=True,
            )

        self.use_vlm_value = getattr(self.config, "value_after_vlm", False) and getattr(
            self.config, "add_value_head", False
        )

        if self.config.noise_method == "flow_noise":
            self.noise_head = ExploreNoiseNet(
                in_dim=proj_width,
                out_dim=self.config.max_action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=[0.08, 0.16],
                noise_scheduler_type="learn",
            )

        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def _get_model_dtype(self) -> torch.dtype:
        if hasattr(self, "action_in_proj") and hasattr(self.action_in_proj, "weight"):
            return self.action_in_proj.weight.dtype
        return next(self.parameters()).dtype

    def _cast_float_tensor(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x) or not x.is_floating_point():
            return x
        if not getattr(self.config, "cast_inputs_to_model_dtype", True):
            return x
        target_dtype = self._get_model_dtype()
        return x.to(dtype=target_dtype) if x.dtype != target_dtype else x

    def _cast_float_tensor_list(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        return [self._cast_float_tensor(x) for x in xs]

    def set_global_step(self, step: int):
        self.global_step = step

    # ------------------------------------------------------------------
    # Observation processing
    # ------------------------------------------------------------------

    def obs_processor(self, env_obs: dict) -> dict:
        """Map RLinf env observations to SmolVLA's processor format."""
        processed = {
            "observation.state": env_obs["states"],
            "observation.images.image": env_obs["main_images"],
            "observation.images.image2": env_obs.get("wrist_images"),
            "task": env_obs["task_descriptions"],
        }
        # Normalize to float in [0, 1]
        for key in ("observation.images.image", "observation.images.image2"):
            img = processed[key]
            if img is not None:
                img = img.type(torch.float32) / 255.0
                processed[key] = img
        return processed

    def prepare_images(self, batch: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Prepare images: resize with padding, normalize to [-1, 1]."""
        images, img_masks = [], []
        present_keys = [k for k in self.config.image_features if k in batch]
        missing_keys = [k for k in self.config.image_features if k not in batch]

        for key in present_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            img = img * 2.0 - 1.0
            mask = batch.get(f"{key}_padding_mask", torch.ones(img.shape[0], dtype=torch.bool, device=img.device)).bool()
            images.append(img)
            img_masks.append(mask)

        for _ in range(min(len(missing_keys), self.config.empty_cameras)):
            images.append(torch.ones_like(images[-1]) * -1)
            img_masks.append(torch.zeros_like(img_masks[-1]))

        return images, img_masks

    def prepare_state(self, batch: dict) -> torch.Tensor:
        state = batch[OBS_STATE]
        if state.ndim > 2:
            state = state[:, -1, :]
        return pad_vector(state, self.config.max_state_dim)

    def setup_wrappers(self, preprocessor, postprocessor):
        """Store SmolVLA processor pipelines (set by the model factory)."""
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor

    def input_transform(self, processed_obs: dict, transpose=True) -> dict:
        """Apply SmolVLA's preprocessor (tokenization, normalization)."""
        if self.preprocessor is not None:
            processed_obs = self.preprocessor(processed_obs)
        return processed_obs

    def output_transform(self, model_outputs: dict) -> dict:
        """Apply SmolVLA's postprocessor (unnormalization)."""
        if self.postprocessor is not None:
            for i in range(model_outputs["actions"].shape[1]):
                chunk = model_outputs["actions"][:, i, :]
                pa = self.postprocessor(chunk)
                if i == 0:
                    actions = pa.unsqueeze(1)
                else:
                    actions = torch.cat([actions, pa.unsqueeze(1)], dim=1)
            model_outputs["actions"] = actions
        return model_outputs

    # ------------------------------------------------------------------
    # Forward dispatch (BasePolicy interface)
    # ------------------------------------------------------------------

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        else:
            raise NotImplementedError(f"Forward type {forward_type} not supported")

    def sft_forward(self, data, **kwargs):
        """SFT training forward pass."""
        if isinstance(data, tuple):
            observation, actions = data
        else:
            observation = data["observation"]
            actions = data["actions"]

        device = next(self.parameters()).device
        images = observation.get("images") or self.prepare_images(observation)
        img_masks = observation.get("img_masks")
        lang_tokens = observation.get(f"{OBS_LANGUAGE_TOKENS}")
        lang_masks = observation.get(f"{OBS_LANGUAGE_ATTENTION_MASK}")
        state = observation.get("state") or (observation.get(OBS_STATE))

        loss = VLAFlowMatching.forward(self, images, img_masks, lang_tokens, lang_masks, state, actions)
        return loss.mean()

    def default_forward(self, forward_inputs: dict, **kwargs) -> dict[str, Any]:
        """Training forward: compute logprobs/values from stored chains."""
        compute_values = kwargs.get("compute_values", False)
        chains = self._cast_float_tensor(forward_inputs["chains"])
        denoise_inds = forward_inputs["denoise_inds"]

        images, img_masks, lang_tokens, lang_masks, state = self.preprocess_for_train(forward_inputs)
        images = self._cast_float_tensor_list(images)
        state = self._cast_float_tensor(state)

        device = chains.device
        images = [img.to(device) for img in images]
        img_masks = [m.to(device) for m in img_masks]
        state = state.to(device)

        log_probs, value_t, entropy = self.get_log_prob_value(
            images, img_masks, lang_tokens, lang_masks, state,
            chains, denoise_inds, compute_values,
        )

        log_probs = log_probs[:, :, : self.config.n_action_steps, : self.config.action_env_dim]
        entropy = entropy[:, :, : self.config.n_action_steps, : self.config.action_env_dim]
        log_probs = log_probs.mean(dim=1)
        entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[:, None]
        value_t = value_t.mean(dim=-1, keepdim=False)

        return {"logprobs": log_probs, "values": value_t, "entropy": entropy}

    # ------------------------------------------------------------------
    # Rollout inference
    # ------------------------------------------------------------------

    def preprocess_for_train(self, data: dict) -> tuple:
        """Build model-input tensors from rollout forward_inputs."""
        if all(k in data for k in ("obs_images", "obs_wrist_images", "obs_states")):
            to_process = {
                "observation.state": data["obs_states"],
                "observation.images.image": data["obs_images"].to(torch.float32) / 255.0,
                "observation.images.image2": data["obs_wrist_images"].to(torch.float32) / 255.0,
                "task": data.get("task_descriptions", ""),
            }
        else:
            raise KeyError("forward_inputs missing obs_images/obs_wrist_images/obs_states")

        processed = self.input_transform(to_process) if self.preprocessor else to_process

        if OBS_LANGUAGE_TOKENS in data and OBS_LANGUAGE_ATTENTION_MASK in data:
            lang_tokens = data[OBS_LANGUAGE_TOKENS]
            lang_masks = data[OBS_LANGUAGE_ATTENTION_MASK]
        elif "lang_tokens" in data and "lang_masks" in data:
            lang_tokens = data["lang_tokens"]
            lang_masks = data["lang_masks"]
        elif OBS_LANGUAGE_TOKENS in processed:
            lang_tokens = processed[OBS_LANGUAGE_TOKENS]
            lang_masks = processed[OBS_LANGUAGE_ATTENTION_MASK]
        else:
            raise KeyError("Need lang_tokens and lang_masks in forward_inputs or processor output")

        images, img_masks = self.prepare_images(processed)
        state = self.prepare_state(processed)
        images = self._cast_float_tensor_list(images)
        state = self._cast_float_tensor(state)
        return images, img_masks, lang_tokens, lang_masks, state

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: dict, mode: Literal["train", "eval"] = "train",
        compute_values=True, **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Rollout: process obs, denoise, return actions + training data."""
        processed_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(processed_obs)

        images, img_masks = self.prepare_images(processed_obs)
        lang_tokens = processed_obs[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = processed_obs[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        state = self.prepare_state(processed_obs)
        images = self._cast_float_tensor_list(images)
        state = self._cast_float_tensor(state)

        outputs = self.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state,
            mode=mode, compute_values=compute_values,
        )

        raw_actions = outputs["actions"]
        actions = raw_actions[:, : self.config.n_action_steps, :]
        original_action_dim = self.config.action_env_dim
        actions = actions[:, :, :original_action_dim]

        # postprocess
        post_actions = []
        for i in range(actions.shape[1]):
            post_actions.append(self.postprocessor(actions[:, i, :]))
        actions = torch.stack(post_actions, dim=1)

        forward_inputs = {
            "chains": outputs["chains"],
            "denoise_inds": outputs["denoise_inds"],
            "obs_images": env_obs.get("main_images"),
            "obs_wrist_images": env_obs.get("wrist_images"),
            "obs_states": env_obs.get("states"),
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
            "task_descriptions": env_obs.get("task_descriptions"),
        }

        result = {
            "prev_logprobs": outputs["prev_logprobs"],
            "prev_values": outputs["prev_values"],
            "forward_inputs": forward_inputs,
        }
        return actions, result

    # ------------------------------------------------------------------
    # Denoising
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state,
                       noise=None, mode="train", compute_values=True, **kwargs):
        """Full denoising inference."""
        bsize, device = state.shape[0], state.device
        num_steps = self.config.num_steps

        if noise is None:
            action_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(action_shape, device)
        noise = self._cast_float_tensor(noise)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state)
        pre_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        (prefix_output, _), past_key_values = self.vlm_with_expert.forward(
            attention_mask=pre_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True, fill_kv_cache=True,
        )

        x_t = noise
        chains, log_probs, values = [x_t], [], []

        if self.use_vlm_value:
            values_vlm = self.get_value_from_vlm(prefix_output)
        if self.config.joint_logprob:
            initial_log_prob = self.get_logprob_norm(
                x_t, torch.zeros_like(noise), torch.ones_like(noise))
            log_probs.append(initial_log_prob)

        if mode == "eval":
            denoise_inds = torch.tensor([-1] * num_steps)
        elif mode == "train":
            if self.config.joint_logprob:
                denoise_inds = torch.arange(num_steps)
            elif self.config.ignore_last:
                denoise_inds = torch.tensor([random.randint(0, num_steps - 2)] * num_steps)
            else:
                denoise_inds = torch.tensor([random.randint(0, num_steps - 1)] * num_steps)
        denoise_inds = denoise_inds[None].repeat(bsize, 1)

        for idx in range(num_steps):
            sample_mode = "train" if idx == denoise_inds[0][idx].item() else "eval"
            x_t_prev = x_t
            x_t_mean, x_t_std, value_t = self.sample_mean_var_val(
                x_t, idx, state, prefix_pad_masks, past_key_values,
                sample_mode, num_steps, compute_values)
            x_t = x_t_mean + self.sample_noise(x_t.shape, device) * x_t_std
            log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)
            values.append(value_t)
            chains.append(x_t)
            log_probs.append(log_prob)

        x_0 = x_t
        chains = torch.stack(chains, dim=1)
        log_probs = torch.stack(log_probs, dim=1)[
            :, :, : self.config.n_action_steps, : self.config.action_env_dim]

        if self.config.joint_logprob:
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[torch.arange(log_probs.shape[0]), denoise_inds[:, 0]]

        if self.use_vlm_value:
            values = values_vlm[:, None]
        else:
            values = torch.stack(values, dim=1).mean(dim=-1, keepdim=True)

        return {
            "actions": x_0, "chains": chains,
            "prev_logprobs": log_probs, "prev_values": values,
            "denoise_inds": denoise_inds,
        }

    # ------------------------------------------------------------------
    # Denoising step helpers
    # ------------------------------------------------------------------

    def sample_mean_var_val(self, x_t, idx, state, prefix_pad_masks,
                            past_key_values, mode, denoise_steps, compute_values=True):
        """Single denoising step: predict velocity, compute mean/std/value."""
        bsize, device = state.shape[0], state.device
        if isinstance(idx, int):
            idx = torch.tensor(idx).expand(bsize)
        x_t = self._cast_float_tensor(x_t)

        noise_level = self._get_noise_level()
        timesteps = torch.linspace(1, 1.0 / denoise_steps, denoise_steps, device=device)
        timesteps = torch.cat([timesteps, torch.zeros(1, device=device)])

        t_input = timesteps[idx]
        delta = timesteps[idx] - timesteps[idx + 1]

        suffix_out = self.get_suffix_out(state, prefix_pad_masks, past_key_values, x_t, t_input)
        v_t = self.action_out_proj(suffix_out)

        if self.config.add_value_head and compute_values and not self.config.value_after_vlm:
            if self.config.chunk_critic_input:
                sv = suffix_out[:, : self.config.action_chunk].mean(dim=1)
            else:
                sv = suffix_out.mean(dim=1)
            if self.config.detach_critic_input:
                sv = sv.detach()
            value_t = self.value_head(sv).squeeze(-1)
        else:
            value_t = torch.zeros(bsize, device=device)

        delta = delta[:, None, None].expand_as(x_t)
        t_input = t_input[:, None, None].expand_as(x_t)
        x0_pred = x_t - v_t * t_input
        x1_pred = x_t + v_t * (1 - t_input)

        if mode == "eval":
            x_t_mean = (1 - (t_input - delta)) * x0_pred + (t_input - delta) * x1_pred
            x_t_std = torch.zeros_like(t_input)
        else:
            if self.config.noise_method == "flow_ode":
                x_t_mean = (1 - (t_input - delta)) * x0_pred + (t_input - delta) * x1_pred
                x_t_std = torch.zeros_like(t_input)
            elif self.config.noise_method == "flow_sde":
                safe_t = torch.where(timesteps == 1, timesteps[1], timesteps)
                sigmas = noise_level * torch.sqrt(timesteps / (1 - safe_t))[:-1]
                sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
                x0_w = torch.ones_like(t_input) - (t_input - delta)
                x1_w = t_input - delta - sigma_i**2 * delta / (2 * t_input)
                x_t_mean = x0_pred * x0_w + x1_pred * x1_w
                x_t_std = torch.sqrt(delta) * sigma_i
            elif self.config.noise_method == "flow_cps":
                pi = torch.pi
                cos_t = torch.cos(pi * noise_level / 2).to(device)
                sin_t = torch.sin(pi * noise_level / 2).to(device)
                x_t_mean = x0_pred * (1 - (t_input - delta)) + x1_pred * ((t_input - delta) * cos_t)
                x_t_std = (t_input - delta) * sin_t
            elif self.config.noise_method == "flow_noise":
                x_t_mean = (1 - (t_input - delta)) * x0_pred + (t_input - delta) * x1_pred
                x_t_std = self.noise_head(suffix_out)
            else:
                raise ValueError(f"Unknown noise_method: {self.config.noise_method}")

        return x_t_mean, x_t_std, value_t

    def _get_noise_level(self):
        if not self.config.noise_anneal:
            return torch.tensor(self.config.noise_level)
        noise_s, noise_e, steps = self.config.noise_params
        level = noise_s + (noise_e - noise_s) * min(self.global_step, steps) / steps
        return torch.tensor(level)

    def get_suffix_out(self, state, prefix_pad_masks, past_key_values, x_t, timestep):
        """One VLM forward for the suffix (noisy action + time) tokens."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        prefix_offsets = prefix_pad_masks.sum(dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=True, fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1][:, -self.config.chunk_size :]
        return self._cast_float_tensor(suffix_out)

    # ------------------------------------------------------------------
    # Logprob / value / entropy computation for training
    # ------------------------------------------------------------------

    def get_log_prob_value(self, images, img_masks, lang_tokens, lang_masks, state,
                           chains, denoise_inds, compute_values=False):
        """Recompute logprobs/values from stored denoising chains."""
        chains = self._cast_float_tensor(chains)
        state = self._cast_float_tensor(state)
        images = self._cast_float_tensor_list(images)

        bsize = state.shape[0]
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state)
        pre_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        (_, _), past_key_values = self.vlm_with_expert.forward(
            attention_mask=pre_att_2d, position_ids=prefix_ids,
            past_key_values=None, inputs_embeds=[prefix_embs, None],
            use_cache=True, fill_kv_cache=True,
        )

        log_probs_list, values_list, entropy_list = [], [], []

        if self.config.joint_logprob:
            num_steps = self.config.num_steps
            init_lp = self.get_logprob_norm(chains[:, 0], torch.zeros_like(chains[:, 0]),
                                            torch.ones_like(chains[:, 0]))
            log_probs_list.append(init_lp)
            entropy_list.append(self.gaussian_entropy(torch.ones_like(chains[:, 0])))
        else:
            num_steps = 1

        for idx in range(num_steps):
            di = denoise_inds[:, idx]
            x_pre, x_nxt = chains[torch.arange(bsize), di], chains[torch.arange(bsize), di + 1]
            x_t_mean, x_t_std, value_t = self.sample_mean_var_val(
                x_pre, di, state, prefix_pad_masks, past_key_values,
                "train", self.config.num_steps, compute_values)
            log_probs_list.append(self.get_logprob_norm(x_nxt, x_t_mean, x_t_std))
            entropy_list.append(self.gaussian_entropy(x_t_std))
            values_list.append(self.get_value_from_vlm(prefix_output) if self.use_vlm_value else value_t)

        log_probs = torch.stack(log_probs_list, dim=1)
        values = torch.stack(values_list, dim=1)

        if self.config.noise_method == "flow_noise":
            entropy = torch.stack(entropy_list, dim=1)
        else:
            entropy = torch.zeros_like(log_probs)

        return log_probs, values, entropy

    def get_logprob_norm(self, sample, mu, sigma):
        """Gaussian log-likelihood: log p(x | mu, sigma)."""
        if self.config.safe_get_logprob:
            return -((sample - mu) ** 2)
        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
        const = -torch.log(sigma_safe) - 0.5 * math.log(2 * math.pi)
        exp = -0.5 * ((sample - mu) / sigma_safe) ** 2
        return torch.where(mask, torch.zeros_like(exp), const + exp)

    def gaussian_entropy(self, sigma):
        sigma_safe = torch.where(sigma == 0, torch.ones_like(sigma), sigma)
        return 0.5 * torch.log(2 * math.pi * math.e * (sigma_safe ** 2))

    def get_value_from_vlm(self, prefix_output):
        """Extract value estimate from VLM prefix output."""
        if self.config.simulator_type != "libero":
            raise ValueError(f"Unsupported sim: {self.config.simulator_type}")

        camera_num = 2
        if self.config.value_vlm_mode == "mean_token":
            mask = [True] * 256 * camera_num + [False] * (prefix_output.shape[1] - 256 * camera_num)
        elif self.config.value_vlm_mode == "last_token":
            mask = [False] * (prefix_output.shape[1] - 1) + [True]
        else:
            mask = [True] + [False] * (prefix_output.shape[1] - 1)

        out = prefix_output[:, mask, :].mean(dim=1)
        out = self._cast_float_tensor(out)
        return self.value_head(out)[:, 0]

    # ------------------------------------------------------------------
    # Freezing
    # ------------------------------------------------------------------

    def freeze_vlm(self):
        """Freeze VLM backbone when training expert only."""
        if self.config.train_expert_only:
            self.vlm_with_expert.eval()
            for param in self.vlm_with_expert.vlm.parameters():
                param.requires_grad = False

    def enable_torch_compile(self, mode: str = "max-autotune-no-cudagraphs"):
        self.sample_actions = torch.compile(self.sample_actions, mode=mode)
        self.forward = torch.compile(self.forward, mode=mode)
