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

import numpy as np
import torch
from omegaconf import ListConfig

from rlinf.algorithms.registry import policy_loss
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler.worker.worker import Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.nested_dict_process import put_tensor_device, split_dict_to_chunk
from rlinf.utils.utils import (
    clear_memory,
    cpu_weight_swap,
    masked_mean,
    retrieve_model_state_dict_in_cpu,
)
from rlinf.workers.actor.fsdp_actor_worker import (
    EmbodiedFSDPActor,
    process_nested_dict_for_train,
)


class EmbodiedPolicyFlowFSDPActor(EmbodiedFSDPActor):
    """Embodied FSDP actor worker for PolicyFlow (ICLR 2026) with off-policy support.

    PolicyFlow uses velocity field differences at interpolation points
    to approximate the importance ratio, avoiding costly log-likelihood
    computation through the full denoising chain.
    """

    # =======================================================================
    # Initialization
    # =======================================================================

    def init_worker(self) -> None:
        """Initialize actor and optional rollout model for off-policy."""
        super().init_worker()
        self.ref_policy_state_dict = None
        self.offload_model_buffer = {}

        # pre-compute dt from num_steps
        self._pf_dt = 1.0 / max(
            float(self.cfg.actor.model.get("num_steps", 10)), 1
        )

        # reference model for recomputing v_hat
        self._keep_ref_model = bool(
            self.cfg.algorithm.get("keep_ref_model", True)
        )
        if self._keep_ref_model:
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)

    # =======================================================================
    # Rollout Data Handling
    # =======================================================================

    def _extract_policyflow_inputs(self, forward_inputs: dict) -> dict:
        """Extract z (initial noise) and phi1_hat (reference flow output) from chains.

        Args:
            forward_inputs: Dict containing 'chains' [B, num_steps+1, C, D]

        Returns:
            Dict with 'z' [B, C, D], 'phi1_hat' [B, C, D], and 'model_action' [B, C, D].
        """
        chains = forward_inputs.get("chains")
        if chains is None:
            raise KeyError(
                "forward_inputs must contain 'chains' for PolicyFlow training"
            )

        z = chains[:, 0]  # [B, C, D]
        phi1_hat = chains[:, -1]  # [B, C, D]
        # use model_action if available, else action
        model_action = forward_inputs.get(
            "model_action", forward_inputs.get("action")
        )
        if model_action is None:
            raise KeyError(
                "forward_inputs must contain 'action' or 'model_action'"
            )

        # reshape action to [B, C, D]
        if model_action.dim() == 2:
            C = phi1_hat.shape[1]
            D = phi1_hat.shape[2]
            model_action = model_action.reshape(-1, C, D)

        return {
            "z": z,
            "phi1_hat": phi1_hat,
            "model_action": model_action,
        }

    def _precompute_policyflow_inputs(
        self, rollout_batch: dict
    ) -> dict:
        """Pre-compute PolicyFlow training inputs: sample t, compute x_t.

        Mutates rollout_batch in-place by adding:
            pf_z, pf_phi1_hat, pf_model_action, pf_timesteps, pf_x_t

        Returns rollout_batch (mutated).
        """
        forward_inputs = rollout_batch.get("forward_inputs", {})
        pf_inputs = self._extract_policyflow_inputs(forward_inputs)

        z = pf_inputs["z"]
        B = z.shape[0]

        # sample timestep t ~ Uniform(0, 1) for each sample
        device = z.device if z.device.type != "cpu" else torch.device("cpu")
        timesteps = torch.rand(B, device=device, dtype=torch.float32)  # [B]

        # x_t = (1-t)*z + t*phi1_hat
        t_bc = timesteps.view(B, *([1] * (z.ndim - 1)))  # [B, 1, 1, ...]
        x_t = (1.0 - t_bc) * z + t_bc * pf_inputs["phi1_hat"]

        rollout_batch["pf_z"] = pf_inputs["z"]
        rollout_batch["pf_phi1_hat"] = pf_inputs["phi1_hat"]
        rollout_batch["pf_model_action"] = pf_inputs["model_action"]
        rollout_batch["pf_timesteps"] = timesteps
        rollout_batch["pf_x_t"] = x_t

        return rollout_batch

    def _save_ref_state_dict(self) -> None:
        """Save current model weights as reference for v_hat computation."""
        if self._keep_ref_model:
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)

    @Worker.timer("actor/policyflow_precompute_v_hat")
    def _recompute_v_old(
        self, rollout_batch: dict
    ) -> torch.Tensor:
        """Recompute reference velocity v_hat at interpolation points.

        Computes v_hat using the reference model weights (captured at the
        start of this training epoch via _save_ref_state_dict), which match
        the weights used during rollout data collection.

        For off-policy (tau<1): builds a temporary model with lagged weights.

        Returns:
            v_hat tensor [B, C, D] placed on x_t's device.
        """
        x_t = rollout_batch["pf_x_t"]
        timesteps = rollout_batch["pf_timesteps"]
        micro_bs = self.cfg.actor.micro_batch_size
        B = x_t.shape[0]

        # build reference model for recomputing v_hat
        tau = self._get_current_policyflow_tau()
        if tau >= 1.0:
            # on-policy: use current model with cpu_weight_swap to reference weights
            ref_model = self.model
            cleanup_ref_model = False
        else:
            # off-policy: build a temporary model with lagged rollout weights
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)

            ref_model = self.model_provider_func()
            ref_model.load_state_dict(self.get_rollout_state_dict(), strict=False)
            ref_model.eval()
            ref_model.requires_grad_(False)
            ref_model.to(self.device)
            cleanup_ref_model = True

        v_hat_buffer = []
        with torch.no_grad():
            for start in range(0, B, micro_bs):
                end = min(start + micro_bs, B)

                fi_slice = self._slice_batch(rollout_batch, start, end)
                pf_inputs = {
                    "x_t": x_t[start:end].to(self.device),
                    "timesteps": timesteps[start:end].to(self.device),
                }
                fi_slice_device = put_tensor_device(fi_slice, self.device)

                if tau >= 1.0:
                    with cpu_weight_swap(
                        self.model,
                        self.ref_policy_state_dict,
                        self.offload_model_buffer,
                    ):
                        out = ref_model(
                            forward_type=ForwardType.POLICYFLOW,
                            forward_inputs=fi_slice_device,
                            policyflow_inputs=pf_inputs,
                            compute_values=False,
                        )
                else:
                    out = ref_model(
                        forward_type=ForwardType.POLICYFLOW,
                        forward_inputs=fi_slice_device,
                        policyflow_inputs=pf_inputs,
                        compute_values=False,
                    )

                v_hat_buffer.append(out["v_theta"].detach().cpu())

        if cleanup_ref_model:
            del ref_model
            clear_memory()

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)

        v_hat = torch.cat(v_hat_buffer, dim=0).to(x_t.device)
        return v_hat

    def _get_current_policyflow_tau(self) -> float:
        """Return scalar or linearly annealed tau."""
        tau = self.cfg.algorithm.get("pf_tau", 1.0)
        if isinstance(tau, ListConfig):
            tau = list(tau)
        if isinstance(tau, (list, tuple)):
            start_tau, end_tau = float(tau[0]), float(tau[1])
            start_step, end_step = int(tau[2]), int(tau[3])
            step = int(getattr(self, "version", 0))
            if step <= start_step:
                return start_tau
            if step >= end_step:
                return end_tau
            ratio = (
                0.0
                if start_step == end_step
                else ((step - start_step) / float(end_step - start_step))
            )
            return start_tau + ratio * (end_tau - start_tau)
        return float(tau)

    def get_rollout_state_dict(self) -> dict:
        """Return EMA cache when tau<1, else parent behavior."""
        tau = self._get_current_policyflow_tau()
        if tau < 1.0 and hasattr(self, "rollout_model_state_dict"):
            return self.rollout_model_state_dict
        return self._get_onpolicy_state_dict()

    def _get_onpolicy_state_dict(self) -> dict:
        """Standard on-policy state dict from the training model."""
        return self.get_model_state_dict(cpu_offload=False, full_state_dict=False)

    def _slice_batch(
        self, batch: dict, start: int, end: int
    ) -> dict:
        """Slice batch tensors along the batch dimension."""
        ret = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                ret[key] = value[start:end]
            elif isinstance(value, dict):
                ret[key] = self._slice_batch(value, start, end)
            else:
                ret[key] = value
        return ret

    # =======================================================================
    # Training Loop
    # =======================================================================

    @Worker.timer("run_training")
    def run_training(self) -> None:
        """Run PolicyFlow training."""
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        self.model.train()
        rollout_size = (
            self.rollout_batch["prev_logprobs"].shape[0]
            * self.rollout_batch["prev_logprobs"].shape[1]
        )
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        shuffle_id = torch.randperm(rollout_size, generator=g)

        with torch.no_grad():
            self.rollout_batch = process_nested_dict_for_train(
                self.rollout_batch, shuffle_id
            )
            # pre-compute policyflow inputs
            self._precompute_policyflow_inputs(self.rollout_batch)

        # save reference model weights (before this epoch's update)
        self._save_ref_state_dict()

        # recompute reference velocity v_hat (will use ref weights via cpu_weight_swap)
        with torch.no_grad():
            v_hat = self._recompute_v_old(self.rollout_batch)
            self.rollout_batch["pf_v_hat"] = v_hat
            clear_memory()

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )

        rollout_size = self.rollout_batch["pf_z"].size(0)
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        assert rollout_size % batch_size_per_rank == 0, (
            f"{rollout_size} is not divisible by {batch_size_per_rank}"
        )
        metrics = {}
        update_epoch = self.cfg.algorithm.get("update_epoch", 1)
        for _ in range(update_epoch):
            rollout_dataloader_iter = split_dict_to_chunk(
                self.rollout_batch,
                rollout_size // batch_size_per_rank,
            )
            for train_global_batch in rollout_dataloader_iter:
                train_global_batch_size = train_global_batch["pf_z"].shape[0]
                assert (
                    train_global_batch_size
                    == self.cfg.actor.global_batch_size
                    // torch.distributed.get_world_size()
                )
                assert train_global_batch_size % self.cfg.actor.micro_batch_size == 0, (
                    f"{train_global_batch_size=}, {self.cfg.actor.micro_batch_size}"
                )

                train_micro_batch = split_dict_to_chunk(
                    train_global_batch,
                    train_global_batch_size // self.cfg.actor.micro_batch_size,
                )

                self.optimizer.zero_grad()
                for idx, batch in enumerate(train_micro_batch):
                    batch = put_tensor_device(
                        batch,
                        f"{Worker.torch_device_type}:{int(os.environ['LOCAL_RANK'])}",
                    )
                    backward_ctx = self.before_micro_batch(
                        self.model,
                        is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                    )

                    loss, metrics_data = self.policyflow_forward_and_loss(batch)

                    if self.enable_sft_co_train:
                        self._train_sft_epoch(metrics_data, loss)

                    loss /= self.gradient_accumulation
                    with backward_ctx:
                        self.grad_scaler.scale(loss).backward()

                    metrics_data["actor/total_loss"] = loss.detach().item()
                    append_to_dict(metrics, metrics_data)
                    # avoid gpu memory leak
                    train_micro_batch[idx] = None
                    del batch, loss, metrics_data

                self.torch_platform.empty_cache()

                grad_norm, lr_list = self.optimizer_step()
                data = {
                    "actor/grad_norm": grad_norm,
                    "actor/lr": lr_list[0],
                }
                if len(lr_list) > 1:
                    data["critic/lr"] = lr_list[1]
                append_to_dict(metrics, data)
        # put LR scheduler step here
        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        clear_memory()
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        return mean_metric_dict

    def policyflow_forward_and_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict]:
        """PolicyFlow forward pass and loss computation."""
        # --- 1. forward pass: compute current v_theta at interpolation points ---
        forward_inputs = batch["forward_inputs"]
        x_t_input = batch["pf_x_t"]
        timesteps = batch["pf_timesteps"]

        pf_inputs = {
            "x_t": x_t_input,
            "timesteps": timesteps,
        }

        compute_values = self.cfg.algorithm.adv_type == "gae"
        with self.amp_context:
            output_dict = self.model(
                forward_type=ForwardType.POLICYFLOW,
                forward_inputs=forward_inputs,
                policyflow_inputs=pf_inputs,
                compute_values=compute_values,
            )

        v_theta = output_dict["v_theta"]
        v_hat = batch["pf_v_hat"]
        z = batch["pf_z"]
        phi1_hat = batch["pf_phi1_hat"]
        model_action = batch["pf_model_action"]

        # --- 2. loss computation ---
        # shapes: [B, action_chunk, action_dim]
        v_theta = v_theta[:, : z.shape[1], : z.shape[2]]
        v_hat = v_hat[:, : z.shape[1], : z.shape[2]]
        z = z[:, : z.shape[1], : z.shape[2]]
        phi1_hat = phi1_hat[:, : z.shape[1], : z.shape[2]]
        model_action = model_action[:, : z.shape[1], : z.shape[2]]

        loss_mask = batch.get("loss_mask", None)

        sigma = float(self.cfg.algorithm.get("pf_sigma", 0.02))
        w_b = float(self.cfg.algorithm.get("pf_w_b", 0.0))
        w_g = float(self.cfg.algorithm.get("pf_w_g", 0.0))
        clip_ratio_low = self.cfg.algorithm.get("clip_ratio_low", 0.2)
        clip_ratio_high = self.cfg.algorithm.get("clip_ratio_high", 0.2)

        loss, metrics_data = policy_loss(
            loss_type="policyflow",
            task_type="embodied",
            v_theta=v_theta,
            v_hat=v_hat,
            z=z,
            phi1_hat=phi1_hat,
            action=model_action,
            timesteps=timesteps,
            advantages=batch["advantages"],
            loss_mask=loss_mask,
            clip_ratio_low=clip_ratio_low,
            clip_ratio_high=clip_ratio_high,
            w_b=w_b,
            w_g=w_g,
            sigma=sigma,
            dt=self._pf_dt,
        )

        # --- 3. optional critic loss ---
        if (
            compute_values
            and "values" in output_dict
            and output_dict["values"] is not None
        ):
            critic_loss = self._compute_critic_loss(
                values=output_dict["values"],
                returns=batch.get("returns"),
                prev_values=batch.get("prev_values"),
                loss_mask=loss_mask,
            )
            if critic_loss is not None:
                loss = loss + critic_loss
                metrics_data["critic/value_loss"] = critic_loss.detach().item()

        # --- 4. entropy bonus ---
        if self.cfg.algorithm.get("entropy_bonus", 0) > 0:
            entropy = -v_theta.norm(dim=(-2, -1)).mean()
            entropy_loss = self.cfg.algorithm.entropy_bonus * entropy
            loss = loss - entropy_loss
            metrics_data["actor/entropy_loss"] = entropy_loss.detach().item()

        return loss, metrics_data

    def _compute_critic_loss(
        self,
        values: torch.Tensor,
        returns: torch.Tensor,
        prev_values: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE or clipped value loss for the critic."""
        if returns is None or prev_values is None:
            return None

        value_clip = self.cfg.algorithm.get("value_clip", 0.2)
        huber_delta = self.cfg.algorithm.get("huber_delta", 10.0)

        # ensure same shape
        if values.dim() > returns.dim():
            values = values.squeeze(-1)
        if prev_values.dim() > returns.dim():
            prev_values = prev_values.squeeze(-1)

        # clipped value loss (same as PPO)
        value_pred_clipped = prev_values + (values - prev_values).clamp(
            -value_clip, value_clip
        )

        # huber loss
        delta = (returns - values).abs()
        quad = delta.clamp(max=huber_delta) ** 2 * 0.5
        lin = delta * huber_delta - huber_delta**2 * 0.5
        value_loss_original = torch.where(delta <= huber_delta, quad, lin)

        delta_clipped = (returns - value_pred_clipped).abs()
        quad_clipped = delta_clipped.clamp(max=huber_delta) ** 2 * 0.5
        lin_clipped = delta_clipped * huber_delta - huber_delta**2 * 0.5
        value_loss_clipped = torch.where(
            delta_clipped <= huber_delta, quad_clipped, lin_clipped
        )

        value_loss = torch.max(value_loss_original, value_loss_clipped)
        if loss_mask is not None:
            value_loss = masked_mean(value_loss, loss_mask)
        else:
            value_loss = value_loss.mean()

        return value_loss
