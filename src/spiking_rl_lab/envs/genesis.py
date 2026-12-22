"""Genesis Control backend using the native batched Torch API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from gymnasium.spaces import Box
from skrl.envs.wrappers.torch import Wrapper

from spiking_rl_lab.core.exception import EnvironmentCreationError
from spiking_rl_lab.envs.base_env import BaseEnvBackend
from spiking_rl_lab.envs.builder import register_env

if TYPE_CHECKING:
    from genesis_control import GenesisTensorSpec, GenesisVecEnv


def _box(spec: GenesisTensorSpec) -> Box:
    low = spec.low if spec.low is not None else -float("inf")
    high = spec.high if spec.high is not None else float("inf")
    return Box(
        low.detach().cpu().numpy() if isinstance(low, torch.Tensor) else low,
        high.detach().cpu().numpy() if isinstance(high, torch.Tensor) else high,
        shape=spec.shape,
        dtype=torch.empty(0, dtype=spec.dtype, device="cpu").numpy().dtype,
    )


class GenesisWrapper(Wrapper):
    """Adapt explicit Genesis resets to the trainer's same-step vector API."""

    def __init__(self, env: GenesisVecEnv) -> None:
        """Convert space metadata once when creating the wrapper."""
        super().__init__(env)
        self._observation_space = _box(env.observation_spec)
        self._action_space = _box(env.action_spec)

    @property
    def observation_space(self) -> Box:
        """Return the observation space of one environment."""
        return self._observation_space

    @property
    def action_space(self) -> Box:
        """Return the action space of one environment."""
        return self._action_space

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset the full batch."""
        self._env.reset()
        return self._env.observe(), {}

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Keep pre-reset observations for time-limit bootstrapping."""
        obs, rewards, terminated, truncated, info = self._env.step(actions)
        done = terminated | truncated
        if done.any():
            info = {**info, "final_obs": {"policy": obs.clone()}}
            self._env.reset(done)
            obs = self._env.observe()
        return obs, rewards.view(-1, 1), terminated.view(-1, 1), truncated.view(-1, 1), info

    def state(self) -> None:
        """Genesis Control has no separate privileged state."""

    def render(self) -> None:
        """Leave viewer updates to the Genesis simulation step."""

    def close(self) -> None:
        """Release the scene and the Genesis runtime."""
        import genesis as gs

        try:
            self._env.close()
        finally:
            gs.destroy()


@register_env("genesis")
class GenesisBackend(BaseEnvBackend):
    """Genesis Control environment backend."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseEnvBackend.Config):
        """Genesis Control environment parameters."""

        id: str
        n_envs: int = 1
        render: bool = False
        kwargs: dict[str, Any] = field(default_factory=dict)

    def build(self) -> GenesisWrapper:
        """Build a single batched Genesis scene."""
        # imgui-bundle forces X11 on Wayland, even for headless Genesis scenes.
        if not self._cfg.render and os.getenv("XDG_SESSION_TYPE") == "wayland":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import genesis as gs
        from genesis_control import make

        gs.init(
            logging_level="warning",
            performance_mode=True,
            use_deterministic_algorithms=True,
        )
        try:
            env = make(
                self._cfg.id,
                num_envs=self._cfg.n_envs,
                render_mode="human" if self._cfg.render else None,
                **self._cfg.kwargs,
            )
            return GenesisWrapper(env)
        except Exception as exc:
            gs.destroy()
            msg = f"Failed to create Genesis environment '{self._cfg.id}': {exc}"
            raise EnvironmentCreationError(msg) from exc
