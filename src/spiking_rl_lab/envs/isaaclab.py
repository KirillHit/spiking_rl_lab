"""Build an Isaac Lab environment and wrap it for skrl."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from spiking_rl_lab.core.exception import EnvironmentCreationError
from spiking_rl_lab.envs.base_env import BaseEnvBackend
from spiking_rl_lab.envs.builder import register_env

if TYPE_CHECKING:
    from skrl.envs.wrappers.torch import Wrapper


@register_env("isaaclab")
class IsaacLabBackend(BaseEnvBackend):
    """Isaac Lab environment backend."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseEnvBackend.Config):
        """Isaac Lab backend configuration."""

        id: str
        n_envs: int = 64
        device: str = "cuda:0"
        render: bool = False

        def __post_init__(self) -> None:
            """Validate environment backend parameters."""
            if self.n_envs < 1:
                msg = f"Number of environments must be >= 1 (got {self.n_envs})"
                raise ValueError(msg)

    def build(self) -> Wrapper:
        """Build an Isaac Lab environment and wrap it for skrl."""
        import gymnasium as gym
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from skrl.envs.wrappers.torch import wrap_env

        try:
            env_cfg = parse_env_cfg(
                self._cfg.id,
                device=self._cfg.device,
                num_envs=self._cfg.n_envs,
            )
            env_cfg.compute_final_obs = True
            if self._cfg.render:
                from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

                env_cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg()]
            env = gym.make(self._cfg.id, cfg=env_cfg)
        except Exception as exc:
            msg = f"Failed to create Isaac Lab environment '{self._cfg.id}': {exc}"
            raise EnvironmentCreationError(msg) from exc

        try:
            wrapped_env = wrap_env(env, wrapper="isaaclab", verbose=False)
        except Exception as exc:
            with suppress(Exception):
                env.close()
            msg = f"Failed to wrap Isaac Lab environment '{self._cfg.id}': {exc}"
            raise EnvironmentCreationError(msg) from exc

        return wrapped_env
