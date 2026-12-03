"""Linear network node implementations."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from spiking_rl_lab.networks.nodes.base_node import BaseNode
from spiking_rl_lab.networks.nodes.builder import register_node
from spiking_rl_lab.networks.shape import DenseTensorShape, TensorShape, require_shape

if TYPE_CHECKING:
    from spiking_rl_lab.networks.state import ListState


@register_node("linear")
class LinearNode(BaseNode):
    """Dense linear layer node.

    Linear nodes are for flat MLP-style tensors shaped ``[batch, features]``.
    Use convolutional nodes for channel-first sequence or image tensors.
    """

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(BaseNode.Config):
        """Linear layer configuration."""

        out_features: int
        bias: bool = True
        weight_init: Literal["kaiming", "orthogonal"] = "kaiming"

        def validate(self) -> None:
            """Require a supported weight initialization."""
            if self.weight_init not in {"kaiming", "orthogonal"}:
                msg = f"Unsupported weight initialization: {self.weight_init!r}"
                raise ValueError(msg)

    def __init__(self, cfg: Config, input_shape: TensorShape) -> None:
        """Initialize the node."""
        super().__init__(cfg, input_shape)
        dense_shape = require_shape("Node 'linear' input", input_shape, DenseTensorShape)
        self._layer = nn.Linear(
            in_features=dense_shape.features,
            out_features=cfg.out_features,
            bias=cfg.bias,
        )
        self._output_shape = TensorShape.dense(cfg.out_features)

    @property
    def output_shape(self) -> TensorShape:
        """Return output shape."""
        return self._output_shape

    def initialize_parameters(self) -> None:
        """Initialize the layer parameters."""
        nn.init.kaiming_normal_(self._layer.weight, mode="fan_in", nonlinearity="relu")
        if self._cfg.weight_init == "orthogonal":
            nn.init.orthogonal_(self._layer.weight, gain=math.sqrt(2))
        if self._layer.bias is not None:
            nn.init.constant_(self._layer.bias, 0)

    def forward(
        self,
        inputs: torch.Tensor,
        state: ListState | None = None,
    ) -> tuple[torch.Tensor, ListState | None]:
        """Run the linear layer."""
        return self._layer(inputs), None
