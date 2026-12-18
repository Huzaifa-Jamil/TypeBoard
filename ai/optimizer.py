"""Adam optimizer implemented manually for the TypeBoard ANN.

For each parameter ``theta`` with gradient ``g`` at step ``t``::

    m_t = beta1 * m_{t-1} + (1 - beta1) * g
    v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
    m_hat = m_t / (1 - beta1^t)
    v_hat = v_t / (1 - beta2^t)
    theta = theta - learning_rate * m_hat / (sqrt(v_hat) + epsilon)

Arrays are updated in place so the model's parameter dictionary stays valid.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = ["Adam", "AdamOptimizer"]


class Adam:
    """Manual Adam optimizer with bias correction and optional gradient clipping."""

    def __init__(
        self,
        parameters: Mapping[str, np.ndarray],
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
        clip_norm: float | None = None,
        *,
        lr: float | None = None,
    ) -> None:
        if lr is not None:
            learning_rate = lr
        if not isinstance(parameters, Mapping) or not parameters:
            raise ValueError("parameters must be a non-empty mapping of name -> array")
        if learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("learning_rate must be a positive finite number")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError("beta1 must be in [0, 1)")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError("beta2 must be in [0, 1)")
        if epsilon <= 0 or not np.isfinite(epsilon):
            raise ValueError("epsilon must be a positive finite number")
        if weight_decay < 0 or not np.isfinite(weight_decay):
            raise ValueError("weight_decay must be a non-negative finite number")
        if clip_norm is not None and (clip_norm <= 0 or not np.isfinite(clip_norm)):
            raise ValueError("clip_norm must be a positive finite number or None")

        self.parameters = parameters  # references to model arrays
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.weight_decay = float(weight_decay)
        self.clip_norm = float(clip_norm) if clip_norm is not None else None
        self.t = 0

        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        for name, parameter in parameters.items():
            array = np.asarray(parameter)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"parameter {name!r} contains NaN or infinite values")
            self.m[name] = np.zeros_like(array, dtype=np.float64)
            self.v[name] = np.zeros_like(array, dtype=np.float64)

    @property
    def lr(self) -> float:
        return self.learning_rate

    @lr.setter
    def lr(self, value: float) -> None:
        if value <= 0 or not np.isfinite(value):
            raise ValueError("learning_rate must be a positive finite number")
        self.learning_rate = float(value)

    def step(self, gradients: Mapping[str, np.ndarray]) -> None:
        """Apply one Adam update using the supplied parameter gradients."""
        if not isinstance(gradients, Mapping):
            raise TypeError("gradients must be a mapping")
        expected = set(self.parameters.keys())
        provided = set(gradients.keys())
        if provided != expected:
            missing = sorted(expected - provided)
            extra = sorted(provided - expected)
            raise ValueError(
                f"gradient keys do not match parameters (missing={missing}, extra={extra})"
            )

        checked: dict[str, np.ndarray] = {}
        for name in self.parameters:
            param = self.parameters[name]
            grad = np.asarray(gradients[name], dtype=np.float64)
            if grad.shape != param.shape:
                raise ValueError(
                    f"gradient {name!r} shape {grad.shape} does not match parameter shape {param.shape}"
                )
            if not np.all(np.isfinite(grad)):
                raise ValueError(f"gradient {name!r} contains NaN or infinite values")
            checked[name] = grad

        if self.clip_norm is not None:
            total_norm = float(
                np.sqrt(sum(float(np.sum(grad * grad)) for grad in checked.values()))
            )
            if total_norm > self.clip_norm and total_norm > 0:
                scale = self.clip_norm / total_norm
                checked = {name: grad * scale for name, grad in checked.items()}

        self.t += 1
        bias_correction1 = 1.0 - self.beta1 ** self.t
        bias_correction2 = 1.0 - self.beta2 ** self.t

        for name, param in self.parameters.items():
            grad = checked[name]
            if self.weight_decay:
                grad = grad + self.weight_decay * np.asarray(param, dtype=np.float64)

            m = self.m[name]
            v = self.v[name]
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * (grad * grad)

            m_hat = m / bias_correction1
            v_hat = v / bias_correction2
            update = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            param -= update

    def state_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "weight_decay": self.weight_decay,
            "clip_norm": self.clip_norm,
            "m": {name: value.copy() for name, value in self.m.items()},
            "v": {name: value.copy() for name, value in self.v.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.t = int(state["t"])
        self.learning_rate = float(state["learning_rate"])
        self.beta1 = float(state["beta1"])
        self.beta2 = float(state["beta2"])
        self.epsilon = float(state["epsilon"])
        self.weight_decay = float(state["weight_decay"])
        self.clip_norm = state.get("clip_norm")
        for name in self.parameters:
            self.m[name] = np.asarray(state["m"][name], dtype=np.float64).copy()
            self.v[name] = np.asarray(state["v"][name], dtype=np.float64).copy()


# Friendly alias
AdamOptimizer = Adam
