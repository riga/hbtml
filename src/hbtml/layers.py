"""
Custom torch layers.
"""

from __future__ import annotations

__all__ = [
    "ActivationConfig",
    "BatchNormLocation",
    "CategoricalEmbedding",
    "DenseBlock",
    "Standardizer",
    "activation_configs",
]

import dataclasses
import enum
import inspect
import reprlib

import torch

from hbtml._types import Any, Callable, Collection, Sequence, cast
from hbtml.data import EventData, TrainingClass
from hbtml.samplers import MultiSampler


class BatchNormLocation(enum.StrEnum):
    BEFORE = enum.auto()
    AFTER = enum.auto()
    NONE = enum.auto()


@dataclasses.dataclass
class ActivationConfig:
    module: str  # name of the activation module as understood by torch.nn
    init: tuple[str, dict[str, Any]]  # name and arguments of the (in-place) init method in torch.nn.init
    batch_norm: BatchNormLocation  # location of batch normalization relative to the activation
    dropout_module: str = "Dropout"  # name of the dropout module in torch.nn


activation_configs = {
    "linear": ActivationConfig(
        module="",
        init=("kaiming_normal_", {"nonlinearity": "linear"}),
        batch_norm=BatchNormLocation.AFTER,
    ),
    "elu": ActivationConfig(
        module="ELU",
        init=("kaiming_uniform_", {"nonlinearity": "relu"}),
        batch_norm=BatchNormLocation.BEFORE,
    ),
    "relu": ActivationConfig(
        module="ReLU",
        init=("kaiming_uniform_", {"nonlinearity": "relu"}),
        batch_norm=BatchNormLocation.AFTER,
    ),
    "prelu": ActivationConfig(
        module="PReLU",
        init=("kaiming_normal_", {"a": 0.25, "nonlinearity": "leaky_relu"}),
        batch_norm=BatchNormLocation.BEFORE,
    ),
    "gelu": ActivationConfig(
        module="GELU",
        init=("kaiming_normal_", {"nonlinearity": "relu"}),
        batch_norm=BatchNormLocation.BEFORE,
    ),
    "selu": ActivationConfig(
        module="SELU",
        init=("kaiming_normal_", {"nonlinearity": "linear"}),
        batch_norm=BatchNormLocation.NONE,
        dropout_module="AlphaDropout",
    ),
    "tanh": ActivationConfig(
        module="Tanh",
        init=("xavier_normal_", {"gain": torch.nn.init.calculate_gain("tanh")}),
        batch_norm=BatchNormLocation.BEFORE,
    ),
    "swish": ActivationConfig(
        module="SiLU",
        init=("kaiming_uniform_", {"nonlinearity": "relu"}),
        batch_norm=BatchNormLocation.BEFORE,
    ),
}


class DenseBlock(torch.nn.Module):

    def __init__(
        self,
        n_in: int,
        n_out: int,
        activation: str,
        *,
        batch_norm: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
        zero_init: bool = False,
        lora_ranks: Sequence[int] | None = None,
        lora_bias: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        # check activation
        if activation not in activation_configs:
            raise ValueError(f"unsupported activation '{activation}'")
        act = activation_configs[activation]

        # book components
        self.n_out = n_out
        self.linear = torch.nn.Linear(n_in, n_out, bias=bias)
        self.norm_before = (
            torch.nn.BatchNorm1d(n_out)
            if batch_norm and act.batch_norm == BatchNormLocation.BEFORE
            else None
        )
        self.norm_after = (
            torch.nn.BatchNorm1d(n_out)
            if batch_norm and act.batch_norm == BatchNormLocation.AFTER
            else None
        )
        self.act = getattr(torch.nn, act.module)() if act.module else None
        self.dropout = getattr(torch.nn, act.dropout_module)(dropout) if dropout > 0.0 else None

        # initialize weights
        init_name = "zeros_"
        init_args: dict[str, Any] = {}
        if not zero_init:
            init_name = act.init[0]
            init_args |= {**act.init[1], "generator": generator}
        getattr(torch.nn.init, init_name)(self.linear.weight, **init_args)

        # when using bias, always initialize to zeros
        if bias:
            torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, lora_index: torch.Tensor | None = None, logits: bool = False) -> torch.Tensor:
        y = self.linear(x)
        if self.norm_before is not None:
            y = self.norm_before(y)
        if logits:
            return y
        if self.act is not None:
            y = self.act(y)
        if self.norm_after is not None:
            y = self.norm_after(y)
        if self.dropout is not None and self.training:
            y = self.dropout(y)
        return y


class TransformerBlock(torch.nn.Module):

    def __init__(
        self,
        *,
        token_dim: int,
        query_dim: int,  # should be 0 in case of self-attention
        attention_dim: int,
        heads: int,
        mlp_dim: int | None = None,  # defaults to (query_dim or token_dim)
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        rms_norm: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        # store configuration
        self.token_dim = token_dim
        self.query_dim = query_dim
        self.attention_dim = attention_dim
        self.heads = heads

        # eager checks
        assert self.attention_dim % self.heads == 0
        assert self.query_dim >= 0

        # normalization layer before attention
        norm_cls = getattr(torch.nn, "RMSNorm" if rms_norm else "LayerNorm")
        self.attn_norm = norm_cls(token_dim)

        if self.query_dim == 0:
            # self-attention, book the input projection for q, k, v together
            self.in_proj = DenseBlock(token_dim, 3 * attention_dim, "linear", generator=generator)
            stream_dim = token_dim
        else:
            # cross-attention, book separate normalization, separate q, and k,v projection
            self.q_norm = norm_cls(self.query_dim)
            self.q_proj = DenseBlock(self.query_dim, attention_dim, "linear", generator=generator)
            self.in_proj = DenseBlock(token_dim, 2 * attention_dim, "linear", generator=generator)
            stream_dim = self.query_dim

        # output projection
        self.out_proj = DenseBlock(attention_dim, stream_dim, "linear", zero_init=True, generator=generator)

        # dropout for residual streams and attention
        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else None
        self.attention_dropout = torch.nn.Dropout(attention_dropout) if attention_dropout > 0 else None

        # normalization layer before MLP
        self.mlp_norm = norm_cls(stream_dim)

        # mlp layers
        mlp_dim = mlp_dim or stream_dim
        self.mlp = torch.nn.ModuleList([
            DenseBlock(stream_dim, mlp_dim, "gelu", generator=generator),
            DenseBlock(mlp_dim, stream_dim, "linear", zero_init=True, generator=generator),
        ])

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        q: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        eager: bool = False,
    ) -> torch.Tensor:
        assert (q is None) is (self.query_dim == 0)

        # reference for residual stream
        stream = tokens if q is None else q

        # cross-attention query projection
        if q is not None:
            q = self.q_norm(q)
            q = self.q_proj(q)

        # attention
        tokens = self.attn_norm(tokens)
        attn_func = inspect.unwrap(self._multi_head_attention) if eager else self._multi_head_attention
        tokens = attn_func(tokens, self.in_proj, q, self.heads, self.attention_dropout, self.out_proj, mask, bias)

        # residual connection
        stream = stream + (self.dropout(tokens) if self.dropout is not None else tokens)
        tokens = stream

        # mlp
        tokens = self.mlp_norm(tokens)
        for layer in self.mlp:
            tokens = layer(tokens)

        # residual connection
        stream = stream + (self.dropout(tokens) if self.dropout is not None else tokens)

        return stream

    @staticmethod
    @torch.compile(dynamic=True)
    def _multi_head_attention(
        tokens: torch.Tensor,
        in_proj: torch.nn.Module,
        q: torch.Tensor | None,
        heads: int,
        dropout: torch.nn.Dropout | None,
        out_proj: torch.nn.Module,
        mask: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # B  -> batch (or more dimensions for more complex input shapes)
        # T  -> number of tokens
        # Tq -> number of query tokens (same as T for self-attention)
        # D  -> token dim
        # Dq -> query and stream dim (same as D for self-attention)
        # H  -> number of heads
        # A  -> attention dim
        # a  -> attention head dim (A // H)

        # shape checks
        A: int = out_proj.linear.in_features  # type: ignore[union-attr,assignment]
        H = heads
        a = A // heads

        # input projections to prepare k, v: (B,T,A), optionally q: (B,Tq,A)
        if q is None:
            q, k, v = in_proj(tokens).chunk(3, dim=-1)
        else:
            k, v = in_proj(tokens).chunk(2, dim=-1)

        # reshape for vectorized attention, k, v: (B,T,H,a), q: (B,Tq,H,a)
        # then swap head and token dims, k, v: (B,H,T,a), q: (B,H,Tq,a)
        k = k.reshape(*k.shape[:-1], H, a).transpose(-3, -2)
        v = v.reshape(*v.shape[:-1], H, a).transpose(-3, -2)
        q = q.reshape(*q.shape[:-1], H, a).transpose(-3, -2)

        # compute attention weights
        # (not using SDPA here, performance tests showed that matrices are too small and overhead in SDPA dominates)
        attn = (q @ k.transpose(-2, -1)) / a**0.5  # (B,H,Tq,T)
        if bias is not None:
            attn = attn + bias
        if mask is not None:
            attn = attn.masked_fill(~mask, float("-inf"))
        attn = attn.softmax(dim=-1)  # (B,H,Tq,T)
        if dropout is not None:
            attn = dropout(attn)

        # compute attention output
        tokens = (attn @ v).transpose(-3, -2).reshape(*q.shape[:-3], q.shape[-2], -1)  # (B,H,Tq,a)>(B,Tq,H,a)>(B,Tq,A)

        # output projection
        tokens = out_proj(tokens)  # (B,Tq,Dq)

        return tokens


class Standardizer(torch.nn.Module):
    """
    Container module for measuring and storing feature standardization statistics.
    """

    center: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        size: int,
        center: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        self.size = size

        # check sizes
        if center is not None:
            assert center.shape[0] == size, "center tensor must match the specified size"
        if scale is not None:
            assert scale.shape[0] == size, "scale tensor must match the specified size"

        # save standardization buffers, defaulting to zeros and ones
        self.register_buffer("center", torch.zeros(self.size, dtype=torch.float32) if center is None else center)
        self.register_buffer("scale", torch.ones(self.size, dtype=torch.float32) if scale is None else scale)

    def measure(
        self,
        training_classes: Collection[TrainingClass],
        sampler: MultiSampler,
        values_func: Callable[[EventData], torch.Tensor],
        update_func: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        device: torch.device | str | None = None,
        max_samples: int = 1_000_000,
        generator: torch.Generator | None = None,
    ) -> None:
        # reset center and scale buffers in-place to defaults
        if device is not None:
            self.center = self.center.to(device)
            self.scale = self.scale.to(device)
        self.center.copy_(torch.zeros(self.size, dtype=torch.float32))
        self.scale.copy_(torch.ones(self.size, dtype=torch.float32))

        # final center and scale values will are weighted across (sub)samplers, so prepare weight setup
        leaf_data = [data for tc in training_classes for data in tc.train_data.values()]
        leaf_weights = [
            class_weight * leaf_weight
            for class_weight, class_sampler in zip(sampler.normalized_weights, sampler.samplers)
            for leaf_weight in cast(MultiSampler, class_sampler).normalized_weights
        ]

        # measure quantiles of the pooled features
        ql, qm, qr = self._measure_qunatiles(leaf_data, leaf_weights, values_func, update_func, max_samples, generator)

        # map median to 0, and the left and right quantiles to -1 and 1
        self.center.copy_(qm)
        scale = (qr - ql) / 2
        self.scale.copy_(torch.where(scale != 0, scale, torch.ones_like(scale)))

    def _measure_qunatiles(
        self,
        leaf_data: list[EventData],
        leaf_weights: list[float],
        values_func: Callable[[EventData], torch.Tensor],
        update_func: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        max_samples: int,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # pool unstandardized (N, F) features of all leaves, each normalized to its weight
        all_values, all_weights = [], []
        with torch.no_grad():
            for event_data, leaf_weight in zip(leaf_data, leaf_weights):
                weights = event_data.event_weight.to(torch.float64)
                if (total := weights.sum()):
                    values = values_func(event_data)
                    all_values.append(values.to(weights.device))
                    all_weights.append(weights * (leaf_weight / total))

        # concat and optional reshape
        x = torch.cat(all_values)
        del all_values
        w = torch.cat(all_weights)
        del all_weights
        x, w = update_func(x, w)
        if x.ndim != 2 or w.shape != x.shape[:1]:
            raise ValueError(
                f"update_func must return values of shape (B, F) and weights of shape (B,), but got {tuple(x.shape)} "
                f"and {tuple(w.shape)}",
            )

        # subsample if necessary
        if 0 < max_samples < x.shape[0]:
            if generator is None:
                generator = torch.Generator().manual_seed(0)
            indices = torch.randperm(x.shape[0], device=generator.device, generator=generator)[:max_samples]
            x = x[indices]
            w = w[indices]

        # make all non-finite values nan, which sort last per column, so the first n_finite entries per column are valid
        x = x.masked_fill(~torch.isfinite(x), torch.nan).T.contiguous()
        n_finite = (~x.isnan()).sum(dim=1)
        if (empty := (n_finite == 0).nonzero().flatten().tolist()):
            raise ValueError(f"no finite values in {len(empty)} columns {reprlib.repr(empty)}")
        last = (n_finite - 1)[:, None]

        # weighted cdf per column, normalized to the summed weight of finite entries only
        x, order = x.sort(dim=1)
        cdf = w[order]
        del order
        cdf.cumsum_(dim=1)
        cdf /= cdf.gather(1, last)
        cdf = torch.cummax(cdf, dim=1).values

        # quantiles, never pointing past the last finite entry
        probs = torch.tensor([0.16, 0.5, 0.84], dtype=cdf.dtype, device=cdf.device).expand(x.shape[0], 3)
        idx = torch.minimum(torch.searchsorted(cdf, probs.contiguous()), last)
        q16, q50, q84 = x.gather(1, idx).T

        # all values must match size
        for q, q_name in [(q50, "q50"), (q16, "q16"), (q84, "q84")]:
            if q.shape[0] != self.size:
                raise ValueError(f"{q_name} tensor must match the specified size of {self.size}, but got {q.shape[0]}")

        return q16, q50, q84


class CategoricalEmbedding(torch.nn.Module):
    """
    Embeds all categorical features into a common space, where each feature occupies its own disjoint block of rows in
    a single table, and per-feature vectors are summed. Input of shape (N, F) is mapped to (N, embedding_dim).
    """

    value_min: torch.Tensor
    lookup: torch.Tensor

    def __init__(
        self,
        values: Sequence[Sequence[int] | set[int]],
        embedding_dim: int,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        # check expected values
        if any(len(v) == 0 for v in values):
            raise ValueError("each categorical feature must have at least one expected value")

        # interpret values as possible expected values per feature and build a dense lookup table
        value_min = [min(v) for v in values]
        width = max(max(v) - lo for v, lo in zip(values, value_min)) + 1
        lookup = torch.full((len(values), width), -1, dtype=torch.int64)
        num_embeddings = 0
        for i, (v, lo) in enumerate(zip(values, value_min)):
            for value in sorted(set(v)):
                lookup[i, value - lo] = num_embeddings
                num_embeddings += 1

        # save them as buffers
        self.register_buffer("value_min", torch.tensor(value_min, dtype=torch.int64))
        self.register_buffer("lookup", lookup)

        self.embedding = torch.nn.EmbeddingBag(num_embeddings=num_embeddings, embedding_dim=embedding_dim, mode="sum")

        # initialize weights as torch does by default, but with *generator*
        torch.nn.init.normal_(self.embedding.weight, generator=generator)

    def forward(self, x: torch.Tensor, check_missing: bool = False) -> torch.Tensor:
        # in case of more than 2D, flatten leading axes
        x_shape = x.shape
        if len(x_shape) > 2:
            x = x.flatten(0, -2)

        # convert values to indices in the shared table
        local = x.long() - self.value_min
        in_range = (local >= 0) & (local < self.lookup.shape[1])
        feature_idx = torch.arange(x.shape[1], device=x.device)
        indices = torch.where(in_range, self.lookup[feature_idx, local.clamp(0, self.lookup.shape[1] - 1)], -1)

        # check for unexpected values and raise a verbose error
        if check_missing and (indices < 0).any():
            n, f = map(int, (indices < 0).nonzero()[0])
            raise ValueError(f"unexpected value {int(x[n, f])} of categorical feature at index {f}")

        # lookup
        embd = self.embedding(indices)

        # reshape if necessary
        if len(x_shape) > 2:
            embd = embd.view(*x_shape[:-1], embd.shape[-1])

        return embd
