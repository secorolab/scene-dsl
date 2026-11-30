# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from scene_dsl.classes.common import FloatVector, IHasNamespaceDeclare


class FloatMatrix:
    rows: list[FloatVector]

    def __init__(self, parent, rows) -> None:
        self.parent = parent
        self.rows = rows

    @property
    def values(self) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(row.values) for row in self.rows)


class UniformDistribution:
    dimension: int
    lower: FloatVector
    upper: FloatVector

    def __init__(self, parent, dimension, lower, upper) -> None:
        self.parent = parent
        self.dimension = dimension
        self.lower = lower
        self.upper = upper


class NormalDistribution:
    dimension: int
    mean_scalar: float | None
    mean_vector: FloatVector | None
    std_dev: float | None
    covariance: FloatMatrix | None

    def __init__(
        self,
        parent,
        dimension,
        mean_scalar,
        mean_vector,
        std_dev,
        covariance,
    ) -> None:
        self.parent = parent
        self.dimension = dimension
        self.mean_vector = mean_vector
        if self.mean_vector is None:
            self.mean_scalar = mean_scalar
        else:
            self.mean_scalar = None
        self.std_dev = std_dev if covariance is None else None
        self.covariance = covariance


class UniformRotationDistribution:
    kind: str

    def __init__(self, parent, kind) -> None:
        self.parent = parent
        self.kind = kind


class Distribution(IHasNamespaceDeclare):
    spec: UniformDistribution | NormalDistribution | UniformRotationDistribution

    def __init__(self, parent, ns, name, spec) -> None:
        super().__init__(parent=parent, ns=ns, name=name)
        self.spec = spec
        # checked here, not in the spec: textX builds the spec first, before this has a name
        kind = type(spec).__name__
        if isinstance(spec, (UniformDistribution, NormalDistribution)) and spec.dimension < 1:
            raise ValueError(f"{self} ({kind}): dimension not positive {spec.dimension}")
        if isinstance(spec, UniformDistribution):
            len_lower, len_upper = len(spec.lower.values), len(spec.upper.values)
            if len_lower != spec.dimension or len_upper != spec.dimension:
                raise ValueError(
                    f"{self} ({kind}): dimension ({spec.dimension}) doesn't match number of lower "
                    f"({len_lower}) or upper ({len_upper}) values"
                )
            if any(low >= high for low, high in zip(spec.lower.values, spec.upper.values)):
                raise ValueError(
                    f"{self} ({kind}): lower must be strictly less than upper for every component"
                )


class DistributionRef:
    distribution: Distribution

    def __init__(self, parent, distribution: Distribution) -> None:
        self.parent = parent
        self.distribution = distribution
