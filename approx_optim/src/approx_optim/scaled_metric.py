from dmol.diff_mfld.field.util import coord_repr
from dmol.diff_mfld.mfld import Manifold
from dmol.diff_mfld.riemann import MetricField, MetricLambdaField


def get_scaled_metric[M: Manifold](coord_scaling: float, M: M) -> MetricField[M]:
    "define the geometry of the scaled coordinates via the pullback by a linear map"
    alpha = 1.0 / coord_scaling
    scaled_metric = MetricLambdaField[M](
        lambda x, y, z: alpha**2
        * coord_repr(
            [
                [1 + 2 * (alpha * x) ** 2, (alpha * x) * (alpha * y), (alpha * x) * (alpha * z)],  # type: ignore
                [(alpha * y) * (alpha * x), 1 + 2 * (alpha * y) ** 2, (alpha * y) * (alpha * z)],  # type: ignore
                [(alpha * z) * (alpha * x), (alpha * z) * (alpha * y), 1 + 2 * (alpha * z) ** 2],  # type: ignore
            ]
        )
    )

    return scaled_metric
