import numpy as np

from scipy.interpolate import CubicSpline


def get_stationary_traj(
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> tuple[CubicSpline, CubicSpline]:
    t = np.linspace(0.0, 1.0, 2)
    return (
        CubicSpline(t, center_x * np.ones_like(t), bc_type="periodic"),
        CubicSpline(t, center_y * np.ones_like(t), bc_type="periodic"),
    )


def get_circ_traj(
    period: float,
    radius: float,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> tuple[CubicSpline, CubicSpline]:
    t = np.linspace(0.0, period, 100)
    x = radius * np.sin(2 * np.pi / period * t) + center_x
    y = radius * np.cos(2 * np.pi / period * t) + center_y

    return (
        CubicSpline(t, x, bc_type="periodic"),
        CubicSpline(t, y, bc_type="periodic"),
    )


def get_spiral_traj(
    period: float,
    radius: float,
    spiral_mag: float = 0.1,
    spiral_m: float = 5,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> tuple[CubicSpline, CubicSpline]:
    t = np.linspace(0.0, period, 100)
    x_circ = radius * np.sin(2 * np.pi / period * t) + center_x
    y_circ = radius * np.cos(2 * np.pi / period * t) + center_y

    spiral_scale = (
        spiral_mag * np.sin(2 * np.pi / period * spiral_m * t) + 1 - spiral_mag
    )
    x = spiral_scale * x_circ
    y = spiral_scale * y_circ

    return (
        CubicSpline(t, x, bc_type="periodic"),
        CubicSpline(t, y, bc_type="periodic"),
    )


def get_squircle_traj(
    period: float,
    radius: float,
    smoothing: float,
    center_x: float = 0.0,
    center_y: float = 0.0,
    eps: float = 1e-6,
) -> tuple[CubicSpline, CubicSpline]:
    # computes in polar coordinates first then resamples it

    theta = np.linspace(0.0, 2 * np.pi, 200)
    squircle_polar = (
        radius
        * np.sqrt(2)
        / smoothing
        / (np.abs(np.sin(2 * theta + eps)))
        * np.sqrt(1 - np.sqrt(1 - smoothing**2 * np.sin(2 * theta + eps) ** 2))
    )

    squircle_x = squircle_polar * np.cos(theta)
    squircle_y = squircle_polar * np.sin(theta)

    dists = np.sqrt(
        np.diff(squircle_x, prepend=[0.0]) ** 2
        + np.diff(squircle_y, prepend=[0.0]) ** 2
    )
    dist_cumsum = np.cumsum(dists)
    dist_percent = dist_cumsum / np.max(dist_cumsum)

    # ensures that the periodic splines work correctly
    squircle_x[-1] = squircle_x[0]
    squircle_y[-1] = squircle_y[0]

    sampled_t = dist_percent * period
    return (
        CubicSpline(sampled_t, squircle_x + center_x, bc_type="periodic"),
        CubicSpline(sampled_t, squircle_y + center_y, bc_type="periodic"),
    )


# def get_rounded_rect_traj(
#     period: float,
#     radius: float,
#     width: float,
#     height: float,
#     center_x: float = 0.0,
#     center_y: float = 0.0,
# ) -> tuple[CubicSpline, CubicSpline]:
#     tr_angs = np.linspace(0.0, np.pi / 2, 100)
#     tl_angs = np.linspace(np.pi / 2, np.pi, 100)
#     bl_angs = np.linspace(np.pi, 3 / 2 * np.pi, 100)
#     br_angs = np.linspace(3 / 2 * np.pi, 2 * np.pi, 100)

#     half_width = width / 2
#     half_height = height / 2

#     round_rect_x = np.concat((
        
#     ))

#     pass
