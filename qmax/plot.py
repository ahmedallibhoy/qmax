# type: ignore
import jax.numpy as jnp
from jaxtyping import Array, ScalarLike
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.proj3d import proj_transform

from .hilbert_spaces.qubits import TwoLevelState
from .hilbert_spaces.spatial_discretization import SpatiallyDiscretizedState

__all__ = ["angle_mesh", "bloch_vector", "bloch_sphere", "bloch_arrow"]


def get_abs_filter(bg="white") -> LinearSegmentedColormap:
    color = to_rgb(bg)

    return LinearSegmentedColormap.from_list(
        "abs_filter", [[color[0], color[1], color[2], 1], [0, 0, 0, 0]]
    )


def angle_mesh(
    X1: Array,
    X2: Array,
    y: SpatiallyDiscretizedState | Array,
    ax: Axes,
    *,
    p: ScalarLike = 1,
    abs_max: float | None = None,
    cmap: LinearSegmentedColormap | str = "hsv",
    bg="white",
):
    """
    Plots colormesh of a spatial state or array y, where color corresponds to the phase,
    and the brightness corresponds to the magnitude.
    """

    if isinstance(y, SpatiallyDiscretizedState):
        y_vals = y.values
    else:
        y_vals = y

    pm1 = ax.pcolormesh(X1, X2, jnp.angle(y_vals).T, vmin=-jnp.pi, vmax=jnp.pi, cmap=cmap)
    pm2 = ax.pcolormesh(
        X1, X2, (jnp.abs(y_vals).T) ** p, vmin=0, vmax=abs_max, cmap=get_abs_filter(bg)
    )
    return pm1, pm2


def bloch_vector(y: TwoLevelState) -> Array:
    """(⟨σ_x⟩, ⟨σ_y⟩, ⟨σ_z⟩) along the last axis; batch axes are preserved."""
    space = y.hilbert_space
    return jnp.stack([jnp.real(y.expected_value(space.pauli(axis))) for axis in "xyz"], axis=-1)


def bloch_sphere(
    ax: Axes3D,
    *,
    sphere_color="#FFDDDD",
    sphere_alpha: float = 0.2,
    frame_color="gray",
    view: tuple[float, float] = (30, 30),
):
    """Draws an empty Bloch sphere. `ax` must be a 3D axes. `view` is (elev, azim)."""
    ax.computed_zorder = False  # otherwise the sphere is drawn over lines

    theta, phi = jnp.mgrid[0 : jnp.pi : 41j, 0 : 2 * jnp.pi : 81j]
    X, Y, Z = jnp.sin(theta) * jnp.cos(phi), jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)
    ax.plot_surface(X, Y, Z, color=sphere_color, alpha=sphere_alpha, linewidth=0, zorder=0)
    ax.plot_wireframe(
        X, Y, Z, rstride=10, cstride=10, color=frame_color, alpha=0.2, lw=0.5, zorder=1
    )

    # equator, and the great circles in the xz and yz planes
    s = jnp.linspace(0, 2 * jnp.pi, 121)
    c, s, o = jnp.cos(s), jnp.sin(s), jnp.zeros_like(s)
    for circle in ((c, s, o), (c, o, s), (o, c, s)):
        ax.plot(*circle, color=frame_color, lw=0.8, alpha=0.6, zorder=1)

    for e in jnp.eye(3):
        ax.plot(*jnp.stack([-e, e], axis=-1), color=frame_color, lw=0.8, zorder=1)

    labels = {
        (1.2, 0, 0): r"$x$",
        (0, 1.2, 0): r"$y$",
        (0, 0, 1.15): r"$|0\rangle$",
        (0, 0, -1.15): r"$|1\rangle$",
    }
    for pos, label in labels.items():
        ax.text(*pos, label, ha="center", va="center", zorder=3)

    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    ax.view_init(*view)
    ax.set_axis_off()


class _Arrow3D(FancyArrowPatch):
    """Arrow from the origin to r, with a filled head that always faces the viewer."""

    def __init__(self, r, **kwargs):
        super().__init__((0, 0), (0, 0), shrinkA=0, shrinkB=0, **kwargs)
        self._r = r

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj_transform(*[(0, x) for x in self._r], self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return min(zs)


def bloch_arrow(y: TwoLevelState, ax: Axes3D, *, color=None, lw: float = 2, head_size: float = 15):
    if y.rank != 0:
        raise ValueError(f"Expected an unbatched state but received batch shape {y.shape}")

    r = bloch_vector(y)

    (line,) = ax.plot([0], [0], [0], color=color, ls="none")
    arrow = _Arrow3D(
        r, color=line.get_color(), lw=lw, arrowstyle="-|>", mutation_scale=head_size, zorder=2
    )
    ax.add_artist(arrow)
    return arrow
