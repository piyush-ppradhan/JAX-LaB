"""
Natural convection in a differentially heated square cavity (de Vahl Davis benchmark) with the hybrid thermal LBM solver and the BGK
collision model for the fluid.

The left wall is hot (T = 1) and the right wall cold (T = 0), both no-slip; the top and bottom walls are adiabatic and no-slip. The fluid
is driven by the Boussinesq buoyancy force F = rho g beta (T - T_ref) e_y (T_ref = 0.5), applied with the exact-difference method through
the fluid solver's force field and recomputed from the temperature every step. The flow is set by the Rayleigh number
Ra = g beta dT L^3 / (nu alpha) and the Prandtl number Pr = nu / alpha = 0.71 (air).

At steady state the script reports, in the units of the benchmark (lengths / L, velocities / (alpha / L)):
    Nu_avg   mean Nusselt number over the cavity, of the local horizontal heat flux u T L / alpha - L dT/dx
    Nu_0     mean Nusselt number on the hot wall, and Nu_max, Nu_min (with positions) along it
    u_max    maximum horizontal velocity on the vertical mid-plane, with its height y
    v_max    maximum vertical velocity on the horizontal mid-plane, with its position x
and compares them with the benchmark solution. The run stops when Nu_avg, Nu_0, u_max and v_max change by less than TOL (relative) between
two outputs. The metrics are written to output_cavity_2d/Ra<Ra>/metrics.json and the final fields to fields.npz.

Lattice units: dx = dt = 1, rho c_v = 1, so the thermal conductivity equals the thermal diffusivity alpha. The outermost nodes of the
N x N grid are solid; the halfway bounce-back walls lie half a node inside them, at x, y = 0.5 and N - 1.5, so the cavity side is L = N - 2
and the fluid nodes are the cell centres of an L x L grid. The thermal walls are placed at the same positions with ghost nodes: the
isothermal walls by linear extrapolation through the wall value (GhostDirichletTemperature: T_ghost = 2 T_w - T_fluid), the adiabatic walls
by the zero-gradient NeumannTemperature (T_ghost = T_fluid, zero flux half-way between them). Both are second order at the wall.
The viscosity is nu = min(0.1, 0.1 L sqrt(Pr / Ra)), which keeps the buoyancy velocity scale sqrt(g beta dT L) at or below 0.1.

Reference
---------
de Vahl Davis, G. Natural convection of air in a square cavity: a bench mark numerical solution. International Journal for Numerical
Methods in Fluids 3, 249-264 (1983).

Usage: python natural_convection_cavity_2d.py [Ra] [N]   (defaults Ra = 1e5, N = 257; N odd puts a node row on each mid-plane).
"""

import json
import os
import sys
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit, lax

from jax_lab.core.boundary_conditions import BounceBackHalfway, NeumannTemperature, ThermalBoundaryCondition
from jax_lab.core.lattice import LatticeD2Q9
from jax_lab.core.models import BGKSim
from jax_lab.core.thermal import Thermal

import logging

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)

output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_cavity_2d")

PR = 0.71
T_HOT, T_COLD = 1.0, 0.0
T_REF = 0.5 * (T_HOT + T_COLD)
TOL = 1e-5  # relative change of the reported quantities between two outputs at steady state
# In single precision the rounding of the populations is biased: the mass of the closed cavity grows by about 1e-8 per step (Ra = 1e5),
# about 1 % over the ~1e6 steps to steady state, and the velocities fall with it. Every MASS_FIX steps the mass lost or gained is put
# back, spread over the populations with the lattice weights (a uniform density shift, no momentum), which keeps it at 1 to roundoff.
MASS_FIX = 1000

# de Vahl Davis (1983), benchmark solution: velocities in units of alpha / L, positions in units of L
REFERENCE = {
    1e3: {"u_max": 3.649, "y_u_max": 0.813, "v_max": 3.697, "x_v_max": 0.178, "Nu_avg": 1.118, "Nu_0": 1.117,
          "Nu_max": 1.505, "y_Nu_max": 0.092, "Nu_min": 0.692, "y_Nu_min": 1.0},
    1e4: {"u_max": 16.178, "y_u_max": 0.823, "v_max": 19.617, "x_v_max": 0.119, "Nu_avg": 2.243, "Nu_0": 2.238,
          "Nu_max": 3.528, "y_Nu_max": 0.143, "Nu_min": 0.586, "y_Nu_min": 1.0},
    1e5: {"u_max": 34.73, "y_u_max": 0.855, "v_max": 68.59, "x_v_max": 0.066, "Nu_avg": 4.519, "Nu_0": 4.509,
          "Nu_max": 7.717, "y_Nu_max": 0.081, "Nu_min": 0.729, "y_Nu_min": 1.0},
    1e6: {"u_max": 64.63, "y_u_max": 0.850, "v_max": 219.36, "x_v_max": 0.0379, "Nu_avg": 8.800, "Nu_0": 8.817,
          "Nu_max": 17.925, "y_Nu_max": 0.0378, "Nu_min": 0.989, "y_Nu_min": 1.0},
}  # fmt: skip


class GhostDirichletTemperature(ThermalBoundaryCondition):
    """
    Wall temperature T_w half-way between the ghost (solid) nodes and their fluid neighbours, as for the halfway bounce-back walls of the
    fluid: T_ghost = 2 T_w - T_fluid, the linear extrapolation through the wall value.

    Parameters
    ----------
    indices (tuple of numpy.ndarray): Index arrays of the ghost nodes.

    normal (sequence of int): Outward unit normal of the wall (the fluid neighbour lies one node along -normal).

    prescribed (float): Wall temperature T_w.
    """

    def __init__(self, indices, normal, prescribed):
        super().__init__(indices)
        self.name = "GhostDirichletTemperature"
        self.prescribed = prescribed
        self.neighbor_indices = tuple(np.asarray(idx) - int(n) for idx, n in zip(self.indices, normal))

    def apply(self, T, timestep):
        return T.at[self.indices].set(2.0 * self.prescribed - T[self.neighbor_indices])


class Cavity(BGKSim):
    """No-slip walls on all four sides; the body force is the Boussinesq buoyancy set by BoussinesqCavity."""

    def __init__(self, **kwargs):
        self.buoyancy_du = None  # velocity increment of the buoyancy force, (nx, ny, 2); set by BoussinesqCavity.step
        super().__init__(**kwargs)

    def set_boundary_conditions(self):
        bbox = self.bounding_box_indices
        walls = np.concatenate((bbox["left"], bbox["right"], bbox["bottom"], bbox["top"]))
        self.BCs.append(BounceBackHalfway(tuple(walls.T), self.grid_info, self.precision_policy))

    def get_force(self):
        # A (zero) uniform force switches the collision's forcing path on; the buoyancy itself comes from get_force_field
        return jnp.zeros(self.dim, dtype=self.precision_policy.compute_dtype)

    def get_force_field(self, rho):
        return self.force if self.buoyancy_du is None else self.buoyancy_du


class BoussinesqCavity(Thermal):
    """
    Hybrid thermal solver with the Boussinesq force: the velocity increment du = g beta (T - T_ref) e_y of the exact-difference method is
    computed from the current temperature and handed to the fluid collision (Cavity.get_force_field), and the velocity advecting the
    temperature (and written out) is the force-corrected velocity u + du / 2.
    """

    def __init__(self, **kwargs):
        self.g_beta = kwargs.pop("g_beta")
        self.L = kwargs.pop("L")
        self.alpha = kwargs["thermal_conductivity"]
        self.history = []
        super().__init__(**kwargs)

    def buoyancy(self, T):
        return jnp.concatenate((jnp.zeros_like(T), self.g_beta * (T - T_REF)), axis=-1)

    def initialize_temperature_field(self):
        # Conduction profile, the steady state for Ra -> 0 (the hot wall at x = 0.5)
        x = np.arange(self.nx, dtype=float)[:, None, None] - 0.5
        return np.broadcast_to(T_HOT + (T_COLD - T_HOT) * x / self.L, (self.nx, self.ny, 1)).copy()

    def set_thermal_boundary_conditions(self):
        self.thermal_BCs = []
        bbox = self.fluid_solver.bounding_box_indices
        # Ghost nodes: adiabatic top and bottom walls first, then the isothermal side walls (which also set the corner ghosts)
        self.thermal_BCs.append(NeumannTemperature(tuple(bbox["bottom"].T), normal=(0, -1)))
        self.thermal_BCs.append(NeumannTemperature(tuple(bbox["top"].T), normal=(0, 1)))
        self.thermal_BCs.append(GhostDirichletTemperature(tuple(bbox["left"].T), normal=(-1, 0), prescribed=T_HOT))
        self.thermal_BCs.append(GhostDirichletTemperature(tuple(bbox["right"].T), normal=(1, 0), prescribed=T_COLD))

    @partial(jit, static_argnums=(0, 4))
    def step(self, T_prev, state, timestep, return_fpost=False):
        fs = self.fluid_solver
        T = self.apply_bc(self.precision_policy.cast_to_compute(T_prev), timestep)
        rho, u = fs.update_macroscopic(self.precision_policy.cast_to_compute(fs.stream(state)))
        du = self.buoyancy(T)
        # The fluid step is traced inline (its device arrays bound, see LBMBase._bound_device_arrays), so the force field of this
        # step's temperature reaches the collision instead of a cached trace of an earlier one
        fs.buoyancy_du = du
        try:
            with fs._bound_device_arrays(fs._device_array_leaves()):
                state, f_postcollision = fs.step(state, timestep, return_fpost)
        finally:
            fs.buoyancy_du = None
        state = lax.cond(timestep % MASS_FIX == 0, lambda s: self.restore_mass(s, rho), lambda s: s, state)
        T = self.apply_bc(self._advance_temperature(T, timestep, rho, u + 0.5 * du), timestep)
        return self.precision_policy.cast_to_output(T), state, f_postcollision

    def restore_mass(self, state, rho):
        """Add the mass deficit of the fluid nodes (mean density 1 at the start) to the post-collision populations, w_i per direction."""
        fs = self.fluid_solver
        deficit = 1.0 - jnp.mean(rho[1:-1, 1:-1])
        w = np.asarray(fs.lattice.w, dtype=np.float64).ravel()
        fields = tuple(f + (w[i] * deficit).astype(f.dtype) for i, f in enumerate(state.fields))
        return type(state)(fields, *fs._halo_kernel(fields))

    def update_macroscopic_output(self, f, T):
        rho, u = self.fluid_solver.update_macroscopic(f)
        return rho, u + 0.5 * self.buoyancy(self.precision_policy.cast_to_compute(T))

    def output_data(self, **kwargs):
        T = np.asarray(kwargs["T"][0, ..., 0], dtype=np.float64)
        u = np.asarray(kwargs["u"][0], dtype=np.float64)
        m = metrics(T, u[..., 0], u[..., 1], self.L, self.alpha)
        m["timestep"] = int(kwargs["timestep"])
        self.history.append(m)
        logger.info(f"step {m['timestep']}: Nu_avg {m['Nu_avg']:.4f}  Nu_0 {m['Nu_0']:.4f}  u_max {m['u_max']:.3f}  v_max {m['v_max']:.3f}")
        if len(self.history) >= 2:
            prev = self.history[-2]
            change = max(abs(m[k] - prev[k]) / abs(m[k]) for k in ("Nu_avg", "Nu_0", "u_max", "v_max"))
            if change < TOL:
                self.stop_simulation = True
        self.last_fields = (T, u)


def peak(values, coords):
    """Maximum of sampled values and its position, refined by a parabola through the largest sample and its neighbours."""
    i = int(np.argmax(values))
    if 0 < i < len(values) - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        denom = a - 2 * b + c
        if denom != 0:
            s = 0.5 * (a - c) / denom
            h = coords[1] - coords[0]
            return float(b - 0.25 * (a - c) * s), float(coords[i] + s * h)
    return float(values[i]), float(coords[i])


def metrics(T, ux, uy, L, alpha):
    """
    Benchmark quantities of de Vahl Davis (1983) from the nodal fields (index [x, y], ghost nodes included). The fluid nodes 1..L are the
    centres of unit cells covering the cavity [0.5, L + 0.5]^2, so cavity integrals are sums over them.
    """
    n = T.shape[0]
    fluid = slice(1, n - 1)
    coord = (np.arange(n) - 0.5) / L  # position of each node, the hot (bottom) wall at 0
    mid = n // 2  # mid-plane node for odd n
    scale = L / alpha
    # Hot-wall Nusselt number: dT/dx at the wall from T_w, T_1 and T_2 (distances 0, 0.5, 1.5), second order
    dTdx_wall = -8 / 3 * T_HOT + 3 * T[1] - T[2] / 3
    nu_wall = -L * dTdx_wall[fluid] / (T_HOT - T_COLD)
    # Local horizontal heat flux (u T / alpha - dT/dx) L / dT, central differences (the ghost nodes complete the stencil at the walls)
    dTdx = 0.5 * (T[2:] - T[:-2])
    q = (ux[fluid] * T[fluid] * scale - dTdx * L)[:, fluid] / (T_HOT - T_COLD)
    u_max, y_u = peak(ux[mid, fluid] * scale, coord[fluid])
    v_max, x_v = peak(uy[fluid, mid] * scale, coord[fluid])
    nu_max, y_nu_max = peak(nu_wall, coord[fluid])
    i_min = int(np.argmin(nu_wall))
    return {
        "Nu_avg": float(q.sum() / L**2),
        "Nu_0": float(nu_wall.sum() / L),
        "Nu_max": nu_max, "y_Nu_max": y_nu_max,
        "Nu_min": float(nu_wall[i_min]), "y_Nu_min": float(coord[fluid][i_min]),
        "u_max": u_max, "y_u_max": y_u,
        "v_max": v_max, "x_v_max": x_v,
    }  # fmt: skip


def run(Ra, N=257, t_max=3_000_000, io_rate=None):
    L = N - 2
    nu = min(0.1, 0.1 * L * np.sqrt(PR / Ra))
    alpha = nu / PR
    g_beta = Ra * nu * alpha / ((T_HOT - T_COLD) * L**3)
    omega = 1.0 / (3.0 * nu + 0.5)  # with BGK the halfway bounce-back wall moves slightly with omega (by O(nu^2) / L^2)
    io_rate = io_rate or max(1000, int(round(0.01 * L**2 / alpha, -3)))  # one output per 1 % of the diffusion time L^2 / alpha
    logger.info(f"Ra = {Ra:g}, Pr = {PR}, N = {N} (L = {L}): nu = {nu:.5f}, alpha = {alpha:.5f}, g beta = {g_beta:.4e}, "
                f"sqrt(g beta dT L) = {np.sqrt(g_beta * L):.4f}, omega = {omega:.4f}, io_rate = {io_rate}")  # fmt: skip

    precision = "f32/f32"
    fluid = Cavity(lattice=LatticeD2Q9(precision), nx=N, ny=N, nz=0, precision=precision, omega=omega, io_rate=io_rate, print_info_rate=0)
    sim = BoussinesqCavity(fluid_solver=fluid, specific_heat=1.0, thermal_conductivity=alpha, g_beta=g_beta, L=L)
    sim.run(t_max)

    m = dict(sim.history[-1])
    m.update(Ra=Ra, Pr=PR, N=N, nu=nu, alpha=alpha, converged=bool(sim.stop_simulation))
    out = os.path.join(output_root, f"Ra{Ra:.0e}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(m, fh, indent=2)
    T, u = sim.last_fields
    np.savez(os.path.join(out, "fields.npz"), T=T, ux=u[..., 0], uy=u[..., 1], L=L, alpha=alpha)
    np.savetxt(os.path.join(out, "history.csv"), [[h["timestep"], h["Nu_avg"], h["Nu_0"], h["u_max"], h["v_max"]] for h in sim.history],
               delimiter=",", header="timestep,Nu_avg,Nu_0,u_max,v_max", comments="")  # fmt: skip

    ref = REFERENCE.get(float(Ra))
    if ref:
        logger.info(f"{'quantity':>10} {'JAX-LaB':>10} {'de Vahl Davis':>14} {'error':>8}")
        for k, v in ref.items():
            err = f"{100 * (m[k] - v) / v:+.2f}%" if not k.startswith(("x_", "y_")) else f"{m[k] - v:+.4f}"
            logger.info(f"{k:>10} {m[k]:10.4f} {v:14.4f} {err:>8}")
    return m


if __name__ == "__main__":
    Ra = float(sys.argv[1]) if len(sys.argv) > 1 else 1e5
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 257
    run(Ra, N)
