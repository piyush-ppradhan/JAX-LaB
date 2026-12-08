"""
Two-dimensional saturated pool boiling, set up as in

    Q. Li, Q. J. Kang, M. M. Francois, Y. L. He and K. H. Luo, "Lattice Boltzmann modeling of boiling heat transfer: The boiling
    curve and the effects of wettability", Int. J. Heat Mass Transfer 85, 787-796 (2015), arXiv:1501.03857.

Equation numbers below refer to that paper.

Fluid (overrides of MultiphaseMRT in PoolFluid):
  - D2Q9 MRT collision in moment space, m* = m - Lambda (m - m_eq) + (I - Lambda/2) S, Eqs. (2)-(5), with the improved forcing
    scheme of Eq. (8) (sigma = 1.2 for thermodynamic consistency with a = 3/49);
  - interaction force F_m = -G psi(x) sum_a w_a psi(x + e_a) e_a, Eq. (7), G = -1, w = 1/3 (|e| = 1) and 1/12 (|e|^2 = 2),
    psi = sqrt(2 (p_EOS - rho cs^2) / (G c^2)) with the Peng-Robinson p_EOS of Eq. (21) at the local temperature;
  - buoyancy F_b = (rho - rho_ave) g, Eq. (9), g = 3e-5; rho v = sum_a e_a f_a + F / 2, Eq. (6);
  - kinematic viscosities nu_L = 0.1 and nu_V = 0.5/3;
  - no-slip walls at y = 0 and y = L_y with the Zou-He scheme (wet nodes); periodic in x. The fluid-fluid force is not applied at
    the wall nodes, which gives a contact angle of about 44.5 degrees (no fluid-solid force, G_w = 0).
Temperature (MultiphaseThermal with PoolBoiling.prepare_RHS): Eq. (18), lambda = rho c_v chi with c_v = 6 and c_v chi = 0.028, classical
RK4 (Eqs. (19)-(20)) with rho and v at the t level, isotropic central differences. The bottom wall is held at T_b = T_s + dT, the top
wall at T_s = 0.86 T_c (rho_L = 6.5, rho_V = 0.38). 600 x 150 domain, liquid for 0 <= y < 90 and vapour above, T = T_s initially.

Not specified in the paper and chosen here:
  - the relaxation rates other than the shear ones: s_rho = s_j = 1.0, s_e = s_zeta = 0.8, s_q = 1.1 (Li, Luo & Li 2013);
  - the shear relaxation time, interpolated linearly in density between the vapour and liquid values;
  - the "small fluctuations" that enhance the bubble formation: a fixed random perturbation of the bottom-wall temperature, uniform
    in +-1 % of dT (a +-10 % perturbation seeds so many nucleation sites that film boiling never forms at dT = 0.035).
The default dT = 0.0137 is the nucleate-boiling case of Fig. 1 of the paper (Ja = c_v dT / h_fg = 0.144).
"""

import logging
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit

jax.config.update("jax_enable_x64", True)  # f64: see precision below

from jax_lab.core.base import method_jit
from jax_lab.core.boundary_conditions import DirichletTemperature
from jax_lab.core.lattice import LatticeD2Q9
from jax_lab.core.shanchen.eos import PengRobinson
from jax_lab.core.shanchen.multiphase import MultiphaseMRT
from jax_lab.core.shanchen.thermal import MultiphaseThermal
from jax_lab.core.utils import save_fields_hdf5_xdmf

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_pool_boiling_2d")


class PoolFluid(MultiphaseMRT):
    """Pseudopotential MRT fluid of Li et al. (2015): Eq. (8) forcing, Eq. (7) force, Zou-He walls and a density-dependent viscosity.

    No library boundary conditions are set, so the streaming is periodic in both directions; the collision rebuilds the unknown
    populations of the wall rows (y = 0 and y = L_y) with the Zou-He no-slip scheme before anything else uses them.
    """

    def set_boundary_conditions(self):
        pass

    def initialize_macroscopic_fields(self):
        y = np.broadcast_to(np.arange(self.ny), (self.nx, self.ny))
        rho = np.where(y < h_liquid, rho_l, rho_g).reshape((self.nx, self.ny, 1))
        rho = self.distributed_array_init((self.nx, self.ny, 1), self.precision_policy.compute_dtype, init_val=rho)
        u = self.distributed_array_init((self.nx, self.ny, 2), self.precision_policy.compute_dtype, init_val=np.zeros((self.nx, self.ny, 2)))
        return [self.precision_policy.cast_to_output(rho)], [self.precision_policy.cast_to_output(u)]

    @staticmethod
    def zou_he_walls(f):
        """Zou-He no-slip (u = 0) at the wet wall nodes: rebuild the populations that streamed in across the wall."""
        f0, f1 = f[:, 0], f[:, -1]
        d0 = 0.5 * (f0[:, 1] - f0[:, 3])
        d1 = 0.5 * (f1[:, 1] - f1[:, 3])
        bottom = f0.at[:, 2].set(f0[:, 4]).at[:, 5].set(f0[:, 7] - d0).at[:, 6].set(f0[:, 8] + d0)
        top = f1.at[:, 4].set(f1[:, 2]).at[:, 7].set(f1[:, 5] + d1).at[:, 8].set(f1[:, 6] - d1)
        return f.at[:, 0].set(bottom).at[:, -1].set(top)

    def li_fields(self, f, T):
        """Density, force-corrected velocity, total force, interaction force and pseudopotential from post-streaming populations
        whose wall rows have been completed by zou_he_walls (Eqs. (6), (7) and (9))."""
        c = np.asarray(self.lattice.c)  # (2, q)
        rho = f.sum(-1)
        jx = (f * c[0]).sum(-1)
        jy = (f * c[1]).sum(-1)
        p = self.compute_pressure([rho[..., None]], T=T)[0][..., 0]
        psi = jnp.sqrt(jnp.maximum(2.0 * (rho * self.lattice.cs2 - p), 0.0))  # G = -1, c = 1
        Fmx = jnp.zeros_like(rho)
        Fmy = jnp.zeros_like(rho)
        for i in range(1, self.q):
            ex, ey = int(c[0, i]), int(c[1, i])
            w = 1.0 / 3.0 if ex * ex + ey * ey == 1 else 1.0 / 12.0
            psi_n = jnp.roll(psi, (-ex, -ey), axis=(0, 1))
            Fmx, Fmy = Fmx + w * ex * psi_n, Fmy + w * ey * psi_n
        interior = jnp.ones_like(rho).at[:, (0, -1)].set(0.0)  # the force is not applied at the walls
        Fmx, Fmy = psi * Fmx * interior, psi * Fmy * interior
        Fby = -(rho - rho.mean()) * gravity * interior
        Fx, Fy = Fmx, Fmy + Fby
        ux = (jx + 0.5 * Fx) / rho
        uy = (jy + 0.5 * Fy) / rho
        return rho, ux, uy, Fx, Fy, Fmx, Fmy, psi

    @partial(method_jit, static_argnums=(0,))
    def collision(self, fin_tree, T=None):
        f = self.zou_he_walls(self.precision_policy.cast_to_compute(fin_tree[0]))
        rho, ux, uy, Fx, Fy, Fmx, Fmy, psi = self.li_fields(f, T)
        nu = nu_v + (jnp.clip(rho, rho_g, rho_l) - rho_g) / (rho_l - rho_g) * (nu_l - nu_v)
        s_nu = 1.0 / (3.0 * nu + 0.5)
        u2 = ux * ux + uy * uy
        uF = ux * Fx + uy * Fy
        mechanical = sigma * (Fmx * Fmx + Fmy * Fmy) / (psi * psi + 1e-30)
        meq = jnp.stack([rho, rho * (-2 + 3 * u2), rho * (1 - 3 * u2), rho * ux, -rho * ux, rho * uy, -rho * uy,
                         rho * (ux * ux - uy * uy), rho * ux * uy], -1)  # fmt: skip
        S = jnp.stack([jnp.zeros_like(rho), 6 * uF + mechanical / (1 / s_e - 0.5), -6 * uF - mechanical / (1 / s_zeta - 0.5),
                       Fx, -Fx, Fy, -Fy, 2 * (ux * Fx - uy * Fy), ux * Fy + uy * Fx], -1)  # fmt: skip
        s = jnp.stack([jnp.full_like(rho, v) for v in (s_rho, s_e, s_zeta, s_j, s_q, s_j, s_q)] + [s_nu, s_nu], -1)
        M = jnp.asarray(M_np, f.dtype)
        M_inv = jnp.asarray(np.linalg.inv(M_np), f.dtype)
        m = f @ M.T
        m_post = m - s * (m - meq) + (1.0 - 0.5 * s) * S
        return [self.precision_policy.cast_to_output(m_post @ M_inv.T)]


class PoolBoiling(MultiphaseThermal):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.thermal_diffusivity_factor = kwargs.get("thermal_diffusivity_factor")
        self.initial_mass = None

    def initialize_temperature_field(self):
        T = T_sat * np.ones((nx, ny, 1))
        T[:, 0, 0] = T_bottom
        return T

    def set_thermal_boundary_conditions(self):
        x = np.arange(nx)
        self.thermal_BCs = [
            DirichletTemperature((x, np.zeros(nx, int)), prescribed=T_bottom[:, None]),
            DirichletTemperature((x, np.full(nx, ny - 1)), prescribed=T_top),
        ]

    def fields_for_temperature(self, state_tree, T):
        """rho and v at the t level (Eq. (6)), from the post-streaming populations of this step."""
        fluid = self.fluid_solver
        f = fluid.zou_he_walls(self.precision_policy.cast_to_compute(fluid.stream(state_tree[0])))
        rho, ux, uy, *_ = fluid.li_fields(f, T)
        return [rho[..., None]], [jnp.stack([ux, uy], -1)]

    @partial(jit, static_argnums=(0, 4))
    def step(self, T_prev, state_tree, timestep, return_fpost=False):
        T = self.apply_bc(self.precision_policy.cast_to_compute(T_prev), timestep)
        rho_tree, u_tree = self.fields_for_temperature(state_tree, T)
        state_tree, f_postcollision_tree = self.fluid_solver.step(state_tree, timestep, return_fpost, T)
        T = self.apply_bc(self._advance_temperature(T, timestep, rho_tree, u_tree), timestep)
        return self.precision_policy.cast_to_output(T), state_tree, f_postcollision_tree

    def update_macroscopic_output(self, f_tree, T):
        fluid = self.fluid_solver
        f = fluid.zou_he_walls(self.precision_policy.cast_to_compute(f_tree[0]))
        rho, ux, uy, *_ = fluid.li_fields(f, self.precision_policy.cast_to_compute(T))
        return [rho[..., None]], [jnp.stack([ux, uy], -1)]

    def prepare_RHS(self, rho_tree, u_tree):
        """T-independent parts of Eq. (18), frozen over the Runge-Kutta stages:
        RHS = (-v + grad(lambda) / (rho c_v)) . grad T + chi lap T - T (dp_EOS/dT) div v / (rho c_v), lambda = rho c_v chi."""
        rho = self.fluid_solver.compute_total_density(rho_tree)
        u = self.fluid_solver.compute_total_velocity(rho_tree, u_tree)
        u = u.at[:, (0, -1), :].set(0.0)  # no-slip walls
        conductivity = rho * self.c_v * self.thermal_diffusivity_factor  # lambda = rho c_v chi
        rho_c_v = rho * self.c_v
        velocity = -u + self.grad_x(conductivity) / rho_c_v
        diffusivity = conductivity / rho_c_v
        expansion = self.divergence_x(u) / rho_c_v
        return rho_tree, velocity, diffusivity, expansion, None if self._uses_default_source() else rho_c_v

    def output_data(self, **kwargs):
        timestep = kwargs["timestep"]
        rho = np.array(kwargs["rho"][0][0, ..., 0])
        u = np.array(kwargs["u"][0][0, ...])
        T = np.array(kwargs["T"][0, ..., 0])
        u[:, (0, -1), :] = 0.0
        if not np.isfinite(rho).all() or not np.isfinite(T).all():
            logger.info(f"Simulation diverged at timestep {timestep}.")
            self.stop_simulation = True
            return
        mass = float(rho.sum(dtype=np.float64))
        if self.initial_mass is None:
            self.initial_mass = mass
        relative_mass_error = abs(mass - self.initial_mass) / self.initial_mass
        # wall heat flux q = -lambda dT/dy at the heated wall (one-sided difference), averaged over the wall
        q_wall = float(np.mean(-rho[:, 0] * specific_heat * thermal_diffusivity_factor * (T[:, 1] - T[:, 0])))
        fields = {"rho": rho, "u_x": u[..., 0], "u_y": u[..., 1], "T": T}
        save_fields_hdf5_xdmf(timestep, fields, output_dir, prefix="pool_boiling")
        logger.info(
            f"timestep {timestep}: wall heat flux = {q_wall:.3e}, T/Tc = {T.min() / Tc:.4f}/{T.max() / Tc:.4f}, "
            f"max |u| = {np.hypot(u[..., 0], u[..., 1]).max():.3e}, mass error = {relative_mass_error:.2e}"
        )


if __name__ == "__main__":
    precision = "f64/f64"
    nx = 600
    ny = 151  # L_y = 150: wall nodes at y = 0 and y = 150
    h_liquid = 90

    # Peng-Robinson EOS, Eq. (21)
    a = 3 / 49
    b = 2 / 21
    R = 1.0
    pr_omega = 0.344
    Tc = 0.0778 / 0.45724 * a / (b * R)
    T_sat = 0.86 * Tc
    rho_l = 6.4989  # coexistence densities at 0.86 Tc (Maxwell construction)
    rho_g = 0.3797

    wall_superheat = 0.0137  # dT = T_b - T_s, lattice units (Fig. 1 of the paper)
    fluctuation = 0.01  # fixed random perturbation of the heater temperature, fraction of dT
    rng = np.random.default_rng(0)
    T_bottom = T_sat + wall_superheat * (1.0 + fluctuation * rng.uniform(-1.0, 1.0, nx))
    T_top = T_sat

    specific_heat = 6.0
    thermal_diffusivity_factor = 0.028 / specific_heat  # chi, with c_v chi = 0.028 (lambda = 0.028 rho)
    gravity = 3e-5
    nu_l, nu_v = 0.1, 0.5 / 3.0
    sigma = 1.2
    s_rho, s_e, s_zeta, s_j, s_q = 1.0, 0.8, 0.8, 1.0, 1.1

    # D2Q9 orthogonal moment basis (rho, e, zeta, j_x, q_x, j_y, q_y, p_xx, p_xy), m_eq of Eq. (5)
    e = LatticeD2Q9().c.T
    en = np.linalg.norm(e, axis=1)
    M_np = np.zeros((9, 9))
    M_np[0, :] = en**0
    M_np[1, :] = -4 * en**0 + 3 * en**2
    M_np[2, :] = 4 * en**0 - (21 / 2) * en**2 + (9 / 2) * en**4
    M_np[3, :] = e[:, 0]
    M_np[4, :] = (-5 * en**0 + 3 * en**2) * e[:, 0]
    M_np[5, :] = e[:, 1]
    M_np[6, :] = (-5 * en**0 + 3 * en**2) * e[:, 1]
    M_np[7, :] = e[:, 0] ** 2 - e[:, 1] ** 2
    M_np[8, :] = e[:, 0] * e[:, 1]

    eos = PengRobinson(a=[a], b=[b], R=[R], pr_omega=[pr_omega], temperature_field_type="thermal")
    kwargs = {
        "n_components": 1,
        "lattice": LatticeD2Q9(precision),
        "nx": nx,
        "ny": ny,
        "nz": 0,
        "g_kkprime": -1.0 * np.ones((1, 1)),
        "EOS": eos,
        "body_force": None,
        "lambda_": [1.0],
        "M": [M_np],
        "s_rho": [s_rho],
        "s_e": [s_e],
        "s_eta": [s_zeta],
        "s_j": [s_j],
        "s_q": [s_q],
        "s_v": [1.0 / (3.0 * nu_l + 0.5)],  # unused: PoolFluid.collision relaxes the shear moments with s_nu(rho)
        "kappa": [0.0],
        "precision": precision,
        "io_rate": 1000,
        "print_info_rate": 1000,
        "checkpoint_rate": 0,
    }
    fluid = PoolFluid(**kwargs)

    thermal_kwargs = {
        "fluid_solver": fluid,
        "specific_heat": specific_heat,
        "thermal_conductivity": 1.0,
        "thermal_diffusivity_factor": thermal_diffusivity_factor,
        "rk_substeps": 1,
    }
    sim = PoolBoiling(**thermal_kwargs)
    sim.run(40000)
