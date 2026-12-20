"""
step and advance receive the solver's x-split device arrays (bounce-back and wetting masks, average-density denominators,
boundary-pass rows) as arguments instead of embedding them as constants (see device_array_jit in base.py). The results
must match the embedded-constant path, the methods called inside the step must see the arguments, and no field-sized
constant may remain in the compiled step.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np

from jax_lab.core.base import _EMBEDDED_ARRAY_MAX_BYTES
from jax_lab.core.boundary_conditions import BounceBack
from jax_lab.core.lattice import LatticeD3Q19
from jax_lab.core.models import BGKSim
from jax_lab.core.shanchen.eos import VanderWaals
from jax_lab.core.shanchen.multiphase import MultiphaseBGK

PRECISION = "f32/f32"
DOMAIN = (8 * jax.device_count(), 12, 10)
STEPS = 12


def _solid():
    """Random grains (fixed seed) and a two-cell floor; the floor's top layer wets."""
    rng = np.random.default_rng(3)
    solid = rng.random(DOMAIN) < 0.15
    solid[:, :, :2] = True
    return solid


class WettingDroplet(MultiphaseBGK):
    """Single-component water-like liquid slab over a porous floor, improved virtual density wetting on the grains."""

    def set_boundary_conditions(self):
        grains = np.argwhere(_solid())
        theta = np.where(grains[:, 2] % 2 == 0, np.pi / 3, 2 * np.pi / 3)[:, None]
        self.BCs[0].append(BounceBack(tuple(grains.T), self.grid_info, self.precision_policy, theta, 1.1, 0.1))

    def initialize_macroscopic_fields(self):
        z = np.arange(DOMAIN[2])
        # Within the range where psi = sqrt(2 (cs2 rho - p)) is real for this EOS
        rho = 1.0 + (2.5 - 1.0) * (0.5 - 0.5 * np.tanh(z - DOMAIN[2] / 2))
        rho = np.broadcast_to(rho, DOMAIN)[..., None].astype(np.float32)
        return [self.distributed_array_init((*DOMAIN, 1), jnp.float32, init_val=rho)], [self.distributed_array_init((*DOMAIN, 3), jnp.float32)]


class PorousChannel(BGKSim):
    def set_boundary_conditions(self):
        self.BCs.append(BounceBack(tuple(np.argwhere(_solid()).T), self.grid_info, self.precision_policy))


def _multiphase(hoist):
    sim = WettingDroplet(
        lattice=LatticeD3Q19(PRECISION),
        omega=[1.0],
        nx=DOMAIN[0],
        ny=DOMAIN[1],
        nz=DOMAIN[2],
        precision=PRECISION,
        io_rate=0,
        print_info_rate=0,
        checkpoint_rate=0,
        n_components=1,
        g_kkprime=-np.ones((1, 1)),
        lambda_=[1.0],
        EOS=VanderWaals(a=[9.0 / 49.0], b=[2.0 / 21.0], R=[1.0], T=0.8 * 0.5714285714),
        wetting_formulation="improved_virtual_density",
    )
    if not hoist:
        # The embedded-constant path: no arrays collected, so step and advance capture them all
        sim._device_array_leaves = dict
    return sim


def _single_phase(hoist):
    sim = PorousChannel(
        lattice=LatticeD3Q19(PRECISION),
        omega=1.2,
        nx=DOMAIN[0],
        ny=DOMAIN[1],
        nz=DOMAIN[2],
        precision=PRECISION,
        io_rate=0,
        print_info_rate=0,
        checkpoint_rate=0,
    )
    if not hoist:
        # The embedded-constant path: no arrays collected, so step and advance capture them all
        sim._device_array_leaves = dict
    return sim


def _final(sim):
    f = sim.run(STEPS)
    return np.asarray(f[0] if isinstance(f, (list, tuple)) else f)


def test_multiphase_arguments_match_constants():
    hoisted, embedded = _final(_multiphase(True)), _final(_multiphase(False))
    assert np.isfinite(hoisted).all()
    np.testing.assert_allclose(hoisted, embedded, rtol=1e-5, atol=1e-6)


def test_single_phase_arguments_match_constants():
    hoisted, embedded = _final(_single_phase(True)), _final(_single_phase(False))
    assert np.isfinite(hoisted).all()
    np.testing.assert_allclose(hoisted, embedded, rtol=1e-5, atol=1e-6)


def test_step_takes_split_arrays_as_arguments():
    sim = _multiphase(True)
    arrays = sim._device_array_leaves()
    if jax.device_count() == 1:
        # One device: nothing is split, only large arrays are passed (see _is_x_sharded)
        assert all(array.nbytes >= _EMBEDDED_ARRAY_MAX_BYTES for leaves in arrays.values() for array in leaves)
        return
    for name in ("bounceback_mask", "solid_mask_streamed", "average_density_denominator", "dense_improved_wetting_data", "streaming_bc_data"):
        assert name in arrays, name
    state = sim.state_from_populations(sim.assign_fields_sharded())
    text = sim.step.jitted.lower(sim, arrays, state, 0, False, None).as_text()
    # A constant with the domain's spatial shape would be an array captured instead of passed
    spatial = "x".join(str(n) for n in DOMAIN)
    assert not re.search(rf"dense<.*?tensor<{spatial}", text), "field-sized constant embedded in the step"

    # The arguments are what the step uses: a different wetting mask (no wetting nodes) changes the result
    mask, scale, offset = sim.dense_improved_wetting_data[0]
    out = sim.step(state, 0)[0]
    sim.dense_improved_wetting_data = [(jnp.zeros_like(mask), scale, offset)]
    changed = sim.step(state, 0)[0]
    assert not all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(changed), strict=True))
