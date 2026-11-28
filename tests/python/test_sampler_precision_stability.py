"""REQ-SAMPLE-2044 / REQ-SAMPLE-2110: precision settings preserve sampler carries."""

import jax
import jax.numpy as jnp
import pytest

from carnot.samplers.casal import CASALSampler, casal_sample
from carnot.samplers.continuous_gumbel import ContinuousGumbelSampler


class Quadratic:
    """A differentiable energy that preserves the caller's state precision."""

    def grad_energy(self, state):
        return 2 * state


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("hard", [False, True])
def test_gumbel_preserves_carry_with_x64_enabled(dtype, hard):
    """SCENARIO-SAMPLE-2044-DTYPE-STABILITY: both categorical modes retain dtype."""
    with jax.enable_x64():
        init = jnp.array([0.25, -0.5], dtype=dtype)
        chain = ContinuousGumbelSampler(hard=hard).sample_chain(
            Quadratic(), init, 4, key=jax.random.PRNGKey(2044)
        )
        assert chain.dtype == init.dtype
        assert chain.shape == (4, 2)
        assert jnp.isfinite(chain).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("project", [False, True])
def test_casal_preserves_carry_with_x64_enabled(dtype, project):
    """SCENARIO-SAMPLE-2110-DTYPE-STABILITY: projection and rejection agree on dtype."""

    class Float32Projection:
        def project_vector(self, value):
            return value.astype(jnp.float32)

    with jax.enable_x64():
        init = jnp.array([0.25, -0.5], dtype=dtype)
        result = casal_sample(
            lambda state: jnp.sum(state**2),
            lambda state: jnp.asarray(0, dtype=state.dtype),
            init,
            4,
            jax.random.PRNGKey(2110),
            pinet_layer=Float32Projection() if project else None,
        )
        assert result.dtype == init.dtype
        assert result.shape == init.shape
        assert jnp.isfinite(result).all()


def test_gumbel_default_seed_is_repeatable():
    """REQ-SAMPLE-2044-5: callers omitting a key get reproducible finite samples."""
    init = jnp.array([0.25, -0.5])
    sampler = ContinuousGumbelSampler()
    assert jnp.array_equal(
        sampler.sample(Quadratic(), init, 3), sampler.sample(Quadratic(), init, 3)
    )


@pytest.mark.parametrize(
    "options,field",
    [
        ({"step_size": 0}, "step_size"),
        ({"dual_step_size": 0}, "dual_step_size"),
        ({"n_steps": -1}, "n_steps"),
        ({"projection_steps": 0}, "projection_steps"),
        ({"projection_damping": -1}, "projection_damping"),
        ({"constraints": []}, "constraints"),
    ],
)
def test_casal_rejects_invalid_parameters(options, field):
    """REQ-SAMPLE-2245: invalid sampler parameters fail at construction."""
    with pytest.raises(ValueError, match=field):
        CASALSampler(**dict({"constraints": lambda x: x.sum()}, **options))


@pytest.mark.parametrize("linear", ["vector", "matrix", "mixed"])
@pytest.mark.parametrize("energy", ["callable", "method", "gradient"])
def test_casal_linear_constraints_and_energy_interfaces(linear, energy):
    """REQ-SAMPLE-2245: supported constraint and energy interfaces enforce the same equality."""
    matrix = jnp.array([1.0, 1.0]) if linear == "vector" else jnp.array([[1.0, 1.0]])
    constraint = (matrix, jnp.array(1.0))
    constraints = [constraint, lambda x: x[0] - 0.25] if linear == "mixed" else constraint

    class Energy:
        def energy(self, value):
            return jnp.sum(value**2)

    model = Quadratic() if energy == "gradient" else Energy() if energy == "method" else jnp.sum
    sampler = CASALSampler(constraints=constraints, n_steps=1, noise_scale=0)
    assert not sampler.dual_update_converged()
    result = sampler.sample(jnp.array([0.2, 0.4]), model)
    assert float(result.sum()) == pytest.approx(1, abs=1e-5)
    if linear == "mixed":
        assert float(result[0]) == pytest.approx(0.25, abs=1e-5)
    assert sampler.dual_update_converged(tolerance=1e-4)


def test_casal_zero_steps_and_invalid_interfaces():
    """REQ-SAMPLE-2245: zero steps still project; malformed interfaces are refused."""
    sampler = CASALSampler(constraints=lambda x: x.sum() - 1, n_steps=0)
    result = sampler.sample(jnp.array([0.2, 0.4]), jnp.sum)
    assert float(result.sum()) == pytest.approx(1, abs=1e-5)
    assert sampler.last_violation_history.shape == (1,)
    assert sampler.dual_update_converged()
    with pytest.raises(TypeError, match="energy_fn"):
        CASALSampler(constraints=lambda x: x.sum(), n_steps=1).sample(result, object())
    with pytest.raises(TypeError, match="each constraint"):
        CASALSampler(constraints=[object()]).sample(result, jnp.sum)
