"""
Example: A custom generator device and a custom model factory.

``create_lindist_model`` assembles a model from providers: one network provider
(``BFMProvider``) plus one provider per device type (load, generator, capacitor, ...).
To change how a device behaves you subclass its provider and build the model with your
own factory. Nothing in ``distopf`` needs to be edited.

This example:

1. Subclasses ``GeneratorProvider`` to enforce a minimum power factor on
   PQ-controlled generators (|q| <= tan(acos(pf_min)) * p).
2. Writes a factory, ``create_pf_limited_model``, that uses the new provider in place
   of the stock one and accepts a new ``min_power_factor`` option.
3. Solves the same case with the stock factory and the custom factory and compares them.

Requires the ``ipopt`` executable on PATH.
"""

import math

import pyomo.environ as pyo

import distopf as opf
from distopf.api import Case, create_case
from distopf.pyomo_models import create_lindist_model, loss_objective_rule, set_objective, solve
from distopf.pyomo_models.common.factory import create_model
from distopf.pyomo_models.common.model_types import ControlVariable
from distopf.pyomo_models.devices.battery import BatteryProvider
from distopf.pyomo_models.devices.capacitor import CapacitorProvider
from distopf.pyomo_models.devices.generator import GeneratorProvider
from distopf.pyomo_models.devices.line_charging import LineChargingProvider
from distopf.pyomo_models.devices.load import LoadProvider
from distopf.pyomo_models.devices.regulator import RegulatorProvider
from distopf.pyomo_models.devices.transformer_shunt import TransformerShuntProvider
from distopf.pyomo_models.network.bfm import BFMProvider


# --------------------------------------------------------------------------------------
# 1. A modified generator provider
# --------------------------------------------------------------------------------------
class PowerFactorLimitedGeneratorProvider(GeneratorProvider):
    """Stock generator model plus a minimum power factor on PQ-controlled generators.

    Sets, parameters, variables and power injections are inherited unchanged. Only
    ``add_constraints`` is extended. The option ``min_power_factor`` is read from the
    ``config`` object that the factory passes to every provider.
    """

    def add_constraints(self, model, config) -> None:
        super().add_constraints(model, config)  # all stock generator constraints

        min_power_factor = getattr(config, "min_power_factor", None)
        if min_power_factor is None:
            return
        if not 0 < min_power_factor <= 1:
            raise ValueError(f"min_power_factor must be in (0, 1], got {min_power_factor}")
        q_per_p = math.tan(math.acos(min_power_factor))

        def pf_rule(m, device, phase, t, sign):
            if m.gen_control[device, phase] != ControlVariable.PQ:
                return pyo.Constraint.Skip
            return sign * m.q_gen[device, phase, t] <= q_per_p * m.p_gen[device, phase, t]

        # p_gen >= 0, so q_gen is limited to [-q_per_p * p_gen, +q_per_p * p_gen].
        model.gen_pf_upper = pyo.Constraint(
            model.gen_device_phase_set,
            model.time_set,
            rule=lambda m, d, ph, t: pf_rule(m, d, ph, t, sign=1),
        )
        model.gen_pf_lower = pyo.Constraint(
            model.gen_device_phase_set,
            model.time_set,
            rule=lambda m, d, ph, t: pf_rule(m, d, ph, t, sign=-1),
        )


# --------------------------------------------------------------------------------------
# 2. A custom factory
# --------------------------------------------------------------------------------------
def create_pf_limited_model(
    case: Case,
    min_power_factor: float | None = None,
    control_capacitors: bool = False,
    control_regulators: bool = False,
    **kwargs,
):
    """Same as ``create_lindist_model``, but with ``PowerFactorLimitedGeneratorProvider``.

    ``create_model`` takes the network provider (``core``) and a list of device
    providers (``devices``). Add, remove or replace entries in this list to change which
    devices the model contains. Providers run in list order.

    ``create_model`` rejects option names it does not know, so new options must be
    declared with ``extra_options``.
    """
    return create_model(
        case=case,
        core=BFMProvider(),
        devices=[
            LoadProvider(),
            PowerFactorLimitedGeneratorProvider(),  # <- replaces GeneratorProvider()
            CapacitorProvider(),
            BatteryProvider(),
            RegulatorProvider(),
            LineChargingProvider(),
            TransformerShuntProvider(),
        ],
        control_capacitors=control_capacitors,
        control_regulators=control_regulators,
        extra_options=("min_power_factor",),
        min_power_factor=min_power_factor,
        linear=True,  # LinDistFlow model. ``create_lindist_model`` sets this the same way.
        **kwargs,
    )


# --------------------------------------------------------------------------------------
# 3. Compare the stock and the custom model
# --------------------------------------------------------------------------------------
case = create_case(opf.CASES_DIR / "csv" / "ieee123_30der", start_step=12, n_steps=1)
case.gen_data["control_variable"] = "PQ"
s_base_mva = case.bus_data["s_base"].iloc[0] / 1e6

stock_model = create_lindist_model(case)
custom_model = create_pf_limited_model(case, min_power_factor=0.95)

results = {}
for label, model in (("stock", stock_model), ("pf >= 0.95", custom_model)):
    set_objective(model, loss_objective_rule)
    results[label] = solve(model, solver="ipopt", duals=False)

print(f"{'model':<12}{'loss (MW)':>12}{'max |q|/p':>12}")
for label, result in results.items():
    p = result.p_gen.set_index(["device_name", "t"])[["a", "b", "c"]]
    q = result.q_gen.set_index(["device_name", "t"])[["a", "b", "c"]]
    producing = p > 1e-4  # ignore generators that are off
    max_q_per_p = (q.abs() / p)[producing].max().max()
    print(f"{label:<12}{result.objective_value * s_base_mva:>12.6f}{max_q_per_p:>12.3f}")

limit = math.tan(math.acos(0.95))
print(f"\nLimit from min_power_factor=0.95: |q|/p <= {limit:.3f}")
print(f"Custom constraints on the model: {len(custom_model.gen_pf_upper)} + "
      f"{len(custom_model.gen_pf_lower)} (stock model has none)")
