# Model equations retained; all coefficients must be supplied explicitly.
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class ThermalModel:
    """Cooling model controlled by inlet air temperature.

    Cooling-system electric power is modeled as room cooling load divided by
    COP(T_in). The cooling load can include server heat, envelope heat exchange,
    air infiltration/intrusion heat exchange, and data-center air thermal
    storage. With the geometry coefficients left at zero, the model reduces to
    the earlier stable approximation P_cool = server_heat / COP(T_in).
    """
    tin_min_c: float
    tin_max_c: float
    cop_k1: float
    cop_k2: float
    cop_k3: float
    dc_air_heat_capacity_kj_per_kg_c: float
    dc_air_density_kg_per_m3: float
    dc_air_volume_m3: float
    envelope_area_m2: float
    theta_inner_w_per_m2_c: float
    theta_outer_w_per_m2_c: float
    envelope_resistance_m2_c_per_w: float
    air_exchange_per_day: float
    outside_air_heat_capacity_kj_per_kg_c: float
    outside_air_density_kg_per_m3: float
    outside_air_volume_m3: float
    intrusion_heat_transfer_coeff_w_per_m2_c: float
    chi1: float
    chi2: float
    chi3: float

    def validate_tin(self, tin_c: float) -> bool:
        return self.tin_min_c <= tin_c <= self.tin_max_c

    def clip_tin(self, tin_c: float) -> float:
        return min(max(float(tin_c), self.tin_min_c), self.tin_max_c)

    def cop(self, tin_c: float) -> float:
        tin = self.clip_tin(tin_c)
        cop = self.cop_k1 * tin ** 2 + self.cop_k2 * tin + self.cop_k3
        if cop <= 0:
            raise ValueError(f'COP must be positive, got {cop}')
        return cop

    def heat_exchange_kw(self, tin_c: float, tw_c: float) -> tuple[float, float, float]:
        """Return Q_H1, Q_H2, Q_H3 in kW.

        Positive values mean heat is dissipated from the data center to outside.
        Negative values mean the outside environment adds heat to the room.
        """
        delta_t = self.clip_tin(tin_c) - float(tw_c)
        q_h1 = self._envelope_conduction_kw(delta_t)
        q_h2 = self._air_infiltration_kw(delta_t)
        q_h3 = self._air_intrusion_kw(delta_t)
        return (q_h1, q_h2, q_h3)

    def thermal_storage_kw(self, tin_c: float, tin_prev_c: float | None=None, time_step_hours: float=1.0) -> float:
        """Return C*rho*V*dT/dt in kW for the data-center indoor air."""
        if tin_prev_c is None or self.dc_air_volume_m3 <= 0.0:
            return 0.0
        dt_hours = max(float(time_step_hours), 1e-09)
        delta_t = self.clip_tin(tin_c) - self.clip_tin(tin_prev_c)
        thermal_mass_kj_per_c = self.dc_air_heat_capacity_kj_per_kg_c * self.dc_air_density_kg_per_m3 * self.dc_air_volume_m3
        return thermal_mass_kj_per_c * delta_t / dt_hours / 3600.0

    def cooling_load_kw(self, server_heat_kw: float, tin_c: float, tw_c: float, tin_prev_c: float | None=None, time_step_hours: float=1.0) -> float:
        """Return Q_cool = H_DC - sum(Q_Hi) - C*rho*V*dT/dt in kW."""
        heat_kw = max(float(server_heat_kw), 0.0)
        q_h1, q_h2, q_h3 = self.heat_exchange_kw(tin_c=tin_c, tw_c=tw_c)
        storage_kw = self.thermal_storage_kw(tin_c=tin_c, tin_prev_c=tin_prev_c, time_step_hours=time_step_hours)
        return max(heat_kw - q_h1 - q_h2 - q_h3 - storage_kw, 0.0)

    def cooling_power_kw(self, server_heat_kw: float, tin_c: float, tw_c: float, tin_prev_c: float | None=None, time_step_hours: float=1.0) -> float:
        """Return cooling-system electric power in kW.

        P_cool = Q_cool / COP(T_in), where Q_cool includes external heat
        exchange and thermal inertia when the corresponding coefficients are set.
        """
        load_kw = self.cooling_load_kw(server_heat_kw=server_heat_kw, tin_c=tin_c, tw_c=tw_c, tin_prev_c=tin_prev_c, time_step_hours=time_step_hours)
        return load_kw / self.cop(tin_c)

    def data_center_power_kw(self, server_power_kw: float, tin_c: float, tw_c: float, tin_prev_c: float | None=None, time_step_hours: float=1.0) -> tuple[float, float]:
        p_cool_kw = self.cooling_power_kw(server_heat_kw=server_power_kw, tin_c=tin_c, tw_c=tw_c, tin_prev_c=tin_prev_c, time_step_hours=time_step_hours)
        return (server_power_kw + p_cool_kw, p_cool_kw)

    def _envelope_conduction_kw(self, delta_t_c: float) -> float:
        if self.envelope_area_m2 <= 0.0:
            return 0.0
        total_resistance = 1.0 / self.theta_inner_w_per_m2_c + self.envelope_resistance_m2_c_per_w + 1.0 / self.theta_outer_w_per_m2_c
        return self.envelope_area_m2 * delta_t_c / total_resistance / 1000.0

    def _air_infiltration_kw(self, delta_t_c: float) -> float:
        if self.air_exchange_per_day <= 0.0 or self.outside_air_volume_m3 <= 0.0:
            return 0.0
        q_w = 0.28 * self.air_exchange_per_day * self.outside_air_heat_capacity_kj_per_kg_c * self.outside_air_density_kg_per_m3 * self.outside_air_volume_m3 * delta_t_c
        return q_w / 1000.0

    def _air_intrusion_kw(self, delta_t_c: float) -> float:
        if self.envelope_area_m2 <= 0.0 or self.intrusion_heat_transfer_coeff_w_per_m2_c <= 0.0:
            return 0.0
        correction = (1.0 + self.chi1) * (1.0 + self.chi2) * (1.0 + self.chi3)
        q_w = correction * self.envelope_area_m2 * self.intrusion_heat_transfer_coeff_w_per_m2_c * delta_t_c
        return q_w / 1000.0
