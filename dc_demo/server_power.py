# Model equations retained; all coefficients must be supplied explicitly.
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class ServerPowerModel:
    """CPU/memory server model with temperature-dependent leakage power.

    CPU and memory utilizations are percentages in [0, 100]. The base
    CPU/memory model preserves the calibrated reference-temperature behavior.
    Inlet temperature affects power through estimated CPU core temperature and
    leakage response, following the structure used by Wang et al. 2025.
    """
    beta0: float
    beta1: float
    beta2: float
    beta4: float
    gamma0: float
    gamma1: float
    gamma2: float
    cpu_log_floor: float
    tin_ref_c: float
    tin_min_c: float
    tin_max_c: float
    core_temp_a1: float
    core_temp_a2: float
    leakage_c5: float
    temp_delta_peak_w: float
    temp_weight_idle: float

    def power_w(self, cpu_util: float, mem_util: float, tin_c: float) -> float:
        base_power = self.base_power_w(cpu_util=cpu_util, mem_util=mem_util)
        delta_temp = self.temperature_delta_w(cpu_util=cpu_util, tin_c=tin_c)
        return max(base_power + delta_temp, 0.0)

    def base_power_w(self, cpu_util: float, mem_util: float) -> float:
        """Return CPU/memory power at the reference inlet temperature."""
        cpu = _clip_percent(cpu_util)
        mem = _clip_percent(mem_util)
        cpu_for_log = max(cpu, self.cpu_log_floor)
        f_mem = self.gamma0 + self.gamma1 * cpu + self.gamma2 * math.log(cpu_for_log)
        return self.beta0 + self.beta1 * cpu + self.beta2 * cpu ** 2 + f_mem * mem + self.beta4 * mem ** 2

    def core_temperature_c(self, cpu_util: float, tin_c: float) -> float:
        """Estimate CPU core temperature from inlet temperature and CPU load."""
        u = _clip_percent(cpu_util) / 100.0
        return float(tin_c) + self.core_temp_a1 * (1.0 - math.exp(-self.core_temp_a2 * u))

    def temperature_delta_w(self, cpu_util: float, tin_c: float) -> float:
        """Return inlet-temperature leakage correction relative to tin_ref_c."""
        u = _clip_percent(cpu_util) / 100.0
        t_cpu = self.core_temperature_c(cpu_util=cpu_util, tin_c=tin_c)
        t_cpu_ref = self.core_temperature_c(cpu_util=cpu_util, tin_c=self.tin_ref_c)
        load_weight = self.temp_weight_idle + (1.0 - self.temp_weight_idle) * u
        return self._temperature_scale_w() * load_weight * (self._leakage_response(t_cpu) - self._leakage_response(t_cpu_ref))

    def total_power_kw(self, cpu_utils: list[float], mem_utils: list[float], tin_c: float) -> float:
        if len(cpu_utils) != len(mem_utils):
            raise ValueError('cpu_utils and mem_utils must have the same length')
        total_w = sum((self.power_w(cpu_util=cpu, mem_util=mem, tin_c=tin_c) for cpu, mem in zip(cpu_utils, mem_utils)))
        return total_w / 1000.0

    def _temperature_scale_w(self) -> float:
        peak_hot = self.core_temperature_c(cpu_util=100.0, tin_c=self.tin_max_c)
        peak_cold = self.core_temperature_c(cpu_util=100.0, tin_c=self.tin_min_c)
        response_span = self._leakage_response(peak_hot) - self._leakage_response(peak_cold)
        if response_span <= 0.0:
            raise ValueError('Temperature leakage response span must be positive')
        return self.temp_delta_peak_w / response_span

    def _leakage_response(self, core_temp_c: float) -> float:
        core_temp = max(float(core_temp_c), 1e-06)
        return math.exp(-self.leakage_c5 / core_temp)

def _clip_percent(value: float) -> float:
    return min(max(float(value), 0.0), 100.0)
