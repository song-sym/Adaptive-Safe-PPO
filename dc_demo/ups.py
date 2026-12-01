"""UPS equations with an externally supplied load-side reserve energy input."""
import math


def reserve_floor(reserve_kwh, cfg):
    """Input is load-side kWh, before discharge losses; never silently clipped."""
    if not math.isfinite(reserve_kwh) or reserve_kwh < 0:
        raise ValueError('reserve_kwh must be finite and nonnegative')
    floor = cfg['soc_min'] + reserve_kwh / (
        cfg['discharge_efficiency'] * cfg['e_max_kwh'])
    return floor + cfg['reserve_soc_buffer']


def next_soc(soc, charge_kw, discharge_kw, cfg, dt):
    return soc + (cfg['charge_efficiency'] * charge_kw
                  - discharge_kw / cfg['discharge_efficiency']) * dt / cfg['e_max_kwh']


def terminal_bounds(cfg, remaining, dt, idle_kw):
    """Actual cyclic-inventory reachability rule; no action-projection algorithm."""
    if cfg['terminal_mode'] == 'free':
        return cfg['soc_min'], cfg['soc_max']
    target = cfg['terminal_soc_target']
    lo = target - remaining * cfg['charge_efficiency'] * cfg['p_charge_max_kw'] * dt / cfg['e_max_kwh']
    hi = target + remaining * min(cfg['p_discharge_max_kw'], idle_kw) * dt / (
        cfg['discharge_efficiency'] * cfg['e_max_kwh'])
    return max(lo, cfg['soc_min']), min(hi, cfg['soc_max'])
