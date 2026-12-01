"""Independent numerical replay of the returned schedule and plant equations."""
import math
from .ups import next_soc, reserve_floor, terminal_bounds


def validate_result(problem, result):
    if not result['feasible_incumbent']:
        raise RuntimeError('No feasible incumbent; solver status: '+result['status'])
    cfg, jobs = problem.cfg, problem.jobs
    n = cfg['simulation']['server_count']
    dt = cfg['simulation']['time_step_hours']
    u, obj = cfg['ups'], cfg['objective']
    tol = 1e-6
    errors = {}
    def check(name, error, tolerance=tol):
        if not math.isfinite(float(error)):
            raise RuntimeError(f'{name} failed: nonfinite residual')
        error = max(0.,float(error))
        errors[name] = max(errors.get(name,0.),error)
        if not math.isfinite(error) or error > tolerance:
            raise RuntimeError(f'{name} failed: {error:g} > {tolerance:g}')
    schedule = {row['job_id']:row for row in result['schedule']}
    if [row['hour'] for row in result['hours']] != problem.hours:
        raise RuntimeError('Missing or unordered solution hours')
    missed = set(result['missed_jobs'])
    if len(schedule) != len(result['schedule']) or len(missed) != len(result['missed_jobs']):
        raise RuntimeError('Duplicate task accounting')
    if set(schedule) & missed or set(schedule) | missed != {j.Job_ID for j in jobs}:
        raise RuntimeError('Incomplete task accounting')
    for j in jobs:
        if j.Job_ID in schedule:
            a = schedule[j.Job_ID]
            if not (0 <= a['server'] < n and problem.hour <= a['start'] <= j.latest_start_time):
                raise RuntimeError('Invalid task assignment')
    # Verify the same deterministic forced-service semantics independently.
    for k,j in enumerate(jobs):
        if j.Job_ID not in missed:
            continue
        for s in range(n):
            active = [other for kk,other in enumerate(jobs) if other.Job_ID in schedule
                      and schedule[other.Job_ID]['server']==s
                      and schedule[other.Job_ID]['start'] <= j.latest_start_time < schedule[other.Job_ID]['start']+other.Duration
                      and (schedule[other.Job_ID]['start'] < j.latest_start_time or kk < k)]
            if (sum(x.CPU_Util for x in active)+j.CPU_Util <= cfg['server_capacity']['cpu']+tol
                and sum(x.Mem_Util for x in active)+j.Mem_Util <= cfg['server_capacity']['memory']+tol):
                raise RuntimeError('Missed task had a feasible server at latest start')
    soc, prev_tin = problem.initial_soc, problem.previous_temperature
    total_cost = weighted_cost = 0.
    for row in result['hours']:
        t, tin = row['hour'],row['tin']
        cpu,mem = [0.]*n,[0.]*n
        for j in jobs:
            a = schedule.get(j.Job_ID)
            if a and a['start'] <= t < a['start']+j.Duration:
                cpu[a['server']] += j.CPU_Util
                mem[a['server']] += j.Mem_Util
        for s in range(n):
            check('cpu_capacity',cpu[s]-cfg['server_capacity']['cpu'])
            check('memory_capacity',mem[s]-cfg['server_capacity']['memory'])
            check('cpu_model',abs(cpu[s]-row[f'cpu{s}']))
            check('memory_model',abs(mem[s]-row[f'mem{s}']))
        check('temperature_lower',problem.th.tin_min_c-tin)
        check('temperature_upper',tin-problem.th.tin_max_c)
        ps = problem.sm.total_power_kw(cpu,mem,tin)
        pd,pc = problem.th.data_center_power_kw(ps,tin,problem.profiles[t]['outdoor_temperature_c'],prev_tin,dt)
        check('server_power',abs(ps-row['ps']))
        check('cooling_power',abs(pc-row['pc']))
        check('dc_power',abs(pd-row['pd']))
        ch,dis = row['ch'],row['dis']
        check('negative_charge',-ch)
        check('negative_discharge',-dis)
        check('charge_rating',ch-u['p_charge_max_kw'])
        check('discharge_rating',dis-u['p_discharge_max_kw'])
        check('charge_discharge_exclusivity',min(ch,dis))
        check('no_battery_export',dis-pd)
        check('nonnegative_grid',-row['grid'])
        check('power_balance',abs(row['grid']-(pd+ch-dis)))
        soc = next_soc(soc,ch,dis,u,dt)
        check('soc_dynamics',abs(soc-row['soc']))
        check('soc_upper',soc-u['soc_max'])
        check('reserve_lower',reserve_floor(problem.profiles[t]['reserve_energy_kwh'],u)-soc)
        lo,hi = terminal_bounds(u,cfg['simulation']['horizon']-t-1,dt,problem.idle_kw)
        check('terminal_reachability_lower',lo-soc)
        check('terminal_reachability_upper',soc-hi)
        cost = problem.profiles[t]['price_per_kwh']*row['grid']*dt
        total_cost += cost
        weighted_cost += obj['discount_factor']**(t-problem.hour)*obj['cost_weight']*cost/obj['cost_normalizer']
        prev_tin = tin
    if u['terminal_mode']=='cyclic':
        check('terminal_soc',abs(soc-u['terminal_soc_target']),u['terminal_soc_tolerance'])
    penalty = sum(obj['discount_factor']**(j.latest_start_time-problem.hour)*obj['deadline_miss_penalty']
                  for j in jobs if j.Job_ID in missed)
    check('objective',abs(weighted_cost+penalty-result['objective']))
    return {'passed':True,'max_residuals':errors,'electricity_cost':total_cost,
            'discounted_cost_term':weighted_cost,'discounted_miss_penalty':penalty,
            'terminal_soc':soc,'scheduled_jobs':len(schedule),'missed_jobs':len(missed)}
