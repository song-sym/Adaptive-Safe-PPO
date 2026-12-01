"""Run one optimization on an explicitly synthetic, idle-server snapshot."""
import argparse
import csv
import json
import math
import platform
from pathlib import Path
import pyscipopt
from dc_demo.workload import Job
from dc_demo.optimizer import SingleSolve
from dc_demo.validation import validate_result
from dc_demo.ups import reserve_floor

ROOT = Path(__file__).resolve().parent


def load_inputs(config_path, profiles_path, jobs_path, hour=None):
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    def finite(value):
        if isinstance(value,dict):
            for x in value.values(): finite(x)
        elif isinstance(value,list):
            for x in value: finite(x)
        elif isinstance(value,(int,float)) and not math.isfinite(value):
            raise ValueError('Nonfinite configuration value')
    finite(cfg)
    sim,u = cfg['simulation'],cfg['ups']
    if sim['horizon'] != 24 or sim['time_step_hours'] != 1 or sim['server_count'] != 10:
        raise ValueError('This minimal release supports the 24 hourly steps / 10-server demonstration')
    if cfg['server_capacity'] != {'cpu':100.0,'memory':100.0}:
        raise ValueError('CPU and memory capacities must be 100 percent')
    for key in ['e_max_kwh','charge_efficiency','discharge_efficiency','p_charge_max_kw','p_discharge_max_kw']:
        if u[key] <= 0: raise ValueError(f'{key} must be positive')
    if not (0 <= u['soc_min'] < u['soc_max'] <= 1) or u['reserve_soc_buffer'] < 0:
        raise ValueError('Invalid SOC limits or reserve buffer')
    if u['charge_efficiency'] > 1 or u['discharge_efficiency'] > 1:
        raise ValueError('Efficiencies must not exceed one')
    if u['terminal_mode'] not in ['free','cyclic']:
        raise ValueError('terminal_mode must be free or cyclic')
    for soc in [u['soc_init'],u['terminal_soc_target'],cfg['demo']['snapshot_soc']]:
        if not u['soc_min'] <= soc <= u['soc_max']:
            raise ValueError('SOC outside physical limits')
    if cfg['objective']['cost_normalizer'] <= 0 or not 0 < cfg['objective']['discount_factor'] <= 1:
        raise ValueError('Invalid objective normalization or discount')
    if cfg['solver']['time_limit_seconds'] <= 0:
        raise ValueError('Time limit must be positive')
    sm,th = cfg['server_power'],cfg['thermal']
    if not (0 < sm['cpu_log_floor'] <= 100 and sm['core_temp_a1']>0 and sm['core_temp_a2']>0 and sm['leakage_c5']>0
            and sm['temp_delta_peak_w']>0 and 0<=sm['temp_weight_idle']<=1):
        raise ValueError('Invalid server temperature or log-floor parameters')
    if not 0 < sm['tin_min_c'] < sm['tin_max_c'] or not sm['tin_min_c'] <= sm['tin_ref_c'] <= sm['tin_max_c']:
        raise ValueError('Invalid server temperature interval')
    if any(th[k]!=sm[k] for k in ['tin_min_c','tin_max_c']):
        raise ValueError('Server and thermal temperature limits must match')
    if not sm['tin_min_c'] <= cfg['demo']['previous_inlet_temperature_c'] <= sm['tin_max_c']:
        raise ValueError('Previous temperature outside limits')
    positive = ['theta_inner_w_per_m2_c','theta_outer_w_per_m2_c','envelope_resistance_m2_c_per_w']
    if any(th[k]<=0 for k in positive): raise ValueError('Thermal resistance terms must be positive')
    nonnegative = ['dc_air_heat_capacity_kj_per_kg_c','dc_air_density_kg_per_m3','dc_air_volume_m3',
                   'envelope_area_m2','air_exchange_per_day','outside_air_heat_capacity_kj_per_kg_c',
                   'outside_air_density_kg_per_m3','outside_air_volume_m3','intrusion_heat_transfer_coeff_w_per_m2_c']
    if any(th[k]<0 for k in nonnegative): raise ValueError('Negative thermal geometry/coefficient')
    hour = cfg['demo']['snapshot_hour'] if hour is None else hour
    if not isinstance(hour,int) or not 0 <= hour < 24: raise ValueError('hour must be in 0..23')
    with Path(profiles_path).open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    profiles=[]
    for t,r in enumerate(rows):
        if int(r['hour'])!=t: raise ValueError('Profiles must be ordered and contiguous')
        p={k:float(r[k]) for k in ['price_per_kwh','outdoor_temperature_c','reserve_energy_kwh']}
        finite(p)
        floor=reserve_floor(p['reserve_energy_kwh'],u)
        if floor > u['soc_max']: raise ValueError('Infeasible external reserve: required SOC exceeds physical maximum')
        profiles.append(p)
    if len(profiles)!=24: raise ValueError('Exactly 24 profile rows required')
    if u['terminal_mode']=='cyclic' and reserve_floor(profiles[-1]['reserve_energy_kwh'],u)>u['terminal_soc_target']:
        raise ValueError('Terminal reserve incompatible with cyclic SOC target')
    with Path(jobs_path).open(encoding='utf-8',newline='') as f:
        jobs=[Job(r['Job_ID'],int(r['Arrival_Time']),int(r['Duration']),int(r['Deadline']),float(r['CPU_Util']),float(r['Mem_Util'])) for r in csv.DictReader(f)]
    if len({j.Job_ID for j in jobs})!=len(jobs): raise ValueError('Duplicate job IDs')
    for j in jobs:
        if not (0<=j.Arrival_Time<24 and 1<=j.Duration and j.Arrival_Time+j.Duration<=j.Deadline<=24):
            raise ValueError('Invalid task timing')
        if not all(math.isfinite(x) and 0<x<=100 and abs(x*100-round(x*100))<1e-7 for x in [j.CPU_Util,j.Mem_Util]):
            raise ValueError('Task resources must be positive percentages with at most two decimals')
    # Deliberately constructed snapshot, not a replay of earlier daily decisions.
    return cfg,profiles,[j for j in jobs if j.Arrival_Time==hour],hour


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/demo.json')
    p.add_argument('--profiles',type=Path,default=ROOT/'data/synthetic_profiles.csv')
    p.add_argument('--jobs',type=Path,default=ROOT/'data/synthetic_jobs.csv')
    p.add_argument('--hour',type=int)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/result.json')
    args=p.parse_args()
    cfg,profiles,jobs,hour=load_inputs(args.config,args.profiles,args.jobs,args.hour)
    problem=SingleSolve(cfg,profiles,jobs,hour,cfg['demo']['snapshot_soc'],cfg['demo']['previous_inlet_temperature_c'])
    result=problem.solve()
    result['provenance']='synthetic_demonstration_not_paper_results'
    result['snapshot']={'hour':hour,'queued_jobs':len(jobs),'running_jobs':0,
                        'soc':cfg['demo']['snapshot_soc'],'historical_replay':False}
    result['environment']={'python':platform.python_version(),'pyscipopt':pyscipopt.__version__,
        'scip':'.'.join(str(x) for x in [problem.model.getMajorVersion(),problem.model.getMinorVersion(),problem.model.getTechVersion()])}
    result['solver_settings']=cfg['solver']
    if result['feasible_incumbent']:
        result['validation']=validate_result(problem,result)
    # Some solvers use infinity when no meaningful relative gap is available.
    if 'gap' in result and not math.isfinite(result['gap']): result['gap']=None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['hours','schedule']},indent=2))
    if not result['feasible_incumbent']: raise SystemExit(2)


if __name__=='__main__':
    main()
