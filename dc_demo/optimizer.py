"""One known-task scheduling solve. No policy, training or rolling controller."""
import math
from pyscipopt import Model, exp, log, quicksum
from .server_power import ServerPowerModel
from .thermal_model import ThermalModel
from .ups import reserve_floor, terminal_bounds


class SingleSolve:
    def __init__(self, cfg, profiles, jobs, hour, soc, previous_temperature):
        self.cfg, self.profiles, self.hour = cfg, profiles, hour
        self.initial_soc, self.previous_temperature = soc, previous_temperature
        self.jobs = sorted(jobs, key=lambda j: (j.Deadline, j.latest_start_time, j.Arrival_Time, j.Job_ID))
        self.sm = sm = ServerPowerModel(**cfg['server_power'])
        self.th = th = ThermalModel(**cfg['thermal'])
        self.model = m = Model('public_single_schedule')
        m.hideOutput()
        settings = cfg['solver']
        m.setRealParam('limits/time', settings['time_limit_seconds'])
        m.setRealParam('numerics/feastol', settings['feasibility_tolerance'])
        m.setIntParam('randomization/randomseedshift', settings['random_seed_shift'])
        u = cfg['ups']
        n = cfg['simulation']['server_count']
        end = cfg['simulation']['horizon']
        dt = cfg['simulation']['time_step_hours']
        self.hours = list(range(hour, end))
        self.x, self.miss, self.block, self.v = {}, {}, {}, {}
        for k, j in enumerate(self.jobs):
            self.miss[k] = m.addVar(vtype='B', name=f'miss_{k}')
            for t in range(hour, j.latest_start_time+1):
                for s in range(n):
                    self.x[k, s, t] = m.addVar(vtype='B', name=f'x_{k}_{s}_{t}')
            m.addCons(quicksum(v for (kk, s, t), v in self.x.items() if kk == k) + self.miss[k] == 1)

        def occupancy(s, t, attr, before=None):
            return quicksum(getattr(self.jobs[k], attr)*v for (k, ss, tau), v in self.x.items()
                            if ss == s and tau <= t < tau+self.jobs[k].Duration
                            and (before is None or tau < t or k < before))

        # Preserve the implementation's forced-service rule at latest start.
        # A task may be missed only if each server lacks CPU or memory capacity.
        for k, j in enumerate(self.jobs):
            t = j.latest_start_time
            for s in range(n):
                bc = m.addVar(vtype='B', name=f'blocked_cpu_{k}_{s}')
                bm = m.addVar(vtype='B', name=f'blocked_mem_{k}_{s}')
                self.block[k,s] = bc,bm
                m.addCons(bc+bm == self.miss[k])
                for attr,cap,b in [('CPU_Util',cfg['server_capacity']['cpu'],bc),
                                   ('Mem_Util',cfg['server_capacity']['memory'],bm)]:
                    m.addCons(100*(occupancy(s,t,attr,before=k)+getattr(j,attr))
                              >= 100*cap+1-(100*cap+1)*(1-b))

        # Conservative analytical bounds, independent of reserve generation.
        fbound = abs(sm.gamma0)+100*abs(sm.gamma1)+abs(sm.gamma2)*max(abs(math.log(sm.cpu_log_floor)),math.log(100))
        raw_bound = (abs(sm.beta0)+100*abs(sm.beta1)+10000*abs(sm.beta2)
                     +100*fbound+10000*abs(sm.beta4)+sm._temperature_scale_w())
        ps_max = n*raw_bound/1000
        self.heat_coeff = sum(th.heat_exchange_kw(th.tin_min_c,th.tin_min_c-1))
        self.mass = th.dc_air_heat_capacity_kj_per_kg_c*th.dc_air_density_kg_per_m3*th.dc_air_volume_m3/(3600*dt)
        # Positive COP lower bound is validated on this configuration's interval.
        cop_candidates = [th.cop(th.tin_min_c), th.cop(th.tin_max_c)]
        if th.cop_k1 > 0:
            vertex = -th.cop_k2/(2*th.cop_k1)
            if th.tin_min_c <= vertex <= th.tin_max_c:
                cop_candidates.append(th.cop(vertex))
        max_delta = max(abs(t-p['outdoor_temperature_c']) for p in profiles for t in [th.tin_min_c,th.tin_max_c])
        q_bound = ps_max+abs(self.heat_coeff)*max_delta+self.mass*(th.tin_max_c-th.tin_min_c)
        dc_bound = ps_max+q_bound/min(cop_candidates)
        self.idle_kw = sm.total_power_kw([0.]*n,[0.]*n,sm.tin_min_c)
        for t in self.hours:
            v = self.v[t] = {}
            def var(name, lo=0., hi=None, binary=False):
                v[name] = m.addVar(name=f'{name}_{t}',lb=lo,ub=hi,vtype='B' if binary else 'C')
                return v[name]
            tin = var('tin',th.tin_min_c,th.tin_max_c)
            soc_t = var('soc',u['soc_min'],u['soc_max'])
            ch = var('ch',0,u['p_charge_max_kw'])
            dis = var('dis',0,u['p_discharge_max_kw'])
            mode = var('mode',binary=True)
            m.addCons(ch <= u['p_charge_max_kw']*mode)
            m.addCons(dis <= u['p_discharge_max_kw']*(1-mode))
            for s in range(n):
                cpu = var(f'cpu{s}',0,cfg['server_capacity']['cpu'])
                mem = var(f'mem{s}',0,cfg['server_capacity']['memory'])
                m.addCons(cpu == occupancy(s,t,'CPU_Util'))
                m.addCons(mem == occupancy(s,t,'Mem_Util'))
                floor = var(f'floor{s}',sm.cpu_log_floor,100)
                m.addCons(floor == (cpu+sm.cpu_log_floor+abs(cpu-sm.cpu_log_floor))/2)
                core = var(f'core{s}',sm.tin_min_c,sm.tin_max_c+sm.core_temp_a1)
                ref = var(f'ref{s}',sm.tin_ref_c,sm.tin_ref_c+sm.core_temp_a1)
                rise = sm.core_temp_a1*(1-exp(-sm.core_temp_a2*cpu/100))
                m.addCons(core == tin+rise)
                m.addCons(ref == sm.tin_ref_c+rise)
                raw = var(f'raw{s}',-raw_bound,raw_bound)
                base = sm.beta0+sm.beta1*cpu+sm.beta2*cpu**2+(sm.gamma0+sm.gamma1*cpu+sm.gamma2*log(floor))*mem+sm.beta4*mem**2
                delta = sm._temperature_scale_w()*(sm.temp_weight_idle+(1-sm.temp_weight_idle)*cpu/100)*(exp(-sm.leakage_c5/core)-exp(-sm.leakage_c5/ref))
                m.addCons(raw == base+delta)
                power = var(f'power{s}',0,raw_bound)
                m.addCons(power == (raw+abs(raw))/2)
            ps = var('ps',0,ps_max)
            pc = var('pc',0,dc_bound)
            pd = var('pd',0,dc_bound)
            grid = var('grid',0,dc_bound+u['p_charge_max_kw'])
            m.addCons(ps == quicksum(v[f'power{s}'] for s in range(n))/1000)
            prev_tin = previous_temperature if t == hour else self.v[t-1]['tin']
            qraw = var('qraw',-q_bound,q_bound)
            q = var('q',0,q_bound)
            m.addCons(qraw == ps-self.heat_coeff*(tin-profiles[t]['outdoor_temperature_c'])-self.mass*(tin-prev_tin))
            m.addCons(q == (qraw+abs(qraw))/2)
            m.addCons(pc*(th.cop_k1*tin**2+th.cop_k2*tin+th.cop_k3) == q)
            m.addCons(pd == ps+pc)
            m.addCons(grid == pd+ch-dis)
            m.addCons(dis <= pd)
            prev_soc = soc if t == hour else self.v[t-1]['soc']
            m.addCons(soc_t == prev_soc+(u['charge_efficiency']*ch-dis/u['discharge_efficiency'])*dt/u['e_max_kwh'])
            m.addCons(soc_t >= reserve_floor(profiles[t]['reserve_energy_kwh'],u))
            lo,hi = terminal_bounds(u,end-t-1,dt,self.idle_kw)
            m.addCons(soc_t >= lo)
            m.addCons(soc_t <= hi)
        obj = cfg['objective']
        gamma = obj['discount_factor']
        self.cost_expr = quicksum(gamma**(t-hour)*obj['cost_weight']/obj['cost_normalizer']
                                  *profiles[t]['price_per_kwh']*self.v[t]['grid']*dt for t in self.hours)
        self.miss_expr = quicksum(gamma**(j.latest_start_time-hour)*obj['deadline_miss_penalty']*self.miss[k]
                                 for k,j in enumerate(self.jobs))
        m.setObjective(self.cost_expr+self.miss_expr,'minimize')

    def solve(self):
        self.model.optimize()
        m = self.model
        summary = {'status':str(m.getStatus()),'solve_seconds':m.getSolvingTime(),
                   'feasible_incumbent':m.getNSols()>0,
                   'proven_optimal':str(m.getStatus())=='optimal'}
        if m.getNSols() == 0:
            return summary
        sol = m.getBestSol()
        summary.update(objective=m.getSolObjVal(sol),gap=m.getGap(),
            schedule=[{'job_id':self.jobs[k].Job_ID,'server':s,'start':t}
                      for (k,s,t),v in self.x.items() if m.getSolVal(sol,v)>0.5],
            missed_jobs=[self.jobs[k].Job_ID for k,v in self.miss.items() if m.getSolVal(sol,v)>0.5],
            hours=[{'hour':t,**{name:m.getSolVal(sol,v) for name,v in vals.items()}} for t,vals in self.v.items()])
        return summary
