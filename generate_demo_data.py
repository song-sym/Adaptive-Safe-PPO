"""Generate artificial inputs only; this is not a forecasting method."""
import csv
import json
import math
import random
from pathlib import Path
from dc_demo.workload import RandomJobGenerator, write_jobs_csv

ROOT = Path(__file__).resolve().parent


def generate(output=ROOT / 'data'):
    cfg = json.loads((ROOT / 'configs/demo.json').read_text(encoding='utf-8'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed = cfg['demo']['seed']
    rng = random.Random(seed)
    # Independently prescribed reserve inputs; no demand-to-reserve calculation.
    with (output / 'synthetic_profiles.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['hour', 'price_per_kwh', 'outdoor_temperature_c',
                         'reserve_energy_kwh', 'provenance'])
        for t in range(24):
            price = 0.12 + 0.07 * math.exp(-((t-18)/3)**2) + rng.uniform(-0.008, 0.008)
            temp = 25 + 5 * math.sin((t-8)*math.pi/12) + rng.uniform(-0.4, 0.4)
            reserve = rng.uniform(0.8, 1.2)
            writer.writerow([t, round(price, 6), round(temp, 4), round(reserve, 6), 'synthetic_demo'])
    jobs = RandomJobGenerator(seed=seed, **cfg['workload']).generate_day(date='synthetic')
    write_jobs_csv(jobs, output / 'synthetic_jobs.csv')
    metadata = {'provenance':'synthetic_demo', 'seed':seed, 'jobs':len(jobs),
                'note':'Artificial exogenous inputs and a new workload draw. No actual research profiles or predictions.'}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return metadata


if __name__ == '__main__':
    print(json.dumps(generate(), indent=2))
