"""Write the effective solver settings, including SCIP defaults."""
import json
from pathlib import Path
from pyscipopt import Model

root = Path(__file__).resolve().parent
settings=json.loads((root/'configs/demo.json').read_text(encoding='utf-8'))['solver']
m=Model()
m.setRealParam('limits/time',settings['time_limit_seconds'])
m.setRealParam('numerics/feastol',settings['feasibility_tolerance'])
m.setIntParam('randomization/randomseedshift',settings['random_seed_shift'])
out=root/'outputs'
out.mkdir(exist_ok=True)
(out/'solver_settings.json').write_text(json.dumps(m.getParams(),indent=2)+'\n',encoding='utf-8')
