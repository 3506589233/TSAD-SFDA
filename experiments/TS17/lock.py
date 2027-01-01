from prepare import *
import subprocess
assert read('source/local_validation.json')['all_passed']
assert len(groups)==21
p=read('../TS15/plan.json')['groups']
code=['prepare.py','adapt.py','job.py','run5.py','engine.py','protocol.py','base9.py','align/bank.py','recover/ops.py','recovery.py','lock.py','precheck.py','source/model.py','source/protocol.py','source/train.py','source/tcn_no_norm.py','source/config.json','source/prepare_local.py']+[f.as_posix() for f in sorted(Path('selectors').glob('*.py'))]
data=['targets.json','eligibility.json','history.json','reuse.json']+[f.as_posix() for d in ['bundle','source/cloud_data'] for f in sorted(Path(d).rglob('*')) if f.is_file() and '__pycache__' not in str(f)]
assert sha('recovery.py')=='de848f5206e58a7d133b79ca21105408c9dc0df34a69b81bb5145c97770ebb04'
plan=dict(version='TS17.1',parent=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),configs={'NH':p['U_Fill_P10'],'B10':p['U_Fill_B10'],'A0':dict(steps=500,batch=128,module='recovery.recover')},matrix=matrix,units=units,eligibility=read('eligibility.json'),seeds=seeds,groups=groups,alignment='fixed MMD, Adam 1e-5, 200 x 128; frozen head, no entropy',old='TS16 except B10_G60, same TS15 B10 ref. First task Frozen and B10_D60 MAE <0.0005.',primary='AP; paired signs vs m1 six. Strong reversal requires opposite all 3 seeds and all leave-one-out, abs differences >=.005 both sides; smaller sign flips descriptive.',code={f:sha(f) for f in code},inputs={f:sha(f) for f in data},parents={f:sha(f) for f in ['../TS1/config.json','../TS9/selection/select9.py','../TS15/plan.json','../TS16/prepare.py','../TS16/seal.json','../TS15/blind_seal.json']})
write('plan.json',plan)
with zipfile.ZipFile('input.zip','w',8,compresslevel=1) as z:
 for f in [*code,*data,'plan.json']:z.write(f)
 with zipfile.ZipFile('old0.zip') as old:
  for f in old.namelist():z.writestr(f,old.read(f))
print(sha('plan.json'),Path('input.zip').stat().st_size)
