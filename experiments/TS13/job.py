"""TS13 v1, blind phase. Start with python job.py lock before probe or fit."""
from protocol import *
import subprocess as sp,os,math
root=Path('results')
def jobs(st):
 return [(k,g) for k in keys for g in groups_for(st,int(k.split('seed')[1]))]
def lock():
 sources='base9.py engine.py protocol.py recover/ops.py align/bank.py probe.py job.py inputs.json history_hashes.json coverage.json prepare.py'.split()
 plan=dict(version='TS13.1',code={f:sha(f) for f in sources},configs=V,finalists=finalists,core=core,
   order=list(stages),budget={st:jobs(st) for st in stages},
   sampling='TS5 starts and masks, TS9 paired U/D indices frozen. Independent PCG64 streams per seed. Epoch snapshots share one trajectory.',
   evaluation='All planned groups. No exclusions. Fixed 200 updates. Primary six-machine mean of within-machine mean AP. Labels after final decision and file seal only.',
   stopping='Three rounds. No label-driven additions. Technical failures resume missing runs. Abort on invalid scores or incomplete evidence.',
   rules=['Screen 42 across all machines. Diagnose saturation, gradient ratio, coverage; always include matched negative controls.',
      'Combine: test N with padded views and shuffle, independently transfer LSTM; calibrate N x0.1, short budgets and extracted official pair, even if screen is null.',
      'Confirm including reverse changes and locked D60. Only Combo can challenge UU. At least five main machines with higher coverage, no larger MAE, trace >= HH and >= 0.25 raw (seed means), no machine with trace < 0.1 raw, else retain UU. Independent-domain validation mandatory before replacement.'])
 write('plan.json',plan)
 print({s:len(jobs(s)) for s in stages})
def check():
 p=read('plan.json')
 assert p['configs']==V
 for f,h in p['code'].items():assert sha(f)==h,f
 for st in stages:assert [list(q) for q in jobs(st)]==p['budget'][st]
def done(k,g):
 return all((root/k/(g+'.'+ext)).is_file() for ext in ('json','pt','npz'))
def lane(st,i,n):
 from engine import Context,device,torch
 assert device=='cuda'
 ctx=None
 work=[(k,g) for k,g in jobs(st) if g not in ('Epoch1','Epoch3')]
 # Distribute expensive 40-epoch runs evenly. Each lane has one active model.
 work.sort(key=lambda pair:0 if V[pair[1]].get('extract') else 1)
 for k,g in work[i::n]:
  if done(k,g) and (g!='Epoch6' or all(done(k,'Epoch'+e) for e in '13')):continue
  if ctx is None or k!=ctx.key:
   del ctx
   torch.cuda.empty_cache()
   ctx=Context(k)
  out=root/k;out.mkdir(parents=True,exist_ok=True)
  ctx.run(g,V[g],out)
def validate(st):
 for k,g in jobs(st):
  assert done(k,g),(k,g)
  r=read(root/k/(g+'.json'));c=V[g]
  n=r['bank']['slots'];e=c.get('epochs',40 if c.get('extract') else 0)
  assert r['group']==g and r['align_steps']==200
  assert r['visits']==(n*e if e else c['steps']*c['batch'])
  assert r['recovery_steps']==(math.ceil(n/c['batch'])*(21 if e==40 else e) if e else c['steps'])
  assert r['bank']['write_steps']==(math.ceil(n/c['batch'])*e if e else c['steps'])
  with np.load(root/k/(g+'.npz')) as a:
   assert set(a.files)==({g,g+'_D'} if c['d60'] else {g})
   for v in a.values():assert v.shape==(n,) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
def decide(st):
 validate(st)
 def av(m,g,field):
  seeds_now=seeds if st=='confirm' else [42]
  return np.mean([read(root/m/('seed'+str(s))/(g+'.json'))[field] for s in seeds_now],axis=0)
 main=[m for m in machines if m!='machine-1-7']
 trace={}
 for m in main:
  def rate(g):return av(m,g,'trace')/av(m,g,'raw_trace')
  h=av(m,'HH','grad0');a=av(m,'NN','grad0')
  x=dict(coverage=av(m,'HH','coverage'),trace_ratio=rate('HH'),mae=av(m,'HH','mae'),N_H_gradient_ratio=a[0]/max(1e-20,h[0]),N_marginal_cosine=a[-1])
  if st!='screen':
   x.update(combo_trace_ratio=rate('Combo'),combo_mae=av(m,'Combo','mae'),combo_coverage=av(m,'Combo','coverage'))
   x['pass']=bool(x['combo_coverage']>x['coverage'] and x['combo_mae']<=x['mae'] and rate('Combo')>=max(rate('HH'),.25))
  trace[m]=x
 proposal=None
 if st=='confirm':
  proposal='Combo pending independent replication' if sum(t['pass'] for t in trace.values())>=5 and min(t['combo_trace_ratio'] for t in trace.values())>=.1 else 'retain TS9 UU'
 alerts={f:sum(int(fn(t)) for t in trace.values()) for f,fn in [('coverage_lt_95',lambda t:t['coverage']<.95),('trace_lt_25',lambda t:t['trace_ratio']<.25),('gradient_ratio_gt_3',lambda t:t['N_H_gradient_ratio']>3),('conflict',lambda t:t['N_marginal_cosine']<0)]}
 write(st+'.json',dict(time=time.time(),count=len(jobs(st)),signals=trace,alerts=alerts,proposal=proposal))
 print(st,alerts,proposal,flush=True)
def seal():
 for st in stages:validate(st)
 files=[Path(f+'.json') for f in [*stages,'plan','probe']]+sorted(f for f in root.rglob('*') if f.is_file())
 rows={p.as_posix():sha(p) for p in files}
 write('seal.json',dict(files=rows,time=time.time()))
 with zipfile.ZipFile('results.zip','w',8,compresslevel=1) as z:
  for f in [*rows,'seal.json']:z.write(f)
 print('sealed',len(rows),sha('results.zip'),flush=True)
def dispatch(n):
 assert Path('probe.ok').read_text().strip()==sha('probe.json')
 for st in stages:
  if Path(st+'.json').is_file():validate(st);continue
  ps=[sp.Popen([sys.executable,'-u','job.py','lane',st,str(i),str(n)],stdout=open(st+str(i)+'.log','a'),stderr=sp.STDOUT) for i in range(n)]
  try:
   while any(p.poll() is None for p in ps):
    assert all(p.poll() in (None,0) for p in ps),'lane error'
    time.sleep(5)
   assert all(p.wait()==0 for p in ps)
  finally:
   for p in ps:
    if p.poll() is None:p.terminate()
  decide(st)
 seal()
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='lock':lock()
 else:
  check()
  if cmd=='lane':lane(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
  elif cmd=='start':dispatch(int(sys.argv[2]))
  elif cmd=='verify':
   for f,h in read('seal.json')['files'].items():assert sha(f)==h,f
   for st in stages:validate(st)
   print('verified',sha('seal.json'))
  else:raise ValueError(cmd)
