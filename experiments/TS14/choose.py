"""Predeclared development decision. No trajectory choice by detection labels."""
import pandas as pd
def choose(df,plan):
 m=['ap','best_f1','macro_f1','auroc']
 x=df[df.machine!='machine-1-7'].pivot(index=['machine','seed'],columns='group',values=m)
 def delta(g,b,d='_D'):
  return x.xs(g+d,axis=1,level=1)-x.xs(b+d,axis=1,level=1)
 def loss(z):
  seed=z.ap.groupby(level=1).mean()
  return (z.ap.mean()<=-.005 and max(seed[1234],seed[2026])<0) or ((seed<0).all() and (z.ap.groupby(level=0).mean()<0).sum()>=4)
 rows=[]
 for g,v in plan['groups'].items():
  c=v['cfg'];parent=v['parent']
  if 'Crop' in g:continue # view controls only
  z=delta(g,'HH');u=delta(g,'HH','')
  refs=['HH']
  if c['ab']!='HH':refs.append(g[:-3])
  if c['temp']==.01 and g!='Cold':refs.append(g.replace('_cold',''))
  ok=not any(loss(delta(g,h)) for h in refs)
  clear_cost=(z[m[1:]].mean()<-.01).any() or u.ap.mean()<-.01 or z.ap.groupby(level=0).mean().min()<-.04
  rep=z.ap.groupby(level=1).mean()
  ok=ok and not clear_cost and min(rep[1234],rep[2026])>=-.003 and (z.ap.groupby(level=0).mean()>=-.003).sum()>=4
  rows.append(dict(group=g,ab=c['ab'],eligible=ok,delta=z.ap.mean(),uu=u.ap.mean(),rep=(rep[1234]+rep[2026])/2))
 a=pd.DataFrame(rows)
 b=a[a.eligible];b=b[b.delta>=b.delta.max()-.003].copy()
 b['order']=b.ab.map(dict(NN=0,NH=1,HH=2))
 return b.sort_values(['order','delta','rep','group'],ascending=[True,False,False,True]).iloc[0].group,a
