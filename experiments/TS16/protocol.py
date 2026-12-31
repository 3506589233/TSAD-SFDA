"""TS13 v1. Each variant overrides the exact same base protocol."""
from base9 import *
base=dict(ab='HH',late=False,marginal=False,mixed=False,kind='conv',rewrite=False,
          view='crop',segments=10,removed=3,sharing='window',init='prefill',order='write',
          valid_only=False,anchor='H',basis='pool',fraction=.1,positive=False,weighted=False,temp=.1,
          scale=1.,schedule=False,steps=500,batch=128,shuffle=False,lr=.001,wd=0.,
          timing='fixed',align='MMD',feedback=False,entropy=0.,d60=False)
official=dict(kind='lstm',rewrite=True,view='official',segments=8,removed=1,sharing='channel',
              init='empty',order='read',basis='batch',fraction=.3,positive=True,weighted=True,
              temp=.01,schedule=True,scale=1.5,marginal=True,lr=.0005,wd=.0001,batch=32,shuffle=True)
V={}
def add(name,**kw):V[name]=base|kw
for loss in ['HH','NH','HN','NN','CH']:
 add(loss,ab=loss)
add('Late',ab='NN',late=True)
for g in ['HH','NN']:
 add(g+'Gent',ab=g,marginal=True)
 add(g+'Pad',ab=g,view='pad')
 add(g+'Local',ab=g,view='official')
add('Mixed',view='official',mixed=True)
add('Zero25',view='zero25',segments=8,removed=1)
add('Crop25',view='crop25',segments=8,removed=1)
add('SameZero',view='maskzero',segments=8,removed=1)
# Fixed local masks independent of recovery input masks, shared across variants.
for name,s,r,share in [('ten',10,3,'window'),('low',10,1,'window'),('eight',8,1,'window'),
                       ('rate',100,30,'window'),('exact8',8,1,'matched'),('shared',10,3,'batch'),
                       ('perchan',10,3,'independent'),('chan',10,3,'channel'),('eightChan',8,1,'channel')]:
 for whole in [False,True]:
  add(name+('Full' if whole else 'Fill'),segments=s,removed=r,sharing=share,rewrite=whole,view='neutral')
for whole in [False,True]:
 add('LSTM'+('Full' if whole else 'Fill'),kind='lstm',view='neutral',rewrite=whole)
 add('NoMask'+('Full' if whole else 'Fill'),no_mask=True,view='neutral',rewrite=whole)
add('EightLocal',segments=8,removed=1,view='official')
add('EightSame',segments=8,removed=1,view='same')
add('EightChannelLocal',segments=8,removed=1,view='official',sharing='channel')
for g,kw in dict(Read=dict(order='read'),Empty=dict(init='empty',order='read'),
                 Valid=dict(init='empty',order='read',valid_only=True),Normal=dict(anchor='N'),
                 BatchK=dict(basis='batch'),SmallK=dict(basis='batch',fraction=.3),
                 Den=dict(positive=True),Weight=dict(weighted=True),Cold=dict(temp=.01),
                 Ramp=dict(schedule=True),BankO=dict(init='empty',order='read',basis='batch',fraction=.3,
                 positive=True,weighted=True,temp=.01,schedule=True)).items():add(g,**kw)
for n in [1,3,6]:add('Epoch'+str(n),shuffle=True,epochs=n)
add('Shuffle',shuffle=True)
for g in ['online','warm','joint']:
 add(g,timing=g)
 if g!='online':add(g+'Grad',timing=g,feedback=True)
 add(g+'Short',timing=g,steps=250)
add('Short',steps=250)
add('Refresh',timing='refresh')
add('Coral',align='CORAL')
add('TargetEnt',entropy=.1)
add('SmallBatch',batch=32)
add('Official500',**official,mixed=True)
add('Fixed500',**official)
# Preserve the complete 40-epoch mask and bank path, freezing all weights
# during CORAL-only epochs in the extracted historical recovery replay.
add('Official',**official,mixed=True,extract=True)
add('Corrected',**official,extract=True)
add('Scale',ab='NN',scale=.1)
add('Combo',ab='NN',view='pad',shuffle=True)
add('NoN',view='pad',shuffle=True)
add('NoPad',ab='NN',shuffle=True)
# NoShuffle is NNPad
add('Alt',ab='NN',kind='lstm',view='official',segments=8,removed=1,sharing='channel')
core='HH NH HN NN Late CH Official Corrected Combo NoN NoPad NNPad Alt'.split()
finalists='HH NN Combo Alt Corrected'.split()
for g in finalists:V[g]['d60']=True
stages=dict(screen=[g for g in V if g not in ['Official','Corrected','Combo','NoPad','NoN','Alt','Scale','onlineShort','warmShort','jointShort','Short']],
            combine=['Scale','Combo','Alt','Short','onlineShort','warmShort','jointShort','Official','Corrected'],
            confirm=['NoN','NoPad'])
def groups_for(stage,s):
 if stage=='confirm':return stages[stage] if s==42 else core
 return stages[stage] if s==42 else []
def initseed(s):return int.from_bytes(hashlib.sha256(('ts5-v2-recovery-init-v1|'+str(s)).encode()).digest()[:8],'little')&((1<<63)-1)
def rng(tag,s):return np.random.default_rng(np.random.SeedSequence(np.frombuffer(hashlib.sha256((tag+'|'+str(s)).encode()).digest(),'<u4')))
if __name__=='__main__':print(len(V),list(map(len,stages.values())))
