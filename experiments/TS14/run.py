"""Single paired replay on an unpacked TS14 tree."""
from design import *
import argparse
if __name__=='__main__':
 p=check()
 parser=argparse.ArgumentParser()
 parser.add_argument('key',choices=keys)
 parser.add_argument('--group',choices=list(p['groups']),default=read('default.json')['group'])
 args=parser.parse_args()
 for path,h in read('inputs.json').items():assert sha(path)==h,path
 from engine import Context
 v=p['groups'][args.group]
 dest=Path('replay')/args.key/args.group
 dest.mkdir(exist_ok=False,parents=True)
 Context(args.key).run(args.group,v['cfg']|dict(snapshot=v['snapshot']),dest)
