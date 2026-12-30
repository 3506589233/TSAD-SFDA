"""Replay one named TS13 configuration on a prepared tree, outside sealed results."""
import argparse
from job import V,check,keys,Path,read,sha,write
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('group',choices=list(V))
 p.add_argument('key',choices=keys)
 p.add_argument('--out',type=Path,default=Path('replay'))
 args=p.parse_args()
 check()
 for path,digest in read('inputs.json').items():
  assert sha(path)==digest,path
 output=(args.out/args.key/args.group).resolve()
 if Path('results').resolve() in output.parents:raise ValueError('Reserved for sealed results')
 output.mkdir(parents=True,exist_ok=False)
 from engine import Context
 c=V[args.group]
 write(output/'config.json',c)
 Context(args.key).run(args.group,c,output)
if __name__=='__main__':main()
