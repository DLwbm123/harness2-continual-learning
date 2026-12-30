"""Classify exceptions in the frozen-seed diagnostic. No raw commands are returned."""
from pathlib import Path
import json
from collections import Counter
from transitions import status
def errors(root):
 def read(p):return json.loads((root/p).read_text())
 cases=read('cases.json')
 arms={}
 for arm in ('n4','P'):
  ch=read('output/notes'+arm+'.json')['item']['choices']
  rec={}
  for kind in ('first_no','second_no','first_yes','second_yes','free'):
   sel=[z for x,vs in zip(cases,ch,strict=True) if status(x)[0]==kind for z in vs]
   rec[kind]=dict(n=len(sel),initial=dict(Counter(z['first'] for z in sel if z['first'])),
          retry=dict(Counter(z['second'] for z in sel if z['second'])),
          failed=dict(Counter(z['first'] for z in sel if not z['a'])))
  arms[arm]=rec
 return arms

if __name__=='__main__':print(json.dumps(errors(Path('.'))))
