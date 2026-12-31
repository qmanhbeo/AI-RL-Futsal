import json,torch,sys
from pathlib import Path
from futsal_sim.env import GameConfig; from futsal_sim.evaluate import *; from futsal_sim.ppo import load_policy
torch.set_num_threads(1); R=Path('/tmp/runs/exp02'); last=lambda r:sorted((r/'team0').glob('*.pt'))[-1].name
arms={'result100':(R/'eval/nets3_100min',),'goals100':(R/'nets3/stage3-goals/opponents',),'result160':(R/'nets3/stage3/opponents',),'shared100':(R/'nets1/stage3/opponents',)}
P={k:[load_policy(r/f'team{t}'/last(r)) for t in(0,1)] for k,(r,) in arms.items()}
D=Path('/home/claude/exp01-data'); P['video']=[load_policy(D/f'seed{s}/stage3/opponents/team{t}/episode_{e:06d}.pt') for s,t,e in((7,0,540),(7,1,540),(11,0,560),(11,1,560))]
def h2h(a,b,n=60):
    w=[0,0,0]
    for x in P[a]:
        for y in P[b]:
            for sw in(0,1):
                e,s,_=play_matches([y,x] if sw else [x,y],range(90000,90000+n),GameConfig()); r=summarise(e,s); w[0]+=r['wins'][sw]; w[1]+=r['draws']; w[2]+=r['wins'][1-sw]
    return w
out={f'{a} v {b}':h2h(a,b) for a,b in(('goals100','result100'),('goals100','shared100'),('result160','result100'),('result160','shared100'),('goals100','video'),('result160','video'))}
for k,v in out.items(): print(k,'W-D-L',v)
json.dump(out,open(R/'eval/final_arms.json','w'))
