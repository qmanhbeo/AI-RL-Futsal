import json,torch
from pathlib import Path
from futsal_sim.env import GameConfig; from futsal_sim.evaluate import *; from futsal_sim.ppo import load_policy
torch.set_num_threads(1)
R=Path('/tmp/runs/exp02'); a=R/'nets1/stage3/opponents'; b=R/'eval/nets3_100min'
info=lambda p:torch.load(p,weights_only=False)
def last(r): return sorted((r/'team0').glob('*.pt'))[-1].name
ea,eb=last(a),last(b); mb=info(b/'team0'/eb)['matches']; 
# shared-network snapshot with about the same number of training matches in stage 3
print('shared',ea,round(info(a/'team0'/ea)['train_seconds']/60),info(a/'team0'/ea)['matches'],'| separate',eb,round(info(b/'team0'/eb)['train_seconds']/60),mb)
eq=min((p.name for p in (a/'team0').glob('*.pt')),key=lambda n:abs(info(a/'team0'/n)['matches']-mb)); print('equal-experience shared snapshot',eq,info(a/'team0'/eq)['matches'])
out=[]
def play(la,pa,lb,pb):
    e,s,_=play_matches([load_policy(pa),load_policy(pb)],range(80000,80100),GameConfig()); r=summarise(e,s); out.append(dict(home=la,away=lb,**r)); return r['wins'],r['draws']
for label,ep in(('equal time',ea),('equal matches',eq)):
    w=[0,0,0]
    for i in(0,1):
        for j in(0,1):
            x,d=play(f'sep{i}',b/f'team{i}'/eb,f'sh{j}',a/f'team{j}'/ep); w[0]+=x[0];w[1]+=d;w[2]+=x[1]
            x,d=play(f'sh{j}',a/f'team{j}'/ep,f'sep{i}',b/f'team{i}'/eb); w[0]+=x[1];w[1]+=d;w[2]+=x[0]
    print(label,'separate W-D-L v shared',w)
D=Path('/home/claude/exp01-data')
for n,r,e in(('shared',a,ea),('separate',b,eb)):
    w=[0,0,0]
    for i in(0,1):
        for s,t,ep in((7,0,540),(7,1,540),(11,0,560),(11,1,560)):
            x,d=play(n+str(i),r/f'team{i}'/e,'old',D/f'seed{s}/stage3/opponents/team{t}/episode_{ep:06d}.pt'); w[0]+=x[0];w[1]+=d;w[2]+=x[1]
    print(n,'v the four video teams W-D-L',w)
json.dump(out,open(R/'eval/arms.json','w'))
