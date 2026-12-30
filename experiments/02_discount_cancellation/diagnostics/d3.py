"""Blunder hazard by rating, from the games that already carry engine evaluations (no engine run)."""
import re, numpy as np
rows=[]; games=0
with open("data/lichess_db_standard_rated_2013-01.pgn",encoding="utf-8") as f:
    head=[]; 
    for line in f:
        if line.startswith("["): head.append(line); continue
        if not line.strip(): continue
        if "%eval" not in line: head=[]; continue
        h=dict(re.findall(r'\[(\w+) "(.*)"\]',"".join(head))); head=[]
        if not (h.get("WhiteElo","").isdigit() and h.get("BlackElo","").isdigit()) or "Bullet" in h.get("Event",""): continue
        ev=re.findall(r'\[%eval ([^\]]+)\]',line)
        def wp(s):
            if s.startswith("#"): return 0.0 if s[1]=="-" else 1.0
            return 1/(1+10**(-max(min(float(s),40),-40)/4))
        v=[wp(s) for s in ev]; games+=1
        for i in range(1,len(v)):            # v[i] is after ply i+1
            white = (i % 2 == 0)
            before,after = (v[i-1],v[i]) if white else (1-v[i-1],1-v[i])
            elo=int(h["WhiteElo" if white else "BlackElo"])
            rows.append((games, white, elo, i+1, before, before-after))
r=np.array(rows,float); g,wh,elo,ply,before,loss=r.T
live=(before>0.2)&(before<0.8)&(ply>8)
print("games",games,"moves",len(r),"contested moves",int(live.sum()))
print("\nP(blunder: loses >=0.2 win chance) on contested moves, by mover Elo and ply")
rng=np.random.default_rng(0)
for lo,hi in ((0,1300),(1300,1500),(1500,1700),(1700,1900),(1900,3000)):
    m=live&(elo>=lo)&(elo<hi); b=(loss>=0.2)[m]
    ids=g[m]; u=np.unique(ids); k=np.array([b[ids==x].sum() for x in u]); n=np.array([(ids==x).sum() for x in u])
    idx=rng.integers(0,len(u),(1000,len(u))); boot=k[idx].sum(1)/n[idx].sum(1)
    cells=[]
    for a,c in ((9,30),(30,50),(50,70),(70,1000)):
        s=m&(ply>=a)&(ply<c); cells.append("%.3f(%d)"%((loss>=0.2)[s].mean(),s.sum()))
    print(f"{lo}-{hi}: all {b.mean():.3f} [{np.percentile(boot,2.5):.3f},{np.percentile(boot,97.5):.3f}]  by ply 9-29/30-49/50-69/70+:",cells)
# heterogeneity: variance of per-player-game counts against what one shared rate per (elo band, ply bin) predicts
band=np.digitize(elo,[1300,1500,1700,1900]); pbin=np.digitize(ply,[30,50,70])
p=np.zeros(len(r))
for a in range(5):
    for c in range(4):
        s=live&(band==a)&(pbin==c)
        if s.any(): p[s]=(loss[s]>=0.2).mean()
key=(g*2+wh)[live]; b=(loss>=0.2)[live].astype(float); pp=p[live]
u,inv=np.unique(key,return_inverse=True)
obs=np.bincount(inv,b); exp=np.bincount(inv,pp); var=np.bincount(inv,pp*(1-pp)); n=np.bincount(inv)
s=n>=8
print("\nover-dispersion of blunder counts across player-games (1.0 = Elo and ply explain it all): %.2f on %d player-games"%(((obs[s]-exp[s])**2).sum()/var[s].sum(), s.sum()))
