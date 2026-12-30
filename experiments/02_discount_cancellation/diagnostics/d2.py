import csv, numpy as np, math
rows=[r for r in csv.DictReader(open("experiments/01_dynamic_discounting/results/duel/games.csv"))]
for r in rows: r["score"]=float(r["score"]); r["moves"]=int(r["moves"])
sf=[r for r in rows if r["opponent"].isdigit()]
H=lambda e: 40+360*min(max((e-800)/1600,0),1)
dyn=[r for r in sf if r["bot"]=="dynamic"]
for lv in ("1400","1600","1800"):
    e=np.array([float(r["elo_hat"]) for r in dyn if r["opponent"]==lv])
    print("level",lv,len(e),"elo_hat mean %.0f sd %.0f"%(e.mean(),e.std()),"H0 mean %.0f sd %.1f"%(np.mean([H(x) for x in e]),np.std([H(x) for x in e])))
a=np.array([float(r["elo_hat"]) for r in dyn if r["opponent"]=="1400"]); b=np.array([float(r["elo_hat"]) for r in dyn if r["opponent"]=="1800"])
print("AUC 1800 vs 1400 (end-of-game estimate)", np.mean(b[:,None]>a[None,:])+0.5*np.mean(b[:,None]==a[None,:]))
print("\nP(win within N moves), all Stockfish games (unconditional, draws/losses never count)")
for bot in ("short","medium","long","ply_only","dynamic"):
    g=[r for r in sf if r["bot"]==bot]; n=len(g)
    s=np.mean([r["score"] for r in g]); d=np.mean([r["score"]==.5 for r in g])
    print(bot,n,"score %.3f draw %.3f"%(s,d), {N: round(float(np.mean([r["score"]==1 and r["moves"]<=N for r in g])),3) for N in (20,30,40,50,75,150)},
          "len win/draw/loss", [round(float(np.mean([r["moves"] for r in g if r["score"]==x]))) for x in (1,.5,0)])
by={(r["bot"],r["opponent"],r["game"]):r for r in sf}
print("\npaired dynamic - baseline, restricted mean 'moves until win, capped at 100' (lower is better)")
rng=np.random.default_rng(0)
for bot in ("short","medium","long","ply_only"):
    pairs=[(r,by.get((bot,r["opponent"],r["game"]))) for r in dyn]
    pairs=[p for p in pairs if p[1]]
    T=lambda r: min(r["moves"],100) if r["score"]==1 else 100
    d=np.array([T(x)-T(y) for x,y in pairs],float); m=d[rng.integers(0,len(d),(4000,len(d)))].mean(1)
    sd=np.array([x["score"]-y["score"] for x,y in pairs]).std()
    same=np.mean([x["score"]==y["score"] and x["moves"]==y["moves"] for x,y in pairs])
    print(bot,len(d),"%.1f [%.1f, %.1f]"%(d.mean(),np.percentile(m,2.5),np.percentile(m,97.5)),
          "identical-result pairs %.2f"%same,"score sd %.2f, pairs needed for 80%% power at 3 pts: %d"%(sd, math.ceil((2.8*sd/0.03)**2)))
