import glob,re,sys
L=open(sys.argv[1],errors="replace").read()
t=re.findall(r"(2[123]:\d\d:\d\d)\.\d+ actor_cell00000_rank00000\] timer.py:(?:33|44) - Timer train (start|end)",L)
wins=list(zip([a for a,b in t if b=="start"],[a for a,b in t if b=="end"]))
for f in sorted(glob.glob("logs/autotune-635357-*.tsv")):
    rows=[l.split() for l in open(f)]
    def at(x):
        best=rows[0]
        for r in rows:
            if r[0]<=x: best=r
        return best
    print(f[-7:-4]," ".join(f"s{i}:{int(at(b)[1])-int(at(a)[1])}/{float(at(b)[2])-float(at(a)[2]):.0f}s" for i,(a,b) in enumerate(wins)))
