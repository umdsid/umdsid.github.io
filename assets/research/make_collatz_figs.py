"""Recompute original blog illustrations. Requires NumPy and Matplotlib."""
import math, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
out=Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#25343b","text.color":"#25343b","axes.edgecolor":"#52646b","xtick.color":"#394850","ytick.color":"#394850","svg.fonttype":"path","axes.titleweight":"medium"})
blue="#285b73"; ochre="#b35b31"; gray="#9eabb0"; green="#20756e"
g=math.log(3); h=math.log(2); kappa=g/h
def finish(fig,name):
    fig.canvas.draw()
    # Verify axis titles, tick labels and legends fit inside the figure.
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        texts=[ax.title,ax.xaxis.label,ax.yaxis.label,*[t for t,x in zip(ax.get_xticklabels(),ax.get_xticks()) if ax.get_xlim()[0]<=x<=ax.get_xlim()[1]],*[t for t,y in zip(ax.get_yticklabels(),ax.get_yticks()) if ax.get_ylim()[0]<=y<=ax.get_ylim()[1]]]
        for t in texts:
            if not t.get_visible() or not t.get_text():continue
            bb=t.get_window_extent(renderer)
            assert bb.x0>=-1 and bb.y0>=-1 and bb.x1<=fig.bbox.width+1 and bb.y1<=fig.bbox.height+1,(name,t.get_text(),bb,fig.bbox)
        label_boxes=[t.get_window_extent(renderer) for t in texts if t.get_visible() and t.get_text()]
        assert all(not a.overlaps(b) for i,a in enumerate(label_boxes) for b in label_boxes[i+1:]), name
    fig.savefig(out/name,facecolor="white")
    plt.close(fig)
vals=[7]; a=[]
while vals[-1]!=1:
    n=3*vals[-1]+1; k=0
    while n%2==0:n//=2;k+=1
    vals.append(n);a.append(k)
j=np.arange(len(vals)); heights=j*g-np.r_[0,np.cumsum(a)]*h
assert vals==[7,11,17,13,5,1] and np.where(heights<0)[0][0]==4
fig,ax=plt.subplots(2,1,figsize=(7.3,5.6),sharex=True,layout="constrained")
ax[0].plot(j,vals,"o-",color=blue,lw=2)
ax[0].set(title="A   Odd integer trajectory",ylabel="Odd value",ylim=(0,20))
ax[0].yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
ax[1].axhline(0,lw=1.2,ls="--",color=gray)
ax[1].plot(j,heights,color=blue,lw=2)
ax[1].scatter(j[heights>=0],heights[heights>=0],c=blue,zorder=3)
ax[1].scatter(j[heights<0],heights[heights<0],c=ochre,zorder=3)
ax[1].set(title="B   Logarithm of the multiplier",xlabel="Accelerated step",ylabel="Height",xticks=j)
for x in ax:x.grid(axis="y",alpha=.17)
finish(fig,"collatz_orbit.svg")

rng=np.random.default_rng(20261229)
R=32; num=30000
A=rng.geometric(.5,size=(num,R)); H=np.c_[np.zeros(num),np.arange(1,R+1)*g-h*np.cumsum(A,axis=1)]
failed=(H<0).any(axis=1); surviving=np.where(~failed)[0]; killed=np.where(failed)[0]
assert len(surviving)>=10
fig,ax=plt.subplots(figsize=(7.3,4.3),layout="constrained")
for i,p in enumerate(rng.choice(killed,22,replace=False)):
    t=np.where(H[p]<0)[0][0]
    ax.plot(np.arange(t+1),H[p,:t+1],color=gray,alpha=.55,lw=1,label="Absorbed paths" if i==0 else None)
for i,p in enumerate(rng.choice(surviving,10,replace=False)):
    ax.plot(np.arange(R+1),H[p,:],color=green,alpha=.67,lw=1.25,label="Survivors to step 32" if i==0 else None)
ax.axhline(0,color=ochre,ls="--",lw=1.3,label="Absorbing wall")
ax.set(xlabel="Accelerated step",ylabel="Logarithmic height",xlim=(0,R),xticks=np.arange(0,R+1,8))
ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.16),ncol=3,fontsize=9.5)
finish(fig,"collatz_walks.svg")

# Count surviving words exactly by horizon and cumulative valuation.
# C_r(k)=sum_{l<k} C_{r-1}(l) for k<=floor(r*kappa).
# Z_r= sum_k C_r(k)*2**(-k). Store the exact dyadic probability.
from fractions import Fraction
counts=[1]; R=480; z=[1.]; exact=[Fraction(1)]
for r in range(1,R+1):
    cap=(3**r).bit_length()-1
    nxt=[0]*(cap+1); run=0
    for k in range(1,cap+1):
        if k-1<len(counts):run+=counts[k-1]
        nxt[k]=run
    counts=nxt
    numer=sum(c << (cap-k) for k,c in enumerate(counts))
    f=Fraction(numer,1<<cap)
    exact.append(f);z.append(float(f))
assert exact[1]==Fraction(1,2) and exact[2]==Fraction(3,8)
theta=math.log2(kappa/(kappa-1))-1
rho=math.exp(theta*g)/(2**(1+theta)-1)
r=np.arange(1,R+1); z=np.array(z[1:]); assert np.all(z<=rho**r)
scaled=z*np.power(r,1.5)/rho**r
with (out/"collatz_survival.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["horizon","survival_probability","scaled_probability","lattice_phase","exact_numerator","exact_denominator"])
    for n,p,s in zip(r,z,scaled):w.writerow([n,p,s,(n*kappa)%1,exact[n].numerator,exact[n].denominator])
fig,ax=plt.subplots(figsize=(7.3,4.3),layout="constrained")
ax.semilogy(r,z,color=blue,label="Exact survivor probability")
ax.semilogy(r,rho**r,"--",color=ochre,label="Exponential upper bound")
ax.set(xlabel="Horizon",ylabel="Survival probability");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
finish(fig,"collatz_survival.svg")
fig,ax=plt.subplots(figsize=(7.3,4.3),layout="constrained")
sel=r>=80
ax.scatter((r[sel]*kappa)%1,scaled[sel],s=17,alpha=.66,color=blue,edgecolors="none")
ax.set(xlabel="Fractional part of horizon × log₂(3)",ylabel="Scaled survival probability",xlim=(-.025,1.025))
ax.grid(axis="y",alpha=.17)
finish(fig,"collatz_phase.svg")
print("rho",rho,"survivors sampled",len(surviving),"exact horizon",R)
# Enumerate a small finite-horizon ensemble, preserving the exact affine word.
from collections import defaultdict
r0=14
states=[(0,0)]
for j in range(1,r0+1):
    cap=(3**j).bit_length()-1
    states=[(k+a,3*c+(1<<k)) for k,c in states for a in range(1,cap-k+1)]
# A weighted distribution over log2 of the reduced denominator; bins at integers.
weights=defaultdict(lambda:np.zeros(3))
for k,c in states:
    G=3**r0-(1<<k)
    D=G//math.gcd(G,c)
    weights[D.bit_length()-1]+=np.array([1/D,1,D])*math.ldexp(1.,-k)
xs=np.array(sorted(weights)); probs=np.array([weights[x] for x in xs])
probs/=probs.sum(axis=0,keepdims=True)
fig,ax=plt.subplots(figsize=(7.3,4.4),layout="constrained")
for i,(lab,col,m) in enumerate([("t = −1",ochre,"s"),("t = 0",blue,"o"),("t = +1",green,"^")]):
    ax.scatter(xs+(i-1)*.15,probs[:,i],marker=m,s=21,color=col,label=lab)
ax.set_yscale("log")
ax.set(xlabel="Integer bin of log₂(reduced denominator)",ylabel="Normalized weighted mass",ylim=(float(probs.min())*.5,2))
ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
finish(fig,"collatz_denominators.svg")
print("Survivors enumerated at step 14:",len(states))
