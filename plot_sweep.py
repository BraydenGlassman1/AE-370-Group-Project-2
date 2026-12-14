"""Recreate the four vector figures in the Overleaf project from the CSV files."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import NullLocator
from run_sweep import DATA, RATIOS, DURATIONS

NAVY = "#152e49"
BLUE = "#12689b"
ORANGE = "#b54e16"
TEAL = "#067c74"
GREY = "#526879"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.4, "axes.titlesize": 10.2,
    "axes.titleweight": "bold", "axes.titlepad": 7, "axes.labelsize": 9.6,
    "axes.labelcolor": NAVY, "axes.edgecolor":"#8a9ba5", "text.color":NAVY,
    "xtick.color":NAVY,"ytick.color":NAVY, "xtick.labelsize": 8.8, "ytick.labelsize":8.8,
    "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":0.7,
    "xtick.major.width":0.65, "ytick.major.width":0.65, "lines.linewidth":1.6,
    "mathtext.fontset":"dejavusans", "pdf.fonttype":42, "axes.axisbelow":True,
    "legend.fontsize":8.0, "legend.frameon":False, "legend.handlelength":1.9,
    "savefig.bbox":"tight", "savefig.pad_inches":0.035
})


def table(name):
    return np.genfromtxt(DATA/(name+".csv"), names=True, delimiter=",", dtype=None, encoding="utf8")


def save(fig, folder, name):
    fig.savefig(folder/(name+".pdf"), metadata={"CreationDate": None, "ModDate":None})
    plt.close(fig)


def convergence(folder):
    spatial, temporal = table("space"), table("time")
    fig,(a,b) = plt.subplots(1,2, figsize=(7.2,2.65),layout="constrained")
    for ax in (a,b):
        ax.set_xscale("log",base=2)
        ax.set_yscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(True,color="#dde5ea",lw=0.6)
    for test,label,marker,col in [("mode","Uniform mode","o",BLUE),
                                   ("manufactured","Tapered wing","s",ORANGE)]:
        z=spatial[spatial["test"]==test]
        a.plot(z["N"], z["max_error"], marker=marker,ms=4.4,c=col,label=label)
    n=z["N"]
    a.plot(n, 0.072/n**2,"--",lw=1.3,color=GREY,label=r"$N^{-2}$ guide")
    a.set_xticks(n,[str(t) for t in n])
    a.set_ylabel(r"Maximum twist error, $E_\infty$")
    a.set_xlabel("Spanwise intervals, $N$")
    a.set_title("(a)  Spatial refinement",loc="left")
    a.legend(loc="upper right",borderaxespad=0.1,labelspacing=.28)
    a.set_ylim(6e-7,2.5e-3)
    inv=1/temporal["dt"]
    b.plot(inv,temporal["max_error"],marker="o",ms=4.4,c=TEAL,label="Forced pulse")
    b.plot(inv,45./inv**4,ls="--",lw=1.3,c=GREY,label=r"$(\Delta t/t_0)^4$ guide")
    b.set_xticks(inv,[str(int(t)) for t in inv])
    b.set_ylim(2.5e-10,1e-3)
    b.set_xlabel(r"Steps per transit time, $t_0/\Delta t$")
    b.set_title("(b)  Time refinement",loc="left")
    b.legend(loc="upper right",borderaxespad=.1,labelspacing=.28)
    save(fig,folder,"convergence")


def grid(ax, z, cmap, **kw):
    # Display the actual sampled cells. No smoothing between parameter pairs.
    im=ax.pcolormesh(DURATIONS,RATIOS,z,cmap=cmap,shading="nearest",**kw)
    ax.set_xticks([.25,1,1.75,2.5,3.25,4], ["0.25","1","1.75","2.5","3.25","4"])
    ax.set_yticks(np.arange(3,11)/10)
    ax.set_xlabel(r"Pulse duration, $\tau/t_0$")
    ax.set_ylabel(r"Rigidity ratio, $r$")
    return im


def steps(ax,field,color,marker_size=1.4):
    # Cell edges separating adjacent classifications, no interpolation of timing.
    for j,i in np.argwhere(np.diff((field>0).astype(int),axis=1)!=0):
        edge=(DURATIONS[i]+DURATIONS[i+1])/2
        ax.plot([edge,edge],[RATIOS[j]-.025,RATIOS[j]+.025],lw=marker_size,c=color)
    for j,i in np.argwhere(np.diff((field>0).astype(int),axis=0)!=0):
        edge=(RATIOS[j]+RATIOS[j+1])/2
        ax.plot([DURATIONS[i]-.09375,DURATIONS[i]+.09375],[edge,edge],lw=marker_size,c=color)


def maps(folder):
    cases=table("fine")
    assert len(cases)==len(RATIOS)*len(DURATIONS)
    P,D,lag=[cases[key].reshape(len(RATIOS),-1) for key in ("peak","D","lag")]
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.85),layout="constrained")
    for ax,z,top,ticks,title in zip(axes,(P,D),(2.4,1.5),([0,.6,1.2,1.8,2.4],[0,.3,.6,.9,1.2,1.5]),
                                     [r"(a)  Peak twist, $\theta_{\rm pk}/\theta_{\rm ref}$",
                                      r"(b)  Dynamic amplification, $D$"]):
        ax.set_title(title,loc="left")
        im=grid(ax,z,"viridis",vmin=0,vmax=top)
        bar=fig.colorbar(im,ax=ax,pad=.025,aspect=17,ticks=ticks)
        bar.outline.set_visible(False)
    axes[1].set_ylabel("")
    steps(axes[1],D-1,"white",1.5)
    save(fig,folder,"peak_maps")

    cm = LinearSegmentedColormap.from_list("lag",
         [(0,"#173f69"),(.28,"#397ca4"),(.49,"#bfdfee"),(.5,"#f6f7f5"),
          (.51,"#fee4b6"),(.75,"#e88d42"),(1,"#9b381a")])
    fig,ax=plt.subplots(1,1,figsize=(7.2,2.60),layout="constrained")
    im=grid(ax,lag,cm,norm=TwoSlopeNorm(vmin=-1.3,vcenter=0,vmax=8))
    ax.set_xticks([.25,.625,1,1.375,1.75,2.125,2.5,2.875,3.25,3.625,4],
                  ["0.25","0.625","1","1.375","1.75","2.125","2.5","2.875","3.25","3.625","4"])
    steps(ax,lag,NAVY,1.25)
    bar=fig.colorbar(im,ax=ax,pad=.024,aspect=15,ticks=[-1,-.5,0,2,4,6,8])
    bar.set_label(r"$(t_{\rm pk}-\tau)/t_0$")
    bar.outline.set_visible(False)
    ax.text(3.20,.72,"During loading",ha="center",va="center",color="white",weight="bold",fontsize=10)
    ax.text(.76,.41,"After unloading",ha="center",va="center",color=NAVY,weight="bold",fontsize=9.5)
    save(fig,folder,"peak_timing")


def competing(folder):
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.42),layout="constrained",sharey=True)
    for ax,row,letter in zip(axes,table("competing"),["a","b"]):
        p=row["duration"]
        y=table("history_"+str(round(p*2048)))
        ax.axvspan(0,p,color="#d8eaf3",alpha=.68,lw=0)
        ax.axvline(p,lw=.9,color=GREY,ls="--")
        ax.plot(y["s"], abs(y["u"]),color=NAVY,lw=1.5)
        for which in ["before","after"]:
            win=row[which] == max(row["before"],row["after"])
            t=row["t_"+which]
            val=row[which]
            ax.plot(t,val,marker="o",ms=5.4 if win else 4.8, mfc=ORANGE if win else "white",
                    mec=ORANGE if win else GREY,mew=1.0)
            ax.text(t-(0.15 if which=="before" else 0),val+.105,f"{val:.4f}",ha="center",color=ORANGE if win else GREY,
                    fontsize=9.2,weight="bold" if win else "normal")
        ax.set(xlim=(0,5),ylim=(0,1.79),xlabel=r"Time, $t/t_0$",yticks=[0,.5,1,1.5])
        ax.set_title("("+letter+r")  $\tau/t_0="+str(p)+"$",loc="left")
        ax.grid(axis="y",color="#d6e0e6",lw=.6)
    axes[0].set_ylabel(r"$|\theta(L,t)|/\theta_{\rm ref}$")
    save(fig,folder,"competing_peaks")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"figures")
    dest=parser.parse_args().output
    dest.mkdir(parents=True,exist_ok=True)
    convergence(dest)
    maps(dest)
    competing(dest)
    print("Wrote the four report figures to",dest)
