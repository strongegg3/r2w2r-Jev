"""Plot the computed ship-generated wake and reaction from a wave-field NPZ."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from ship_waves import STATION_X, HALF_BEAM


def plot(data_file, output):
    with np.load(data_file, allow_pickle=False) as d:
        x,y = d["x_m"],d["y_m"]
        motion,control = d["motion"],d["no_feedback_motion"]
        wake = d["surface_z_m"][-1]-d["no_hull_z_m"][-1]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.right":False,
                         "axes.spines.top":False,"svg.fonttype":"none"})
    fig = plt.figure(figsize=(10,6.1),layout="constrained",facecolor="white")
    grid = fig.add_gridspec(2,2,height_ratios=(3.2,1.15),wspace=.1)
    ax = fig.add_subplot(grid[0,:])
    dx = float(x[1]-x[0])
    extent = [x[0]-dx/2,x[-1]+dx/2,y[0]-dx/2,y[-1]+dx/2]
    norm = TwoSlopeNorm(vmin=-.45,vcenter=0,vmax=.45)
    image = ax.imshow(wake,origin="lower",extent=extent,cmap="RdBu_r",norm=norm,interpolation="nearest")
    s = STATION_X+motion[-1,1]
    ax.fill_between(s,-HALF_BEAM,HALF_BEAM,facecolor="#232c35",edgecolor="white",lw=.8)
    ax.annotate("Bow",xy=(s[0],-1),xytext=(s[0]-8,-65),ha="center",fontsize=8,
                arrowprops={"arrowstyle":"-","color":"#303b43","lw":.6})
    ax.set(xlabel="Longitudinal position (m)",ylabel="Cross-track position (m)",ylim=(-150,150))
    ax.set_title("Ship-generated surface displacement at 3.96 s",loc="left",fontweight="bold",fontsize=12)
    bar = fig.colorbar(image,ax=ax,shrink=.86,pad=.02)
    bar.set_label("Elevation with hull minus no-hull control (m)")
    a = fig.add_subplot(grid[1,0])
    a.plot(motion[:,0],motion[:,3]/1000,color="#087e79",lw=2)
    a.set(xlabel="Time in shot (s)",ylabel="Longitudinal wave load (kN)")
    a.set_title("Water force on the hull",loc="left",fontsize=10,fontweight="bold")
    b = fig.add_subplot(grid[1,1])
    b.plot(motion[:,0],motion[:,2],color="#285179",label="Wave feedback")
    b.plot(control[:,0],control[:,2],color="#9b6635",ls="--",label="Feedback disabled")
    b.set(xlabel="Time in shot (s)",ylabel="Surge velocity (m/s)")
    b.ticklabel_format(useOffset=False)
    b.legend(frameon=False,loc="best",fontsize=8)
    b.set_title("Motion in identical incident seas",loc="left",fontsize=10,fontweight="bold")
    fig.savefig(output,dpi=160,metadata={"Software":"Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fields",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    plot(args.fields,args.output)
