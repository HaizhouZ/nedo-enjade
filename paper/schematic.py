"""Draw the two intervention sites for the manuscript."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
ink, teal, red, muted = '#243952','#007969','#b54024','#5d6b79'
fig, ax = plt.subplots(figsize=(6.55,1.79))
ax.set(xlim=(0,655),ylim=(0,179))
ax.axis('off')
fig.subplots_adjust(left=0,right=1,bottom=0,top=1)


def block(x,y,w,h,line1,line2,color=ink,fill='#eff3f7'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=5',
                                linewidth=.65,edgecolor=color,facecolor=fill))
    ax.text(x+w/2,y+h/2+9,line1,color=color,va='center',ha='center',fontweight='bold')
    ax.text(x+w/2,y+h/2-10,line2,color=ink,va='center',ha='center')


def arrow(start,end,c=muted):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9,linewidth=.88,
                                 color=c,shrinkA=0,shrinkB=1))


block(1,61,129,59,'Observation',r'$g,\quad e^t h,\quad p,\quad s$')
block(158,61,125,59,'Shared graph','RMS + one hop')
block(321,112,143,53,'Direction',r'$u_i$   per vertex',teal,'#e7f4f1')
block(321,40,143,53,'Scale',r'$s^{+}$   per axis',red,'#fdf0e9')
block(508,61,145,59,'Trial update',r'$d_i=s^+\odot u_i$')
arrow((130,90),(158,90))
for y,c in [(138,teal),(66,red)]:
    ax.plot([283,301,301],[90,90,y],color=muted,lw=.88)
    arrow((301,y),(321,y),c)
    ax.plot([464,485,485],[y,y,90],color=c,lw=.88)
arrow((485,90),(508,90))
ax.text(66,153,'Rescale history',ha='center',color=red,weight='bold')
arrow((66,143),(66,121),red)
ax.plot([580,580,66],[61,12,12],lw=.9,color=ink)
arrow((66,12),(66,60),ink)
ax.text(322,12,'Apply constraints, update history, evaluate next gradient',ha='center',
        va='center',color=ink,bbox=dict(facecolor='white',edgecolor='none',pad=3))
fig.savefig(Path(__file__).with_name('figures')/'schematic.pdf',metadata={'CreationDate':None})
