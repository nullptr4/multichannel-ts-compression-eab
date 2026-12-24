"""Draw exact header sensitivity and measured file comparisons at print size."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
def rows(file):
    with (here.parent/'real/r18/results'/file).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
curves={(int(r['sub_T']),int(r['h_bytes'])):int(r['optional_saved_bytes']) for r in rows('r18_extended_curve_0_to_103.csv') if r['dataset']=='chest'}
obs={(int(r['sub_T']),int(r['effective_h'])):int(r['a_file_bytes'])-int(r['b_file_bytes']) for r in rows('r18_factorial_2x2_summary.csv') if r['dataset']=='chest'}
assert len(curves)==416 and len(obs)==16 and all(curves[k]==v for k,v in obs.items())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.linewidth':.6,'axes.edgecolor':'#8794a1','axes.labelcolor':'#172d3c','xtick.color':'#344b5d','ytick.color':'#344b5d'})
fig,ax=plt.subplots(figsize=(3.38,2.15))
fig.subplots_adjust(left=.145,right=.987,bottom=.236,top=.871)
ax.set(xlim=(-2,134),ylim=(-190,7400),xticks=[0,17,40,60,86,103],yticks=[0,2000,4000,6000],yticklabels=['0','2k','4k','6k'])
ax.spines[['top','right']].set_visible(False)
ax.tick_params(length=2,pad=2)
ax.grid(axis='y',color='#d9e2e9',lw=.55)
ax.text(0,1.065,'Bytes saved by optional search',transform=ax.transAxes,weight='bold',color='#172d3c')
ax.set_xlabel('Relative overhead per unit (bytes)',labelpad=3)
for h in [0,17,86,103]:
    ax.axvline(h,ls=(0,(2,2)),lw=.65,c='#abb6c2',zorder=0)
for t,color,marker,ls in [(512,'#006c75','o','-'),(1024,'#ba490d','s','--'),(2048,'#63428a','^','-.'),(4096,'#365375','D',':')]:
    y=[curves[t,i] for i in range(104)]
    ax.plot(range(104),y,c=color,lw=1.4,ls=ls)
    ax.scatter([0,17,86,103],[obs[t,h] for h in [0,17,86,103]],marker=marker,s=14,c=color,lw=.4,edgecolors='white',zorder=4)
    ax.text(107,y[-1]+{512:-120,1024:100}.get(t,0),f'{t:,}',c=color,va='center',weight='bold',fontsize=7.6)
fig.savefig(here/'header_curve.pdf',metadata={'CreationDate':None})
