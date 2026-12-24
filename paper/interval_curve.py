"""Decision-interval sensitivity in percentage points of local storage."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
with (here.parent/'audit/intervals.csv').open() as f:
    data={(r['dataset'],r['stage'],int(r['interval'])):100*int(r['delta'])/int(r['local'])
          for r in csv.DictReader(f) if r['interval'].isdigit()}
assert len(data)==40
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.linewidth':.6,'axes.edgecolor':'#8794a1','axes.labelcolor':'#172d3c','xtick.color':'#344b5d','ytick.color':'#344b5d'})
fig,ax=plt.subplots(figsize=(3.38,2.34))
fig.subplots_adjust(left=.16,right=.96,bottom=.212,top=.865)
ax.set(xlim=(-.25,9.35),ylim=(-.088,.349),xticks=[0,1,2,3,4,5,6,9],xticklabels=['8','16','32','64','128','256','512','4096'],yticks=[-.05,0,.1,.2,.3],yticklabels=['−.05','0','.10','.20','.30'])
ax.spines[['top','right']].set_visible(False)
ax.tick_params(length=2,pad=2)
ax.grid(axis='y',color='#e0e6ea',lw=.5)
ax.axhline(0,c='#738495',lw=.75)
ax.text(0,1.06,'Savings over local prediction (%)',transform=ax.transAxes,weight='bold',color='#172d3c')
ax.set_xlabel('Samples per decision',labelpad=3)
for ds,stage,color,style,mark,label in [('chest','post','#006c75','-','o','Chest, fallback'),('chest','pre','#b84a0d','--','s','Chest, no fallback'),('ECG','post','#63428a',':','^','ECG, fallback')]:
    vals=[data[ds,stage,2**i] for i in range(3,13)]
    ax.plot(range(10),vals,color=color,lw=1.5,ls=style,marker=mark,ms=3.8,mec='white',mew=.35,label=label)
ax.legend(loc='upper right',frameon=False,fontsize=7.6,borderaxespad=0,handletextpad=.5,handlelength=1.6)
fig.savefig(here/'interval_curve.pdf',metadata={'CreationDate':None})
