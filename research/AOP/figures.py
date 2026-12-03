from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import FancyArrowPatch
root=Path(__file__).resolve().parent
teal='#00655f'; grey='#526271'; gold='#994b23'
plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False})
def save(fig,name):
    fig.savefig(root/(name+'.svg'),bbox_inches='tight',pad_inches=.085)
    fig.savefig(root/(name+'.png'),bbox_inches='tight',pad_inches=.085,dpi=300)
    plt.close(fig)
# A full topological map of the fifteen registered adjacent relationships.
fig,ax=plt.subplots(figsize=(9,3.55))
pos={1686:(.7,2.2),1392:(2.0,2.2),1634:(3.4,1.8),1635:(4.9,1.1),155:(6.15,1.55),
     185:(7.48,1.95),1636:(7.48,.9),870:(8.91,1.48),2081:(5.1,3.05),2083:(10.3,2.52)}
labels={1686:'Energy\ndeposition',1392:'Oxidative\nstress',1634:'Oxidative\nDNA damage',1635:'DNA strand\nbreaks',155:'Inadequate\nDNA repair',185:'Mutations',1636:'Chromosomal\naberrations',870:'Cell\nproliferation',2081:'Modified\nproteins',2083:'Cataract'}
edges=pd.read_csv(root/'registered_relationships.csv')
rads={(1686,1635):.30,(1686,2081):-.25,(1392,1635):.12,(1392,2081):-.07,(1634,155):-.13}
for row in edges[edges.adjacent].itertuples():
    a,b=row.source,row.destination
    ax.add_patch(FancyArrowPatch(pos[a],pos[b],arrowstyle='-|>',mutation_scale=8,color='#86949c',lw=1.05,
                                 shrinkA=16,shrinkB=17,connectionstyle='arc3,rad='+str(rads.get((a,b),0))))
for k,(x,y) in pos.items():
    col=teal if k in (1392,870) else '#273e4b'
    ax.text(x,y,labels[k],fontsize=8.3,ha='center',va='center',color=('white' if k in (1392,870) else col),
            bbox=dict(boxstyle='round,pad=.32',facecolor=col if k in (1392,870) else '#f5f7f7',edgecolor=col,linewidth=.8))
ax.set(xlim=(0,11.0),ylim=(.35,3.6));ax.axis('off')
save(fig,'pathway')
d=pd.read_csv(root/'heldout_predictions.csv');g=pd.read_csv(root/'matched_sham_summary.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.0),layout='constrained',gridspec_kw={'width_ratios':[1,1.2]})
colors={'regression':teal,'train_mean':grey,'zero':gold}
for i,(key,label) in enumerate([('regression','Regression'),('train_mean','Training mean'),('zero','Zero change')]):
    vals=d[d.model==key].mae.to_numpy()
    a.scatter(i+np.linspace(-.14,.14,len(vals)),vals,s=14,alpha=.7,color=colors[key])
    a.plot([i-.25,i+.25],[vals.mean()]*2,color='black',lw=2)
a.set(xticks=[0,1,2],xticklabels=['Regression','Training\nmean','Zero\nchange'],ylabel='MAE (log₂ CPM change)')
a.set_title('A   Error across 12 held-out conditions',loc='left',fontsize=9.5,weight='bold')
for key,dy in [('train_mean',.02),('regression',-.03)]:
    sub=g[g.arm==key].set_index('overlap');scores=[sub.loc[t,'pcc'] for t in ('shared','disjoint')]
    b.plot([0,1],scores,'o-',color=colors[key],label=key.replace('train_mean','Training mean').replace('regression','Regression'),lw=1.8)
b.axhline(0,color='#8e989e',ls=':',lw=1);b.set(xticks=[0,1],xticklabels=['Same two shams','Disjoint pairs'],ylabel='Held-out profile correlation',xlim=(-.15,1.15),ylim=(-.3,1));b.legend(frameon=False,fontsize=8)
b.set_title('B   Equal control sample size',loc='left',fontsize=9.5,weight='bold')
save(fig,'prediction')

