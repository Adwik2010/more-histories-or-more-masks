from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=base/'figures')
p.add_argument('--results',type=Path,default=base/'results')
args=p.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
def read(tag):return pd.read_csv(args.results/('review_'+tag+'.csv'))
ink='#162C41';mid='#486076';paper='#E5EDF2';fine='#CED8DD';hot='#AC4423';teal='#0C716B';blue='#375F95'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9.5,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':mid,'ytick.color':ink,'axes.titlecolor':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.labelsize':8.8,'ytick.labelsize':9,
    'axes.axisbelow':True,'axes.unicode_minus':True})
def save(f,label):
    for ext in ['pdf','png']:
        f.savefig(args.out/(label+'.'+ext),dpi=360,**({'metadata':{'CreationDate':None}} if ext=='pdf' else {}))
    plt.close(f)
def title(f,x,t):f.text(x,.97,t,ha='left',va='top',fontsize=10.4,weight='bold')
def split(f,x):f.add_artist(plt.Line2D([x,x],[.08,.96],transform=f.transFigure,lw=.65,color=fine))
def revisit():
    f=plt.figure(figsize=(7.25,2.12));title(f,.005,'A   Relative history weights');title(f,.428,'B   Excess error from pooling calls')
    split(f,.403)
    for k,(name,ratio) in enumerate([('By calls',7),('By history',1)]):
        ax=f.add_axes([.009+.196*k,.185,.179,.57]);ax.set(xlim=(0,3),ylim=(0,3));ax.set_aspect('equal');ax.axis('off')
        f.text(.0985+k*.196,.803,name,ha='center',va='center',weight='bold',fontsize=9.3)
        W=[]
        for i in range(3):
            for j in range(3):
                t=[1,0,2][i]==j;w=ratio if t else 1;W.append(w)
                ax.add_patch(FancyBboxPatch((j+.057,2-i+.057),.886,.886,boxstyle='round,pad=0,rounding_size=.09',
                    fc=(hot if k==0 else teal) if t else paper,ec='none'))
                ax.text(j+.5,2.5-i,str(w),ha='center',va='center',weight='bold',fontsize=10.5,color='white' if t else ink)
        n=sum(W)**2/np.dot(W,W)
        f.text(.0985+k*.196,.088,f'Effective n = {n:.2f}',ha='center',weight='bold',fontsize=8.35)
    ax=f.add_axes([.679,.228,.255,.563]);ax.set(xlim=(-.105,.76),ylim=(-.6,3.6),yticks=[],xticks=[0,.2,.4,.6])
    ax.grid(axis='x',color=paper);ax.axvline(0,c=mid,lw=.9)
    data=read('family').set_index('metric')
    for y,(test,lab) in enumerate([('learned_weight','History, learned 17'),('weight','History, original 8'),('correction','Corrected, original 8'),('continuation','Pilot, original 8')]):
        r=data.loc[test];c=teal if y==0 else ink
        f.text(.429,.228+.563*(y+.6)/4.2,lab,va='center',fontsize=8.65,color=c)
        ax.plot([r.adjlo,r.adjhi],[y,y],lw=1.45,color=c,solid_capstyle='round')
        ax.scatter([r['mean']],[y],s=32,marker='D' if y==0 else 'o',facecolor=teal if y==0 else hot,edgecolor='white',lw=.65,zorder=3)
        f.text(.998,.228+.563*(y+.6)/4.2,f"{r['mean']:.3f}",ha='right',va='center',fontsize=8.75,weight='bold',color=c)
    f.text(.805,.028,'Call minus comparator (ADE)',ha='center',fontsize=8.6)
    save(f,'revisit')
def menus():
    d=read('menus');w=d[d.metric=='weight']
    f=plt.figure(figsize=(7.28,2.88));title(f,.004,'A   Penalty across candidate sets');title(f,.551,'B   Replace one of eight models')
    split(f,.529)
    ax=f.add_axes([.164,.208,.332,.653])
    ax.set(xlim=(-.155,.68),ylim=(-.6,6.6),xticks=[0,.2,.4,.6],yticks=np.arange(7),
        yticklabels=['Best 8','Learned 17','Without CV2','Plus LSTM','All 22','Original 8','Without Hold'])
    ax.axvline(0,lw=1,color=mid);ax.grid(axis='x',color=paper)
    for i,name in enumerate(['v8','learned','no_cv2','lstm','v22','original','no_hold']):
        s=w[w.menu==name].iloc[0];color=hot if s.cv2 else teal
        ax.plot([s.lo,s.hi],[i,i],color=color,lw=1.35)
        ax.scatter(s['mean'],i,s=33,marker='o' if s.cv2 else 'D',color=color,edgecolor='white',lw=.65,zorder=4)
    ax.set_xlabel('Call minus history (ADE)',fontsize=9)
    pair=read('substitution').groupby('core')[['Attention','Hold','CV2']].mean()
    bx=f.add_axes([.573,.213,.402,.615]);bx.set(xlim=(-.45,2.45),ylim=(-.065,.506),xticks=[0,1,2],xticklabels=['Attention','Hold','CV2'],yticks=[0,.2,.4])
    bx.grid(axis='y',color=paper);bx.axhline(0,color=fine,lw=.7)
    bx.plot([0,1,2],pair.values.T,color=mid,alpha=.15,lw=.6)
    av=pair.mean()
    for i,v in enumerate(av):
        bx.scatter(i,v,s=45,c=teal if i!=2 else hot,marker='o' if i==2 else 'D',zorder=6,edgecolor='white',lw=.75)
        bx.text(i,.192 if i<2 else .232,f'{v:.3f}',ha='center',weight='bold',size=9.1,color=hot if i==2 else teal)
    bx.set_xlabel('Eighth candidate',fontsize=9)
    save(f,'candidates')
def budget():
    d=read('coverage');aa=d.groupby(['histories','masks']).loss.mean().unstack()
    f=plt.figure(figsize=(7.26,2.42))
    title(f,.004,'A   Mean error on the same 33 videos')
    title(f,.607,'B   Fixed at 162 calls')
    split(f,.589)
    cmap=LinearSegmentedColormap.from_list('temps',['#E2F1EF','#F6F6F4','#F4D3BB','#A43D22'])
    ax=f.add_axes([.087,.245,.475,.566])
    ax.imshow(aa,aspect='auto',cmap=cmap)
    ax.set(xticks=np.arange(6),yticks=np.arange(5),xticklabels=aa.columns,yticklabels=aa.index)
    ax.set_xlabel('Masks per history',fontsize=9);ax.set_ylabel('Labeled histories',fontsize=9,labelpad=2)
    for i,h in enumerate(aa.index):
        for j,m in enumerate(aa.columns):
            x=aa.loc[h,m];em=h*m==162
            ax.text(j,i,f'{x:.2f}',ha='center',va='center',fontsize=8.5,color='white' if x>34.8 else ink,weight='bold' if em else 'normal')
            if em:ax.add_patch(Rectangle((j-.47,i-.45),.94,.90,fc='none',ec=ink,lw=1.35))
    v=d.query('calls==162').groupby('histories').loss.mean()
    b=f.add_axes([.70,.245,.276,.566]);b.set(ylim=(28.45,36.45),xlim=(-.21,4.2),yticks=[29,32,35],xticks=range(5),xticklabels=v.index)
    b.yaxis.grid(color=paper)
    b.plot(np.arange(5),v,color=teal,lw=1.9,marker='o',markersize=5)
    b.set_ylabel('ADE',fontsize=9,labelpad=1);b.set_xlabel('Labeled histories',fontsize=9)
    b.text(.15,v.iloc[0]-.2,f'{v.iloc[0]:.2f}',color=ink,weight='bold',va='center',fontsize=8.5)
    b.text(4.08,v.iloc[-1]+1,f'{v.iloc[-1]:.2f}',ha='right',weight='bold',fontsize=8.5)
    save(f,'budget')
def pilot():
    f=plt.figure(figsize=(7.25,2.56));title(f,.004,'A   Paired effect by video');title(f,.501,'B   Weight on the follow-up')
    split(f,.475)
    ax=f.add_axes([.073,.234,.377,.575])
    d=read('primary_video').weight.sort_values().to_numpy()
    ax.set(xlim=(-1,len(d)),ylim=(-2.15,3.92),yticks=[-2,0,2],xticks=[0,24,49],xticklabels=[1,25,50])
    ax.grid(axis='y',color=paper);ax.axhline(0,lw=.65,color=mid)
    ax.bar(np.arange(len(d)),d,width=.86,color=np.where(d>0,hot,teal))
    ax.set_xlabel('Video, sorted by effect',fontsize=9)
    ax.set_ylabel('Call minus history',fontsize=9,labelpad=1)
    ax.text(.035,.89,f'{sum(d>0)} of {len(d)} above zero',fontsize=8.8,transform=ax.transAxes,weight='bold')
    a=read('curve').query('rule=="family"').groupby('k').mean(numeric_only=True)
    for j,m in enumerate(['loss','pairvar']):
        b=f.add_axes([.563+j*.246,.234,.184,.546])
        x=a.index.values;y=a[m].values
        b.plot(x,y-y[0],lw=1.6,c=teal if j else ink)
        for g,mark in [(2/7,'s'),(2/3,'o')]:
            ix=abs(x-g).argmin()
            b.scatter(x[ix],y[ix]-y[0],s=34,c=hot,marker=mark,zorder=4,edgecolor='white',lw=.6)
        b.set(xticks=[0,.5,1],xticklabels=['0','.5','1'],xlim=(-.02,1.03))
        b.set_xlabel('k',style='italic',fontsize=9,labelpad=1)
        b.set_title(['ADE change','Pair variance'][j],fontsize=8.65,pad=3)
        b.grid(axis='y',color=paper)
        if j==0:b.set(ylim=(-.012,.185),yticks=[0,.08,.16],yticklabels=['0','.08','.16'])
        else:b.set(ylim=(-.5,12),yticks=[0,5,10])
    save(f,'pilot')
if __name__=='__main__':revisit();menus();budget();pilot()
