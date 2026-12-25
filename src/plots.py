from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.patches import FancyBboxPatch
R=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--results',type=Path,default=R/'results')
ap.add_argument('--out',type=Path,default=R/'figures')
a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
ink='#18334A';sub='#506980';pale='#E3ECF0';line='#C8D8E2';sea='#00786F';rust='#B54324';blue='#315FA4'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.7,
                     'text.color':ink,'axes.titlecolor':ink,'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':ink,
                     'xtick.labelsize':8.2,'ytick.labelsize':8.7,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
def read(n):return pd.read_csv(a.results/(n+'.csv'))
def group(n):return read(n).query("menu=='original'")
def write(f,name):
    f.savefig(a.out/(name+'.pdf'),metadata={'CreationDate':None})
    f.savefig(a.out/(name+'.png'),dpi=330)
    plt.close(f)
def heading(f,x,label):f.text(x,.96,label,weight='bold',fontsize=9.45,va='top')
def text(f,x,y,s,**kw):f.text(x,y,s,va='center',**kw)
def divide(f,x):f.add_artist(plt.Line2D([x,x],[.07,.955],transform=f.transFigure,color=line,lw=.7))
def revisit():
    f=plt.figure(figsize=(7.15,2.05))
    heading(f,.012,'A    Nine histories, three revisited')
    heading(f,.468,'B    Error relative to stopping at the pilot')
    divide(f,.448)
    for k,(label,color) in enumerate([('By calls',rust),('By history',sea)]):
        ax=f.add_axes([.021+.219*k,.215,.185,.625]);ax.set_aspect('equal')
        ax.axis('off');ax.set(xlim=(0,3),ylim=(0,3))
        for i in range(3):
            for j in range(3):
                seen=[1,0,2][i]==j
                box=FancyBboxPatch((j+.06,2-i+.06),.88,.88,boxstyle='round,pad=0,rounding_size=0.11',
                    linewidth=1 if k and seen else 0,edgecolor=color,facecolor=color if seen else pale)
                ax.add_patch(box)
                ax.text(j+.5,2.5-i,str(7 if seen and not k else 1),ha='center',va='center',
                    weight='bold',fontsize=10,color='white' if seen else ink)
        text(f,.113+.219*k,.124,label,ha='center',weight='bold',color=color)
    ax=f.add_axes([.678,.27,.292,.531])
    data=group('pp_contrasts').set_index('contrast')
    ax.axvline(0,color=ink,lw=.95,alpha=.75)
    ax.set(xlim=(-.18,.79),ylim=(-.45,1.45),xticks=[0,.2,.4,.6],yticks=[])
    for y,k,color,lab in [(1,'balanced-stop',rust,'By calls'),(0,'equal_cells-stop',sea,'By history')]:
        b=data.loc[k];v=b['mean']
        loc=.27+.531*(y+.45)/1.9
        ax.plot([b.lower,b.upper],[y,y],c=color,lw=2.2,solid_capstyle='round')
        ax.scatter(v,y,c=color,s=48,zorder=4,edgecolor='white',linewidth=.9)
        text(f,.47,loc+.041,lab,weight='bold',color=color)
        text(f,.47,loc-.058,f'{v:+.3f} ADE',color=color)
    ax.tick_params(axis='x',pad=3)
    text(f,.677,.068,'Higher error on other people   →',color=sub,fontsize=8.1)
    write(f,'revisit')
def covariance():
    f=plt.figure(figsize=(7.15,2.76));heading(f,.008,'A    Does the pilot predict the follow-up?')
    heading(f,.572,'B    Variance relative to pooling')
    divide(f,.548)
    l=read('link').query("family=='balanced' and menu in ['original','top10']").set_index('dataset')
    h=read('paired').query("omit=='none' and menu=='top10'").set_index('arm')
    rows=[]
    for k,lab in [('PP','Same histories'),('shared','Shared IDs'),('distinct','Other IDs'),('cifar','CIFAR-10'),('mmlu','MMLU'),('mmlu_pro','MMLU-Pro')]:
        if k in h.index:
            g=h.loc[k];rows.append([lab,g.slope,g.ratio,g.fit_ratio])
        else:
            g=l.loc[k];rows.append([lab,g.slope,g.var_change+1,g.fitted_change+1])
    ax=f.add_axes([.182,.212,.33,.56]);bx=f.add_axes([.594,.212,.371,.56])
    ax.set(xlim=(-.05,1.02),xticks=[0,.25,.5,.75,1],xticklabels=['0','0.25','0.5','0.75','1'])
    bx.set_xscale('log',base=2);bx.set(xlim=(.105,10.5),xticks=[.125,.25,.5,1,2,4,8],
                                        xticklabels=['⅛','¼','½','1','2','4','8'])
    for panel in [ax,bx]:
        panel.set(ylim=(5.5,-.5),yticks=[])
        for y in [0,1,2,3,4,5]:panel.axhline(y,c=pale,lw=.7,zorder=-5)
    ax.axvline(.5,c=sub,ls='--',lw=.9)
    bx.axvline(1,c=sub,lw=.9)
    ax.text(.5,-.88,'Threshold for full correction',fontsize=8.1,va='center',ha='center',color=sub)
    for x,m,c,label in [(.586,'o',blue,'Full'),(.719,'D',sea,'Calibrated')]:
        f.add_artist(plt.Line2D([x],[.807],transform=f.transFigure,marker=m,color=c,markersize=5))
        text(f,x+.017,.807,label,color=c,fontsize=8.5)
    for y,(lab,slope,full,fit) in enumerate(rows):
        yy=.212+.56*(5.5-y)/6
        text(f,.012,yy,lab,fontsize=8.5)
        ax.plot([0,slope],[y,y],c=line,lw=2)
        ax.scatter(slope,y,color=ink,s=25)
        ax.text(slope+(.04 if slope<.8 else -.05),y,f'{slope:+.3f}'.replace('-0.000','0.000').replace('+0.000','0.000'),
            ha='left' if slope<.8 else 'right',va='center',fontsize=7.9,color=ink)
        bx.plot([full,fit],[y-.07,y+.07],c=line,lw=1.8,zorder=1)
        for v,off,mark,c in [(full,-.07,'o',blue),(fit,.07,'D',sea)]:
            bx.scatter(v,y+off,s=26,marker=mark,color=c,edgecolor='white',linewidth=.55,zorder=4)
    text(f,.338,.048,'Pilot slope',ha='center',color=sub)
    text(f,.78,.048,'Variance ratio (log scale)',ha='center',color=sub)
    write(f,'coupling')
def costs():
    f=plt.figure(figsize=(7.15,2.53))
    heading(f,.008,'A    More masks on the same histories')
    heading(f,.54,'B    Where does regret appear?')
    divide(f,.515)
    ax=f.add_axes([.06,.226,.419,.537])
    d=group('budgets');v=d[d.cost>0];ref=d.loc[d.cost==0,'loss'].item()
    ax.set_xscale('log',base=2);ax.set(xlim=(16,1570),ylim=(30.3,34.75),yticks=[31,32,33,34],xticks=[18,54,162,324,648,1296],xticklabels=['18','54','162','324','648','1296'])
    ax.grid(axis='y',color=pale,linewidth=.7)
    ax.plot(v.cost,v.loss,'-o',c=blue,lw=1.8,ms=5,mec='white',mew=.6)
    ax.axhline(ref,c=sea,ls='--',lw=1.25)
    ax.text(20,ref+.23,'Validation default',color=sea,fontsize=8.6)
    ax.text(20,33.33,'Local selection',color=blue,fontsize=8.6)
    text(f,.012,.806,'Held-out ADE',color=sub,fontsize=8.4)
    text(f,.27,.05,'Calls per model (log scale)',ha='center',color=sub)
    t=group('targets').pivot(index='method',columns='target',values='regret')
    bx=f.add_axes([.692,.226,.285,.537]);bx.set(yticks=[],xticks=[0,2,4,6],xlim=(-.2,7.6),ylim=(-.47,2.47))
    bx.grid(axis='x',color=pale,lw=.9)
    for i,(k,lab) in enumerate([('grid','Same grid'),('other','Other people'),('measured','Actual gaps')]):
        text(f,.543,.226+.537*(2.47-i)/2.94,lab)
        b=t.loc[['uniform','adaptive','default'],k]
        bx.plot([b.min(),b.max()],[2-i]*2,c=line,lw=1.6)
        for j,(x,c,m) in enumerate(zip(b,[blue,rust,sea],['o','D','^'])):
            bx.scatter(x,2-i+(.075 if j==1 else -.075 if j==2 else 0),s=33,marker=m,c=c,zorder=4,edgecolor='white',linewidth=.5)
    for x,m,c,label in [(.555,'o',blue,'Uniform'),(.702,'D',rust,'Adaptive'),(.858,'^',sea,'Default')]:
        f.add_artist(plt.Line2D([x],[.804],transform=f.transFigure,marker=m,color=c,markersize=5))
        text(f,x+.017,.804,label,color=c,fontsize=8.4)
    text(f,.831,.05,'Mean regret in ADE units',ha='center',color=sub)
    write(f,'costs')
revisit();covariance();costs()
