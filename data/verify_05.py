from pathlib import Path
import numpy as np,json
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[1];checks=[]
def ck(name,a,b,tol=1e-10):
 e=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
 assert e<tol,(name,e,a,b)
 checks.append({'name':name,'max_error':e})
def zsum(x,n,z):return np.sum(x*np.asarray(z,dtype=complex)**(-n))
n=np.arange(160);left=np.arange(-160,0);a=.5
for z in [.7+.4j,1.2+.6j]:ck('right series '+str(z),zsum(a**n,n,z),1/(1-a/z))
for z in [.2+.1j, .1-.2j]:ck('left series '+str(z),zsum(-a**left,left,z),1/(1-a/z))
for z in [.8+.2j,1.2-.5j]:
 xx=np.r_[a**(-left),a**n];nn=np.r_[left,n]
 ck('two-sided abs '+str(z),zsum(xx,nn,z),(1-a*a)/((1-a/z)*(1-a*z)))
for z in [1.1+.3j,3+.2j]:
 ck('ex09 decomposition '+str(z),1/((1-.5/z)*(1-2/z)),(-1/3)/(1-.5/z)+(4/3)/(1-2/z))
ck('ex11 repeated pole',np.convolve(.5**n,.5**n)[:50],(np.arange(50)+1)*.5**np.arange(50))
ck('ex15 direct recurrence',lfilter([1,1],[1,-.5],np.r_[1.,np.zeros(20)]),np.r_[1.,1.5*.5**np.arange(20)])
ck('ex19 complex pole radius',abs(.6+.8j),1)
ck('ex20 DC sum',1+2*sum(.5**np.arange(1,100)),3)
ck('ex22 removable pole direct',zsum(np.array([1,2,4]),np.arange(3),2),3)
ck('ex24 long division output',lfilter([1,1],[1,-.5],np.r_[1.,np.zeros(30)]),-2*np.r_[1.,np.zeros(30)]+3*.5**np.arange(31))
ll=np.arange(-200,-1)
for z in [.7+.2j,1.1+.1j]:ck('ex25 left repeated '+str(z),zsum(-(ll+1)*2.**ll,ll,z),1/(1-2/z)**2)
ck('ex25 selected samples',-(np.array([-2,-3,-4])+1)*2.**np.array([-2,-3,-4]),[.25,.25,3/16])
ck('ex26 repeated numerator',lfilter([1,.25],[1,-1,.25],np.r_[1.,np.zeros(30)]),(1+1.5*np.arange(31))*.5**np.arange(31))
ck('ex27 damped cosine',lfilter([1,-.4],[1,-.8,.64],np.r_[1.,np.zeros(30)]),.8**np.arange(31)*np.cos(np.pi*np.arange(31)/3))
ck('ex28 cancellation',np.r_[1.,2.**np.arange(1,20)-2*2.**np.arange(19)],np.r_[1.,np.zeros(19)])
for z in [.6+.3j,1.2-.1j]:ck('ex29 reverse conjugate '+str(z),zsum((-.5j)**(-np.arange(-180,1)),np.arange(-180,1),z),1/(1+.5j*z))
ys=[];prev=3
for i in range(30):prev=.5*prev+1;ys.append(prev)
ck('ex30 nonzero initial',ys,2+.5*.5**np.arange(30))
poles=np.roots([1,0,.5,0,-1]);radii=np.sort(abs(poles))
ck('ex31 pole radii',radii,[np.sqrt((np.sqrt(17)-1)/4)]*2+[np.sqrt((np.sqrt(17)+1)/4)]*2)
assert np.min(abs(np.polyval([2,1,0,-1,0],poles)))>.01
checks.append({'name':'ex31 no cancellation','max_error':0})
ck('q01 ordinary DTFT point',sum(3*.8**n),15)
ck('q02 finite Laurent',zsum([2,1,-1],np.array([-1,0,2]),1.2j),2*1.2j+1-(1.2j)**-2)
ck('q03 h samples',[-1/3,-4/3*2**-1],[-1/3,-2/3])
ck('q04 coefficients',[-.5+1.5,.6*(-.5)+.2*1.5],[1,0])
ck('q06 recurrence',lfilter([1,-1],[1,.5],np.r_[1.,np.zeros(3)]),[1,-1.5,.75,-.375])
ck('q07 repeated samples',(np.arange(3)+1)*.3**np.arange(3),[1,.6,.27])
ck('q08 growth sum',np.cumsum(1.2**np.arange(20)),(1.2**(np.arange(20)+1)-1)/.2)
ck('q10 energy',sum(abs((.5+.5j)**n)**2),2)
ck('q11 at canceled pole',zsum(3.**np.arange(4),np.arange(4),3),4)
ck('q12 abs sum',1+2*sum((1/3)**np.arange(1,100)),2)
ck('q13 selected samples',-(np.array([-3,-2,-1,0])+1)*2.**np.array([-3,-2,-1,0])*(np.array([-3,-2,-1,0])<=-2),[.25,.25,0,0])
ck('q14 nonproper',lfilter([1,2],[1,-.25],np.r_[1.,np.zeros(20)]),-8*np.r_[1.,np.zeros(20)]+9*.25**np.arange(21))
A,B,C=1/77,-16/7,36/11
ck('q15 coefficients sum',A+B+C,1)
for z in [.8+.3j,1.4+.3j]:
 F=1/((1-.25/z)*(1-2/z)*(1-3/z))
 ck('q15 rational '+str(z),A/(1-.25/z)+B/(1-2/z)+C/(1-3/z),F)
 ck('q15 independent two-sided sum '+str(z),zsum(A*.25**n,n,z)+zsum(-B*2.**left-C*3.**left,left,z),F)
nn=np.arange(-150,1)
ck('q16 simplified sequence',2.**nn*(-.5j)**(-nn),(4j)**nn)
ck('q16 boundary samples',[(4j)**0,(4j)**-1],[1,-.25j])
ck('q16 scaling',zsum(2.**nn*(-.5j)**(-nn),nn,1+.5j),1/(1+.25j*(1+.5j)))
ck('q17 shift derivative',zsum((n-1)*.5**(n-1)*(n>=1),n,1.3j),.5*(1.3j)**-2/(1-.5/(1.3j))**2)
ys=[];prev=4
for i in range(30):prev=.25*prev+(i==0);ys.append(prev)
ck('q18 nonzero initial',ys,2*.25**np.arange(30))
ck('q19 finite terminal numeric',1+.5**100,1)
ck('q20 stable inverse response',zsum(-2.**left,left,.7+.3j),1/(1-2/(.7+.3j)))
ck('q21 recursive FIR',lfilter([1,0,0,-1],[1,-1],np.r_[1.,np.zeros(30)]),np.r_[1.,1.,1.,np.zeros(28)])
# A left repeated pole convolution is a finite overlap; independent counting check.
for ni in [-8,-5,-2,-1]:
 kk=np.arange(ni+1,0)
 value=sum((-2.**kk)*(-2.**(ni-kk))) if ni<=-2 else 0
 ck('left repeated convolution '+str(ni),value,-(ni+1)*2.**ni if ni<=-2 else 0)
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,3,figsize=(12,4.4))
xx=np.linspace(-2.6,2.6,450);X,Y=np.meshgrid(xx,xx);R=np.sqrt(X*X+Y*Y)
for ax,title,mask in zip(axes,['左侧：|z| < 0.5','双侧：0.5 < |z| < 2','右侧：|z| > 2'],[R<.5,(R>.5)&(R<2),R>2]):
 ax.contourf(X,Y,mask.astype(float),levels=[.5,1.5],colors=['#b6dce8'])
 for rad,style,col in [(.5,'--','tab:red'),(2,'--','tab:red'),(1,':','black')]:ax.add_patch(plt.Circle((0,0),rad,fill=False,ls=style,color=col,lw=1))
 ax.plot([.5,2],[0,0],'rx',ms=9);ax.plot([0],[0],'o',mfc='white',mec='blue',ms=7)
 ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5)
 ax.set(aspect='equal',title=title,xlabel='Re z',ylabel='Im z',xlim=(-2.6,2.6),ylim=(-2.6,2.6))
fig.suptitle('例5-9：叉为极点；原点为二重零点；黑虚线为单位圆',fontsize=12)
fig.tight_layout();fig.savefig(root/'assets/05_ROC.png',dpi=160);plt.close(fig)
(root/'重写核验/05_结果.json').write_text(json.dumps({'chapter':'05','status':'PASS','checks':len(checks),'details':checks,'limit':'级数数值仅在ROC内取样；一般性证明另审；中文正文对照未完成'},ensure_ascii=False,indent=2))
print('PASS',len(checks))
