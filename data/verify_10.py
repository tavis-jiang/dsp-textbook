from pathlib import Path
import re,json
import numpy as np
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];s=(r/'10_系统的实现结构.md').read_text();ns={}
for code in re.findall(r'```python\n(.*?)```',s,re.S):exec(code,ns)
d2=ns['direct2'];t2=ns['transposed2'];checks=[]
def ck(name,a,b,tol=1e-10):
 a=np.asarray(a);b=np.asarray(b);err=float(np.max(abs(a-b))) if a.size else 0
 assert a.shape==b.shape or a.size==1 or b.size==1,(name,a.shape,b.shape)
 assert err<tol,(name,a,b,err)
 checks.append({'name':name,'max_abs_error':err})
def direct1(x,b,a):
 y=[]
 for n in range(len(x)):
  y.append((sum(b[k]*x[n-k] for k in range(min(n+1,len(b))))-sum(a[k]*y[n-k] for k in range(1,min(n+1,len(a)))))/a[0])
 return np.array(y)
def poly(k):
 a=np.array([1.])
 for km in k:a=np.r_[a,0]+km*np.r_[0,a[::-1]]
 return a
def lat(x,k,inverse=False):
 M=len(k);old=np.zeros(M);out=[]
 for xn in x:
  new=np.zeros(M)
  if not inverse:
   f=xn
   for m,km in enumerate(k):
    new[m]=f if m==0 else b
    b=km*f+old[m];f=f+km*old[m]
  else:
   f=xn
   for m in range(M-1,-1,-1):
    f=f-k[m]*old[m]
    if m+1<M:new[m+1]=k[m]*f+old[m]
   if M:new[0]=f
  old=new;out.append(f)
 return np.array(out)
def rnd(v,d=1/8):return np.sign(v)*np.floor(abs(v)/d+.5)*d
def wrap(v,W,F):
 n=int(round(v*2**F));return ((n+2**(W-1))%2**W-2**(W-1))/2**F
def tail(a,init,d=1/8,rule='away',N=12):
 y=init;out=[]
 for _ in range(N):
  v=a*y
  y=rnd(v,d) if rule=='away' else (np.round(v/d)*d if rule=='even' else np.trunc(v/d)*d)
  out.append(y)
 return np.array(out)
x=np.r_[1.,np.zeros(15)];b=[1,.5];a=[1,-.75,.125]
ck('ex1',d2(x,[1,.5],[1])[:3],[1,.5,0]);ck('ex2',d2(x,[1],[1,-.5]),.5**np.arange(16))
ck('ex3/5冲激',d2(x,b,a)[:3],[1,1.25,.8125]);ck('ex4归一',d2(x,[2,1],[2,-1]),d2(x,[1,.5],[1,-.5]));ck('ex5状态',d2(x,[1],a)[:3],[1,.75,.4375]);ck('ex6DC',[.01/.01,1/.01],[1,100])
ck('ex8FIR转置',t2(x,[1,2,3],[1])[:4],[1,2,3,0]);ck('ex9级联',d2(d2(x,[1,.5],[1,-.5]),[1],[1,-.25]),d2(x,b,a));ck('ex10根',np.sort_complex(np.roots([1,-.8,.64])),np.sort_complex(.8*np.exp(1j*np.array([-1,1])*np.pi/3)))
ck('ex11并联',4*.5**np.arange(16)-3*.25**np.arange(16),d2(x,b,a));ck('ex12直接项',-2*x+3*.5**np.arange(16),d2(x,[1,1],[1,-.5]));ck('ex15边界根',np.roots([1,-1]),[1]);ck('ex16极限环',tail(.5,1,d=1),[1]*12)
# 节点算法独立于整体传递函数
state_v=state_t=0;node=[]
for xn in x[:6]:
 d=state_v;t=3*d;rr=6*state_t-d;v=xn+rr;y=2*v+state_v+t
 node.append(y);state_v=v;state_t=t
ck('ex17节点和总递推',node,direct1(x[:6],[2,4],[1,1,-18]));ck('ex17前三点',node[:3],[2,2,34])
w=np.exp(-1j*np.linspace(0,np.pi,300));ck('ex18形式全通',abs((-3+w)/(1-3*w)),np.ones(300));ck('ex19代数环',1/(1-.5),2)
ck('ex20资源',[5+2,max(5,2),3+3,max(3,3)],[7,5,6,3]);ww=2.**np.arange(12);ck('ex21相消',ww-2*np.r_[0,ww[:-1]],np.r_[1,np.zeros(11)]);ck('ex21扰动',(ww-1.99*np.r_[0,ww[:-1]])[1:],.01*2**np.arange(11))
state=np.zeros(2);states=[];ys=[]
for xn in [1,0,0]:
 y=xn+state[0];state=np.array([.5*xn+.75*y+state[1],-.125*y]);ys.append(y);states.append(state)
ck('ex22状态',states,[[1.25,-.125],[.8125,-.15625],[.453125,-.1015625]])
# 非零状态映射，多个未来输入验证
for u,v in [(1,2),(2,-1),(-.3,.7)]:
 ds=np.array([u,v]);ts=np.array([1.25*u-.125*v,-.125*u-.0625*v]);yd=[];yt=[]
 for xn in [.4,-.7,0,1,0]:
  ww=xn+.75*ds[0]-.125*ds[1];yy=ww+.5*ds[0];ds=np.array([ww,ds[0]]);yd.append(yy)
  yy=xn+ts[0];ts=np.array([.5*xn+.75*yy+ts[1],-.125*yy]);yt.append(yy)
 ck('ex22非零映射'+str((u,v)),yd,yt)
ck('ex23分母',np.convolve([1,-.5],[1,-.6,.36]),[1,-1.1,.66,-.18]);ck('ex23SOS',d2(d2(x,[1,1],[1,-.5]),[1,0,1],[1,-.6,.36]),direct1(x,[1,1,1,1],[1,-1.1,.66,-.18]));ck('ex24噪声',[.01**2+1,100**2+1],[1.0001,10001]);ck('ex25重根',d2(x,[1],[1,-1,.25]),(np.arange(16)+1)*.5**np.arange(16))
ck('ex27反转乘积',np.convolve([1,-.5,.25],[.25,-.5,1]),[.25,-.625,1.3125,-.625,.25]);ck('ex28格型',poly([.25,.5,1/3]),[1,13/24,5/8,1/3]);ck('ex28负延迟标签',poly([.25,.5,1/3])*np.array([1,-1,1,-1]),[1,-13/24,5/8,-1/3]);ck('ex29降阶',(.6-.2*.6)/(1-.2**2),.5);ck('ex30IIR',lat(x,[.5,.2],True)[:4],[1,-.6,.16,.024])
ck('ex31舍入',[rnd(-.3),np.trunc(-.3*8)/8,np.floor(-.3*8)/8],[-.25,-.25,-.375]);ck('ex31回绕',wrap(1.25,4,3),-.75);ck('ex32模加',wrap(wrap(10,4,0)-3,4,0),7);ck('ex33根',np.sort(np.roots([1,-1.8,.8])),[.8,1]);ck('ex34FIR界',31/2048,.01513671875)
ck('ex35噪声',[2/.75,.25**2/.75+1,2**2/.75+1],[8/3,13/12,19/3]);ck('ex36卷积',np.convolve([1,1],[1,1]),[1,2,1]);ck('ex36能量',sum(np.convolve([1,1],[1,1])**2),6)
ck('ex37正环',tail(.5,7/8)[:6],[.5,.25,.125,.125,.125,.125]);ck('ex37负环',tail(-.5,7/8)[:6],[-.5,.25,-.125,.125,-.125,.125]);ck('ex37向偶数',tail(.5,7/8,rule='even')[:6],[.5,.25,.125,0,0,0])
s1,s2=.75,-.75;ov=[]
for _ in range(10):
 y=wrap(rnd(.75*s1)+rnd(-.75*s2),4,3);ov.append(y);s2=s1;s1=y
ck('ex38回绕周期',ov,[-.75,.75]*5);ck('ex38理想极点模',abs(np.roots([1,-.75,.75])),[np.sqrt(.75)]*2)
# 练习逐项数值与实现
bb=[1,-.3,.2];aa=[1,.4,-.1];ck('q1/2',d2(x,bb,aa)[:3],[1,-.7,.58]);ck('q3并联',2*.5**np.arange(16)-.25**np.arange(16),d2(x,[1],a));ck('q4折叠',np.convolve([1,2,0],[1,3,4,3,1]),[1,5,10,11,7,2,0]);ck('q5',t2([1,2,0,0],[1,-1,2],[1]),[1,1,0,4]);ck('q6',[.02/.02,1/.02],[1,50]);ck('q8格型',poly([.2,-.5]),[1,.1,-.5]);ck('q9节点',d2(x,[2,-1],[1,-.4])[:3],[2,-.2,-.08]);ck('q9不稳',d2(x,[2,-1],[1,-2])[:3],[2,3,6]);ck('q10增益',2/(1-2*.25),4);ck('q11计数',[4+1,max(4,1),4+1+1,4+1],[5,4,6,5])
ck('q12扰动',d2(x,[1,-1.19],[1,-1.2])[1:],.01*1.2**np.arange(15));ck('q13转置冲激',t2(x,[1,-.5,.25],[1,-.4,.1])[:3],[1,-.1,.11]);ck('q14状态',[1.25*2+.125,-.125*2+.0625],[2.625,-.1875]);ck('q15SOS',np.convolve([1,-.3],[1,0,.49]),[1,-.3,.49,-.147]);ck('q16并联',(-4*x+5*.5**np.arange(16))[:2],[1,2.5]);ck('q18格型',poly([.2,.3,-.4]),[1,.14,.196,-.4]);ck('q19根',np.sort(np.roots([1,.3,-.4])),[-.8,.5]);ck('q20逆格型',lat(x,[.5,-.4],True)[:4],[1,-.3,.49,-.267]);ck('q21格式',[rnd(-.2),np.trunc(-.2*8)/8,np.floor(-.2*8)/8,wrap(2.25,5,3)],[-.25,-.125,-.25,-1.75]);ck('q22原根',np.sort(np.roots([1,-1.7,.72])),[.8,.9]);ck('q22量化根',np.sort(np.roots([1,-1.7,.7])),[.7,1]);ck('q23量化',np.round(np.array([.13,.26,.13])*10)/10,[.1,.3,.1]);ck('q24上界',17/8192,.0020751953125);ck('q25方差',1/.75+4,16/3);ck('q26卷积能量',sum(np.convolve([1,1,1],[1,1,1])**2),19);ck('q27环',tail(-.5,1,d=.25)[:6],[-.5,.25,-.25,.25,-.25,.25]);ck('q27截断',tail(-.5,1,d=.25,rule='trunc')[:6],[-.5,.25,0,0,0,0]);ck('q28噪声',[.1**2+1,10**2+1],[1.01,101]);ck('q29正确冲激',d2(x,[2,1],[2,-1])[:2],[1,1])
# 不把正文算法当自己的参考；DFI直接递推、SciPy交叉，复数/不同阶/纯增益/非归一
rng=np.random.default_rng(20261127)
for bb,aa in [([2],[4]),([0,0,0,1],[1]),([1],[1,-.5]),([1,2,3,4],[2,-.8,.2]),([1,.5],[1,-.75,.125]),([1j,2],[1,.3j,.1])]:
 xx=rng.normal(size=51)+1j*rng.normal(size=51)
 for name,f in [('DFII',d2),('TDFII',t2)]:ck('正文代码'+name+str((bb,aa)),f(xx.tolist(),bb,aa),direct1(xx,bb,aa))
 ck('独立DFI vs scipy'+str((bb,aa)),direct1(xx,bb,aa),lfilter(bb,aa,xx))
for f in [d2,t2]:
 for bb,aa in [([], [1]),([1],[]),([1],[0])]:
  try:f([1],bb,aa)
  except ValueError:ck('拒绝非法系数'+f.__name__+str((bb,aa)),1,1)
  else:raise AssertionError('未拒绝非法输入')
for k in [[.25,.5,1/3],[.5,.2],[.2,.3,-.4],[-.8,.6,.7,-.3]]:
 xx=rng.normal(size=61);ap=poly(k)
 ck('格型FIRvs卷积'+str(k),lat(xx,k),np.convolve(xx,ap)[:len(xx)])
 ck('逆格型vs递推'+str(k),lat(xx,k,True),direct1(xx,[1],ap))
 ck('FIR接逆格型恢复'+str(k),lat(lat(xx,k),k,True),xx)
 assert np.max(abs(np.roots(ap)))<1
# 四类折叠对任意输入
for h in [[1,2,3,2,1],[1,2,2,1],[1,2,0,-2,-1],[1,2,-2,-1]]:
 xx=rng.normal(size=21);L=len(h);M=L-1;ys=[]
 def xv(n):return xx[n] if 0<=n<len(xx) else 0
 sign=1 if h==h[::-1] else -1
 for n in range(len(xx)+M):
  y=sum(h[k]*(xv(n-k)+sign*xv(n-M+k)) for k in range(L//2))
  if L%2:y+=h[L//2]*xv(n-L//2)
  ys.append(y)
 ck('四类折叠'+str(h),ys,np.convolve(xx,h))
# 仅单源理论能量，不以随机估计代替精确式
ck('噪声冲激能量',sum((.5**np.arange(200))**2),4/3)
# 原书370因子从根展开校验，避免照抄错误系数
z=.5*np.exp(1j*np.pi/3);roots=[z,z.conjugate(),1/z,1/z.conjugate()];c=-2*np.real(z+1/z);d=abs(z)**2+abs(z)**-2+4*np.cos(np.pi/3)**2
ck('370四根正确展开',np.poly(roots).real,[1,c,d,c,1]);ck('370四阶中项等价写法',d,2+abs(z+1/z)**2)
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
n=np.arange(11);axs[0].semilogy(n,2.**n,'o-',label='internal w[n]');axs[0].plot(n[0],1,'s',label='external y[0]=1; y[n>0]=0');axs[0].set_title('外部相消，内部仍增长',fontproperties=font)
for rule,label in [('away','ties away from zero'),('even','ties to even')]:axs[1].step(np.arange(12),tail(.5,7/8,rule=rule),where='mid',label=label)
axs[1].set_title('同一稳定系数，不同舍入尾巴',fontproperties=font)
for ax in axs:ax.set_xlabel('n');ax.grid(alpha=.25);ax.legend(fontsize=9)
fig.savefig(r/'assets/10_内部状态与极限环.png',dpi=160);plt.close(fig)
(r/'重写核验/verify_10结果.json').write_text(json.dumps({'status':'PASS','count':len(checks),'checks':checks,'scope':'实际执行正文代码；状态/格型/量化算法与独立递推及卷积交叉；不替代一般证明'},ensure_ascii=False,indent=2)+'\n')
print('PASS',len(checks),'最大误差',max(x['max_abs_error'] for x in checks))
