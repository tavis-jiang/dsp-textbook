from pathlib import Path
import json
import numpy as np
from scipy.signal import lfilter, correlate
r=Path(__file__).resolve().parent;checks=[]
def ck(name,a,b,tol=1e-10):
 e=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));assert e<tol,(name,e)
 checks.append({'项目':name,'最大误差':e})
def convdict(x,h):
 y={}
 for i,v in x.items():
  for j,w in h.items():y[i+j]=y.get(i+j,0)+v*w
 return y
ck('例3-1 有限贡献',[1,3,2],np.convolve([1,2],[1,1]))
ck('例3-3 有限卷积',[1,1,-1,-1],np.convolve([1,2,1],[1,-1]))
y=convdict({-1:1,0:2},{1:3,2:4});ck('例3-4 原点卷积',[y[n] for n in range(3)],[3,10,8])
ck('例3-5 阶跃有效区',np.convolve(np.ones(40),np.ones(40))[:40],np.arange(1,41))
ck('例3-6 指数阶跃',lfilter([1],[1,-.5],np.ones(30)),2*(1-.5**np.arange(1,31)))
ck('例3-7 串联',np.convolve([1,1],[1,-1]),[1,0,-1])
ck('例3-12 非零初值',lfilter([1],[1,-.5],np.ones(30),zi=[1])[0],2)
ck('例3-16 梯形',np.convolve(np.ones(3),np.ones(5)),[1,2,3,3,3,2,1])
ns=np.arange(-3,31);xx={k:2.**(-k) for k in range(50)};hh={k:1 for k in range(-1,5)}
y=convdict(xx,hh);form=np.array([0 if n< -1 else 2*(1-2.**(-(n+2))) if n<=4 else 63/32*2.**(-(n-4)) for n in ns])
ck('例3-17 分段式vs逐项独立卷积',[y.get(int(n),0) for n in ns],form)
yt=convdict({k:2.**(-k) for k in range(11)},hh)
first=next(n for n in range(-1,16) if y.get(n,0)!=yt.get(n,0));ck('例3-17 首次误差编号',first,10)
ck('例3-17 尾部值',[y[10],yt[10],y[11],yt[11]],[63/2048,62/2048,63/4096,60/4096])
for a,b in [(.5,.25),(.5,.5),(-.5,.2),(.5,0)]:
 n=np.arange(20);expected=(a**(n+1)-b**(n+1))/(a-b) if a!=b else (n+1)*a**n
 ck(f'例3-18 指数参数{a},{b}',np.convolve(a**n,b**n)[:20],expected)
n=np.arange(25);s=1-2.**(-(n+1));h=np.diff(np.r_[0,s]);ck('例3-19 阶跃辨识',h,2.**(-(n+1)));ck('例3-19 稀疏输出',np.convolve(h,[1,0,-2])[2:25],-7*2.**(-(n[2:]+1)))
x=np.r_[1.,np.zeros(20)];ck('例3-21 递归FIR',lfilter([.25,0,0,0,-.25],[1,-1],x),np.r_[np.full(4,.25),np.zeros(17)])
ck('例3-22 暂态特解',lfilter([1],[1,-.5],np.ones(25)),2-.5**n)
# Direct recursion with raw output history avoids matching closed-form algebra.
def recur2(x,a1,a2,ym1=0.,ym2=0.):
 out=[]
 for v in x:
  curr=v+a1*ym1+a2*ym2;out.append(curr);ym2,ym1=ym1,curr
 return out
ck('例3-23 二阶非零初值',recur2(np.ones(25),.75,-.125,1,-2),8/3-.5*.5**n-(1/6)*.25**n)
ck('例3-24 二重根',recur2(np.r_[1.,np.zeros(24)],1,-.25),(n+1)*.5**n)
ck('例3-25 共振',lfilter([1],[1,-.5],.5**n),(n+1)*.5**n)
ck('例3-26 FIR读图',[1,1,0,3,1,-2],np.convolve([1,2,0,-1],[1,-1,2]))
ck('例3-27 复自相关',correlate([1,1j],[1,1j]),[-1j,2,1j])
ck('例3-28 回波检测',correlate([0,0,2,-2,2,0,0],[1,-1,1]),[0,0,2,-4,6,-4,2,0,0])
ck('练习03-2',np.convolve([1,2,3],[1,1]),[1,3,5,3])
ck('练习03-6',lfilter([1],[1,.5],np.ones(25)),(1-(-.5)**(n+1))/1.5)
ck('练习03-7',lfilter([1],[1,.5],np.ones(3),zi=[-2])[0],[-1,1.5,.25])
ck('练习03-8',np.convolve([1,1],[1,-.5]),[1,.5,-.5])
ck('练习03-9',correlate([1,-1,2],[1,-1,2]),[2,-3,6,-3,2])
ck('练习03-11',np.convolve(np.ones(3),np.ones(4)),[1,2,3,3,2,1])
for K in [0,1,2,10,17]:
 yy=convdict({k:2.**(-k) for k in range(K+1)},hh)
 ck(f'练习03-12 K={K}首次差异',next(n for n in range(-1,K+6) if y.get(n,0)!=yy.get(n,0)),K)
ss=2-.5**n; hhq=np.diff(np.r_[0,ss]);ck('练习03-13',[1,1.5,.75,.375],np.convolve(hhq,[1,1])[:4])
ck('练习03-14 初态误差',lfilter([1/3,0,0,-1/3],[1,-1],np.ones(25),zi=[1,0,0])[0]-lfilter([1/3]*3,[1],np.ones(25)),1)
ck('练习03-15 二阶零初值',recur2(np.ones(25),.75,-.125),8/3-2*.5**n+1/3*.25**n)
ck('练习03-15 前四点',recur2(np.ones(4),.75,-.125),[1,7/4,35/16,155/64])
for a in [0.,.3,-.5,1.,-1.,1.1]:ck(f'练习03-16 a={a}',recur2(np.r_[1.,np.zeros(24)],2*a,-a*a),(n+1)*a**n,1e-8)
ck('练习03-17 非零态共振',lfilter([1],[1,-.5],.5**n,zi=[1])[0],(n+2)*.5**n)
ck('练习03-18 复回波',correlate([0,0,0,-2,-2j],[1,1j]),[0,0,0,2j,-4,-2j])
for a in [.5,2]:ck(f'练习03-19 逆系统{a}',lfilter([1],[1,a],np.r_[1.,np.zeros(24)]),(-a)**n)
ck('练习03-20 因果平均阶跃',lfilter([1/3]*3,[1],np.ones(5)),[1/3,2/3,1,1,1])
res={'date':'2026-11-27','status':'PASS','count':len(checks),'checks':checks,'limits':'一般证明、原书对照、教学先修及参数全范围另审；数值样本不替代证明。'}
(r/'03_结果.json').write_text(json.dumps(res,ensure_ascii=False,indent=2));print('PASS',len(checks))
