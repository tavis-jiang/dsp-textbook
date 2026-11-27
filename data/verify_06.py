from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1]; checks=[]
def check(name,a,b,atol=1e-9):
 a=np.asarray(a);b=np.asarray(b);err=float(np.max(np.abs(a-b)));ok=bool(np.allclose(a,b,atol=atol,rtol=1e-9));checks.append(dict(name=name,passed=ok,max_error=err));assert ok,(name,a,b,err)
n=np.arange(-40,41);pi=np.pi
check('700Hz别名',np.cos(2*pi*700*n/1000),np.cos(2*pi*300*n/1000))
check('临界正弦',np.sin(pi*n),0)
check('1300Hz别名',np.cos(2*pi*1300*n/2000),np.cos(.7*pi*n))
check('余弦抽2',np.cos(.6*pi*2*n),np.cos(.8*pi*n))
check('练习04抽2',np.cos(.7*pi*2*n),np.cos(.6*pi*n))
for om in [0,.5,7]:
 a=.3;val=quad(lambda t:np.cos(om*t),-a,a)[0];check(f'矩形CTFT {om}',val,2*a*np.sinc(om*a/pi))
# 独立以DTFT定义检查上下采样公式，含非零原点
rng=np.random.default_rng(6);ind=np.arange(-7,15);x=rng.normal(size=len(ind))+1j*rng.normal(size=len(ind));w=np.linspace(-pi,pi,201)
def dtft(v,k,omega):return np.exp(-1j*np.outer(omega,k))@v
for D in [2,3,4]:
 mask=(ind%D==0);actual=dtft(x[mask],ind[mask]//D,w)
 predicted=sum(dtft(x,ind,(w-2*pi*k)/D) for k in range(D))/D
 check(f'抽取公式D={D}',actual,predicted)
for I in [2,3,5]:check(f'插零公式I={I}',dtft(x,I*ind,w),dtft(x,ind,I*w))
wrap=lambda w:(w+pi)%(2*pi)-pi
rect=lambda w,c:(np.abs(wrap(w))<c).astype(float)
for v,out in [(0,1/3),(.9*pi,2/3),(-.9*pi,2/3)]:check(f'例23 {v}',sum(rect(np.array(v-2*pi*k)/3,pi/2) for k in range(3))/3,out)
for v,out in [(0,.5),(.8*pi,1),(-.8*pi,1)]:check(f'练习16 {v}',sum(rect(np.array(v-2*pi*k)/2,3*pi/4) for k in range(2))/2,out)
check('sinc重建例22',np.sinc(.5)+2*np.sinc(-.5),6/pi)
check('sinc重建练习13',2*np.sinc(.5)-np.sinc(-.5),2/pi)
check('分数延时样本',np.sinc(np.array([-1,0,1,2])-.5),[-2/(3*pi),2/pi,2/pi,-2/(3*pi)])
check('练习14样本',np.sinc(np.array([0,1])-.25),[2*np.sqrt(2)/pi,2*np.sqrt(2)/(3*pi)])
# 逆积分与核的一般式
for k in [-2,-1,0,1,2]:
 check(f'分数延时逆积分{k}',quad(lambda w:np.cos(w*(k-.3)),-pi,pi)[0]/(2*pi),np.sinc(k-.3))
 if k:check(f'微分器逆积分{k}',quad(lambda w:-w*np.sin(w*k),-pi,pi)[0]/(2*pi),(-1.)**k/k)
check('线性插值例25',[(1+np.cos(.8*pi))/2,np.cos(.4*pi)],[.09549150281252627,.30901699437494745])
check('线性插值练习17',[(1+np.cos(.6*pi))/2,np.cos(.3*pi)],[.3454915028125263,.5877852522924731])
for I in [2,3,5]:
 k=np.arange(-I,I+1);h=1-np.abs(k)/I
 ww=np.linspace(.001,pi-.001,300)
 check(f'线性核频响I={I}',dtft(h,k,ww),(np.sin(I*ww/2)/np.sin(ww/2))**2/I)
check('例26谱面积',6*.2*pi/(2*pi),2*.6*pi/(2*pi))
check('例27谱面积',4/3*1.5*pi/(2*pi),1)
h=np.array([1,2,3,4]);xx=np.array([1,2,3,4]);check('例28全卷积',np.convolve(h,xx),[1,4,10,20,25,24,16]);check('例28抽取',np.convolve(h,xx)[::2],[1,10,25,16])
h=np.array([1,-1,2,0,3,4]);xx=np.array([1,2,1,-1]);check('练习20全卷积',np.convolve(h,xx),[1,1,1,2,6,8,11,1,-4]);check('练习20抽取',np.convolve(h,xx)[::3],[1,2,11])
# 多相和原始滤波路径逐点独立计算
for D in [2,3,4]:
 xx=rng.normal(size=19);h=rng.normal(size=11);direct=np.convolve(xx,h)[::D]
 def at(i):return xx[i] if 0<=i<len(xx) else 0
 poly=[sum(h[D*q+r0]*at(D*(j-q)-r0) for r0 in range(D) for q in range((len(h)-r0+D-1)//D)) for j in range(len(direct))]
 check(f'多相抽取D={D}',poly,direct)
for I in [2,3]:
 xx=np.array([1.,-2,3]);h=np.arange(1.,8);u=np.zeros((len(xx)-1)*I+1);u[::I]=xx;direct=np.convolve(u,h)
 poly=np.zeros_like(direct)
 for rr in range(I):
  vals=np.convolve(xx,h[rr::I]);poly[rr::I]=vals[:len(poly[rr::I])]
 check(f'多相插值I={I}',poly,direct)
check('例30逆变换',np.array([[1,1],[1,-1]])@ (np.array([[1,1],[1,-1]])@np.array([3,1])/np.sqrt(2))/np.sqrt(2),[3,1])
check('码率例31',24000*24,576000);check('码率练习23',16000*16,256000)
check('量化8位步长',2/256,1/128);check('量化8位方差',(2/256)**2/12,1/196608)
for d in [.01,.1,2/8192]:check(f'量化误差积分{d}',quad(lambda e:e*e/d,-d/2,d/2)[0],d*d/12)
check('例33位数',np.ceil(np.log2(2000)),11);check('练习24位数',np.ceil(np.log2(5000)),13)
check('例33SQNR',10*np.log10((2/4)**2/((4/2048)**2/12)),58.9566,atol=5e-5)
check('练习24SQNR',10*np.log10((1/4)**2/((2/8192)**2/12)),70.9978,atol=5e-5)
check('压扩精确点',np.log(1+15*.2)/np.log(16),.5)
print('压扩例35实际值',(16**.48-1)/15)
check('压扩练习25',(16**.2-1)/15,.04940674177281655,atol=1e-7)
code=np.array([[3,1,2,3],[1,3,1,4],[4,3,4,1],[2,1,2,3]]);check('课件VQ44',np.sum((code-[4,3,2,3])**2,axis=1),[5,11,8,8])
check('练习26VQ',np.sum((np.array([[0,0],[1,1],[2,2],[2,3]])-[1,2])**2,axis=1),[5,1,1,2])
check('保持例37',np.sinc(.25),2*np.sqrt(2)/pi)
for R in [4,8,16]:
 exact=2/pi*(pi/R-np.sin(pi/R));integ=quad(lambda w:4*np.sin(w/2)**2,-pi/R,pi/R)[0]/(2*pi)
 check(f'噪声整形积分R={R}',exact,integ)
check('练习29边缘',1000*(1-125/600),2375/3)
check('练习29抽4边缘',1000*(1-125/600)/4,2375/12)
check('原卷B支撑',2*.4*pi,.8*pi);check('原卷B边缘',1000*(1-200/800)/2,375)
# 原创图：同源三角谱，两条处理链，全部刻度使用当前节点单位
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');plt.rcParams['font.family']=font.get_name()
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
f=np.linspace(-1500,1500,3001);tri=lambda f:np.maximum(1-np.abs(f)/800,0)
axs[0,0].plot(f,tri(f));axs[0,0].set(title='原模拟频谱',xlabel='f / Hz',ylabel='谱值');axs[0,0].set_xticks([-800,0,800])
v=np.linspace(-1,1,2001);fs=1000;xx=fs*sum(tri(v*fs/2-k*fs) for k in [-2,-1,0,1,2]);axs[0,1].plot(v,xx);axs[0,1].axvspan(-.4,.4,alpha=.15,color='green');axs[0,1].set(title='采样后：绿色部分无污染',xlabel='ω / π',ylabel='DTFT谱值')
A=np.where(np.abs(v)<.75,1000*(1-np.abs(v*500)/800),0);B=np.where(np.abs(v)<.4,1000*(1-np.abs(v*500)/800),0)
axs[1,0].plot(v,A,label='采样前低通至375 Hz');axs[1,0].plot(v,B,label='先采样后截至200 Hz');axs[1,0].set(title='预滤波位置决定能保留的带宽',xlabel='ω / π',ylabel='DTFT谱值');axs[1,0].legend()
out=np.where(np.abs(v)<.8,500*(1-np.abs(v*250)/800),0);axs[1,1].plot(v,out);axs[1,1].set(title='200 Hz带宽再抽2：输出500 Hz采样率',xlabel='ω / π',ylabel='输出DTFT谱值')
for ax in axs.flat:ax.grid(alpha=.25)
fig.savefig(r/'assets/06_完整采样链.png',dpi=145);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained');t=np.linspace(0,3,601);x=np.array([1,-.5,.8]);axs[0].plot(t,sum(x[k]*((t>=k)&(t<k+1)) for k in range(3)),label='零阶保持');axs[0].plot(t,sum(x[k]*np.sinc(t-k) for k in range(3)),label='sinc（其余样本设0）');axs[0].scatter(np.arange(3),x);axs[0].set(xlabel='t / Ts',ylabel='幅值',title='经过同样样本不等于同一曲线');axs[0].legend()
w=np.linspace(-pi,pi,1001);axs[1].plot(w/pi,np.ones_like(w),label='白量化噪声');axs[1].plot(w/pi,4*np.sin(w/2)**2,label='一阶整形');axs[1].axvspan(-1/8,1/8,alpha=.15,color='green');axs[1].set(xlabel='ω / π',ylabel='功率谱 / 原噪声功率',title='总噪声增加，低频带内噪声减少');axs[1].legend()
for ax in axs:ax.grid(alpha=.25)
fig.savefig(r/'assets/06_保持与噪声.png',dpi=145);plt.close(fig)
report=dict(date='2026-11-27',passed=sum(c['passed'] for c in checks),checks=checks)
(r/'重写核验/06_结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks))
