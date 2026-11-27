from pathlib import Path
import json
import numpy as np
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[1]
checks=[]
def ck(name,a,b,tol=1e-10):
 err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
 assert err<tol,(name,err)
 checks.append({'name':name,'max_error':err})
w=np.linspace(-np.pi,np.pi,8192,endpoint=False)
def ft(x,idx=None):
 if idx is None:idx=np.arange(len(x))
 return np.exp(-1j*np.outer(w,idx))@x
ck('ex07 direct sum',ft([1,1]),2*np.cos(w/2)*np.exp(-1j*w/2))
for a in [.5,-.5,.8]:
 n=np.arange(200)
 ck('ex08 geometric '+str(a),ft(a**n),1/(1-a*np.exp(-1j*w)))
ck('ex19 degenerate',np.sin(np.pi*np.arange(32)),np.zeros(32))
n=np.arange(24)
ck('ex20 combined',np.cos(np.pi*n/2)+np.cos(3*np.pi*n/2)+(-1.)**n,np.tile([3,-1,-1,-1],6))
for L in [4,5]:
 R=ft(np.ones(L)); denom=np.sin(w/2);mask=abs(denom)>1e-9
 ck('rectangle '+str(L),R[mask],np.exp(-1j*w[mask]*(L-1)/2)*np.sin(L*w[mask]/2)/denom[mask])
 ck('rectangle DC '+str(L),R[len(w)//2],L)
 ck('rectangle zeros '+str(L),[sum(np.exp(-1j*2*np.pi*k*np.arange(L)/L)) for k in range(1,L)],np.zeros(L-1))
ck('ex27 conjugate symmetry',ft([1j,0,-1j],[-1,0,1]),-2*np.sin(w))
ck('ex29 Parseval',np.mean(abs(1/(1-.5*np.exp(-1j*w)))**2),4/3)
n=np.arange(60)
x=np.cos(np.pi*n/2)
y=lfilter([1],[1,-.5],x)
formula=.8*np.cos(np.pi*n/2)+.4*np.sin(np.pi*n/2)+.2*.5**n
ck('ex30 full causal response',y,formula)
ck('ex30 first four',y[:4],[1,.5,-.75,-.375])
ck('ex32 echo magnitude',abs(1+.5*np.exp(-10j*w))**2,1.25+np.cos(10*w))
ck('q02 inverse',1/(-np.sqrt(3)+1j),(-np.sqrt(3)-1j)/4)
ck('q04 spectrum points',1-np.exp(-2j*np.array([0,np.pi/2,np.pi])),[0,2,0])
ck('q05 amplitudes',abs(1/(1+.5*np.exp(-1j*np.array([0,np.pi])))),[2/3,2])
ck('q08 difference',2*np.cos(np.pi*n/3)-2*np.cos(np.pi*(n-1)/3),2*np.cos(np.pi*n/3+np.pi/3))
ck('q09 energy',np.mean(abs(ft([1,-1]))**2),2)
ck('q13 ordered modulation',ft((1j**n)*.5**(n-1)*(n>=1)),np.exp(-1j*(w-np.pi/2))/(1-.5*np.exp(-1j*(w-np.pi/2))))
ck('q14 real asymmetric spectrum',ft([2+1j,3,2-1j],[-1,0,1]),3+4*np.cos(w)-2*np.sin(w))
ck('q15 periodic power',np.mean((1+3*np.cos(np.pi*np.arange(4)/2+np.pi/3))**2),5.5)
ck('q17 finite Parseval',np.mean(abs(ft([1,-2,0,1j]))**2),6)
ck('q17 derivative transform',ft(n*(1/3)**n),(np.exp(-1j*w)/3)/(1-np.exp(-1j*w)/3)**2)
y2=lfilter([1],[1,-.5],(-1.)**n)
ck('q18 transient',y2,2/3*(-1.)**n+1/3*.5**n)
ck('q18 threshold',np.flatnonzero(1/3*.5**n<.01)[0],6)
x3=1+2*np.cos(np.pi*n/2)+.2*(-1.)**n
y3=lfilter([.5,0,.5],[1],x3)
ck('q20 onset',y3[:2],[1.6,.4])
ck('q20 steady',y3[2:],1+.2*(-1.)**n[2:])
# Independently integrate bandstop inverse for q16, splitting each passband.
from scipy.integrate import quad
h=[]
for k in [0,1,2]:
 h.append((quad(lambda z:np.cos(z*k),0,np.pi/3)[0]+quad(lambda z:np.cos(z*k),2*np.pi/3,np.pi)[0])/np.pi)
ck('q16 bandstop inverse integral',h,[2/3,0,np.sqrt(3)/(2*np.pi)])
ck('q16 energy from bandwidth',(2*np.pi/3+2*(np.pi-2*np.pi/3))/(2*np.pi),2/3)
# Product/convolution/inner-product identities, using unrelated complex finite data.
r=np.array([1+2j,-.3,.8j,2]);t=np.array([-.4j,2,1,-.2j])
ck('convolution theorem',ft(np.convolve(r,t)),ft(r)*ft(t))
ck('cross Parseval',sum(r*np.conj(t)),np.mean(ft(r)*np.conj(ft(t))))
for omega in [.17,1.23]:
 theta=np.linspace(-np.pi,np.pi,1024,endpoint=False)
 R=np.exp(-1j*np.outer(theta,np.arange(4)))@r
 T=np.exp(-1j*np.outer(omega-theta,np.arange(4)))@t
 ck('periodic product '+str(omega),np.mean(R*T),sum(r*t*np.exp(-1j*omega*np.arange(4))))
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11})
fig,ax=plt.subplots(1,2,figsize=(11,4))
ni=np.arange(-20,21);hi=.5*np.sinc(.5*ni)
ax[0].stem(ni,hi);ax[0].set(xlabel='n（样本）',ylabel='h[n]',title='截止 π/2 的理想低通（显示有限区间）')
for M in [7,25]:
 kk=np.arange(-M,M+1);hh=.5*np.sinc(.5*kk)
 ax[1].plot(w/np.pi,(np.exp(-1j*np.outer(w,kk))@hh).real,label=f'截断至 ±{M}')
ax[1].plot(w/np.pi,(abs(w)<np.pi/2).astype(float),'k--',label='理想响应')
ax[1].set(xlabel='ω/π（ω 的单位 rad/sample）',ylabel='频率响应实部',title='跳变附近的振铃与端点半值');ax[1].legend()
fig.tight_layout();fig.savefig(root/'assets/04_理想低通.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(w/np.pi,abs((1+np.exp(-1j*w))/2),label='两点平均')
ax[0].plot(w/np.pi,abs(1-np.exp(-1j*w)),label='一阶差分')
ax[0].plot(w/np.pi,abs(1+.5*np.exp(-10j*w)),label='10点回声',alpha=.65)
ax[0].set(xlabel='ω/π',ylabel='幅度增益',title='系统对不同频率的作用');ax[0].legend()
ax[1].plot(n[:13],y[:13],'o-',label='开启后的实际输出')
ax[1].plot(n[:13],formula[:13]-.2*.5**n[:13],'s--',label='稳态项')
ax[1].set(xlabel='n（样本）',ylabel='输出',title='例4-30：缺失前史\n产生开启暂态');ax[1].legend()
fig.tight_layout();fig.savefig(root/'assets/04_频响与暂态.png',dpi=160);plt.close(fig)
result={'chapter':'04','checks':len(checks),'status':'PASS','details':checks,'limit':'数值检查不替代一般证明；线谱使用逆变换解析核对；中文正文对照未完成'}
(root/'重写核验/04_结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('PASS',len(checks))
