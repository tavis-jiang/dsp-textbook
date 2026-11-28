"""Independent numerical checks for 24 Chinese second/third-edition problems.
No textbook answer key is used. Analytic proofs/conditions remain in Markdown.
"""
from pathlib import Path
from math import factorial
import json
import numpy as np
from scipy import signal, integrate
checks=[]
def ck(name,a,b,tol=1e-10):
    err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    assert err<tol,(name,err,tol)
    checks.append({'name':name,'max_abs_error':err,'tolerance':tol})
def yes(name,test):
    assert bool(test),name
    checks.append({'name':name,'passed':True})
w=np.linspace(.001,np.pi-.001,701);q=np.exp(-1j*w)
# 1-22: finite witness and boundedness examples.
y=lambda x,n:x(n*n)
x=lambda n:float(n==3)
yes('1-22d time variance witness',y(lambda n:x(n-1),2)!=y(x,1))
ck('1-22f zero input nonlinearity',np.exp(abs(0)),1)
# Infinite sum truncated far beyond required precision, then finite differences.
a=1.7;ns=np.arange(-8,9)
s=np.array([np.sum(a**np.arange(-150,min(int(n),0)+1,dtype=float)) for n in ns])
ck('1-26 left exponential step sum',s,a**(np.minimum(ns,0)+1)/(a-1))
ck('1-26 step difference',np.diff(s),np.where(ns[1:]<=0,a**ns[1:],0))
ns=np.arange(-2,5);vec=lambda d:np.array([d.get(int(n),0) for n in ns],float)
x1=vec({-1:-2,0:1,1:-2});x2=vec({-1:-2,0:1});x3=vec({0:2,1:1})
y1=vec({-1:-1,0:2,1:3,3:1});y2=vec({-1:-1,0:1,1:-1,3:-1});y3=vec({-2:2,-1:1,0:-3,1:1,2:2})
ck('1-29 input delta reconstruction',.25*(x1-x2)+.5*x3,vec({0:1}))
h=.25*(y1-y2)+.5*y3;ck('1-29 output combination',h,[1,.5,-1.25,1.5,1,.5,0])
yes('1-29 not time invariant',(-.5*(y1-y2))[2]!=h[1])
n=np.arange(80);h=.2**n+np.where(n>=2,.5*.2**(n-2),0)
ck('1-31 recursion versus convolution',signal.lfilter([1,0,.5],[1,-.2],np.eye(1,80)[0]),h)
ck('1-31 l1 sum',h.sum(),1.875)
# 2-19 cancellation checked away from removable singularities.
z=1.4*np.exp(1j*w);qz=1/z
ck('2-19 reduced rational function',(1-qz*qz/4)/((1+qz*qz/9)*(1-qz/2)*(1+2*qz/3)),(1+qz/2)/((1+qz*qz/9)*(1+2*qz/3)))
poles=np.roots([1,2/3,1/9,2/27]);ck('2-19 pole radii',np.sort(abs(poles)),[1/3,1/3,2/3])
imp=np.r_[1.,np.zeros(18)]
ck('2-23a long division',signal.lfilter([1],[1,0,0,-.5],imp),np.array([.5**(n//3) if n%3==0 else 0 for n in range(19)]))
ck('2-23b long division',signal.lfilter([1,-1/3],[1,1/3],imp),np.r_[1.,2*(-1/3.)**np.arange(1,19)])
n=np.arange(19);ck('2-23c long division',signal.lfilter([0,1],[1,-4,4],imp),n*2.**(n-1),1e-8)
for a in [.4,-.7,.3+.4j]:
    z=1.6+.3j;ns=np.arange(200);qa=a/z
    ck(f'2-27b weighted series {a}',np.sum(ns**2*(a/z)**ns),qa*(1+qa)/(1-qa)**3)
z=1.7+.2j;n=np.arange(250);ck('2-27c shifted series',np.sum(np.maximum(n-1,0)**2*z**(-n)),z**-2*(1+1/z)/(1-1/z)**3)
ck('2-27d convolution',np.convolve([1,4,9],[1,1,1,1]),[1,5,14,14,13,9])
sinseries=np.zeros(12)
for k in range(6):sinseries[2*k+1]=(-1.)**k/factorial(2*k+1)
g=np.convolve(sinseries,[1,2,3]);ck('2-28 coefficient',g[11],329/factorial(11),1e-18)
# Sampling: a compact triangular CT spectrum permits an exact inverse sinc^2.
# Xc(Ω)=max(1-|Ω|/Ωb,0), xc(t)=Ωb/(2π)*sinc(Ωb*t/(2π))^2.
Om=2*np.pi*5000;T=1/5000;n=np.arange(-150000,150001)
xc=Om/(2*np.pi)*np.sinc(Om*n*T/(2*np.pi))**2
ck('5-25 corrected integral scale',T*xc.sum(),1,2e-6)
yes('5-25 unscaled sum not integral',abs(xc.sum()-1)>1000)
wc=.3*np.pi;T=1/20000
ck('5-26 digital cutoff',2*np.pi*3000*T,wc)
ck('5-26 passband alias boundary',(2*np.pi-wc)/(2*np.pi*T),17000)
# First spectral copy does not intersect open passband at ΩN=17kHz.
yes('5-26 replica lower edge equals cutoff',abs((20000-17000)-3000)<1e-9)
ck('5-27 notch',1-np.exp(-1j*np.pi/3)+np.exp(-2j*np.pi/3),0)
ck('5-27 physical frequency',(np.pi/3)/(2*np.pi/300),50)
# At all plotted interior frequencies, apply up/down formulas independently.
u=np.linspace(-.999,.999,301);tri=lambda t:np.maximum(1-abs(t),0)
X=lambda t:tri(((t+1)%2)-1)
Ya=np.where(abs(u)<.5,2*X(2*u),0);ck('5-29a interpolation spectrum',Ya,2*tri(2*u))
W=lambda t:np.where(abs(((t+1)%2)-1)<.5,X(t),0)
Yb=.5*(W(u/2)+W(u/2+1));ck('5-29b decimation spectrum',Yb,.5*(1-abs(u)/2))
ck('5-29b edge inner limit',.5*(1-1/2),.25)
# 4-32 hold samples; 4-35 allpass and phase compensation.
L=4;xin=np.zeros(24);xin[::L]=[1,2,-1,0,3,2]
ck('4-32 repeat each sample',np.convolve(xin,np.ones(L))[:24],np.repeat(xin[::L],L))
P=np.array([1,.1,.01]);Q=P[::-1];pq=np.polynomial.polynomial.polyval(q,P);qq=np.polynomial.polynomial.polyval(q,Q)
ck('4-35 unit magnitude',abs(qq/pq),np.ones_like(w))
ck('4-35 convolution coefficients',np.convolve(P,Q),[.01,.101,1.0101,.101,.01])
ck('4-35 dephased positive spectrum',pq*qq*np.exp(2j*w),abs(pq)**2)
for a,b in [(1,3),(3,1)]:
    coeff=np.array([a,b,0,-b,-a]);v=np.exp(-1j*np.outer(w,np.arange(5)))@coeff
    ck(f'4-36 spectral identity {a},{b}',v,1j*np.exp(-2j*w)*2*np.sin(w)*(2*a*np.cos(w)+b))
    ck(f'4-36 energy {a},{b}',coeff@coeff,20);ck(f'4-36 cumulative n2 {a},{b}',coeff[:3].sum(),4)
yes('4-36 only first candidate preserves phase',np.min(2*np.cos(w)+3)>0 and np.min(6*np.cos(w)+1)<0)
for n in range(-5,6):
    hnum=(integrate.quad(lambda v:np.real(1j*np.exp(1j*v*n)),-np.pi,0)[0]+integrate.quad(lambda v:np.real(-1j*np.exp(1j*v*n)),0,np.pi)[0])/(2*np.pi)
    ck(f'4-37 inverse integral n={n}',hnum,0 if n==0 else (1-np.cos(np.pi*n))/(np.pi*n))
ck('4-37 positive-only analytic combination',1+1j*np.array([-1j,1j]),[2,0])
# Independently expanded sections, arbitrary-signal implementations.
factors=[[1,2,1],[1,0,1],[1,1,2],[2,1,1]];coef=np.array([1.])
for f in factors:coef=np.convolve(coef,f)
A=[1,2,2,2,1];B=[2,3,6,3,2];ck('9-18 fourth-order sections',np.convolve(A,B),coef)
ck('9-18 whole symmetry',coef,coef[::-1])
rng=np.random.default_rng(261127);x=rng.normal(size=100)
def fold(x,c):
    padded=np.pad(x,(4,0));return np.array([c[0]*(padded[n+4]+padded[n])+c[1]*(padded[n+3]+padded[n+1])+c[2]*padded[n+2] for n in range(len(x))])
ck('9-18 folded cascade',fold(fold(x,[1,2,2]),[2,3,6]),signal.lfilter(coef,[1],x))
p=np.roots([1,-1.01,.99]);ck('9-19 original radii',abs(p),[np.sqrt(.99)]*2)
quant=np.round(np.array([1,-1.01,.99])*16)/16;ck('9-19 quantized denominator',quant,[1,-1,1]);ck('9-19 quantized radii',abs(np.roots(quant)),[1,1])
# Simulate lattice on samples, not only symbolic polynomial recursion.
f=x.copy();back=x.copy()
for k in [.25,.5,1/3]:
    delay=np.r_[0,back[:-1]];f,back=f+k*delay,k*f+delay
ck('9-20 lattice samples',f,signal.lfilter([1,13/24,5/8,1/3],[1],x))
N=8;h=rng.normal(size=N);H=np.fft.fft(h);z=1.2*np.exp(1j*w);qz=1/z;theta=2*np.pi*np.arange(N)/N
val=(1-qz**N)/N*sum(H[k]/(1-np.exp(1j*theta[k])*qz) for k in range(N))
ck('9-21a interpolation z identity',val,np.polynomial.polynomial.polyval(qz,h))
paired=(H[0]+H[N//2]+(H[0]-H[N//2])*qz)/(1-qz*qz)
for k in range(1,N//2):paired+=(2*H[k].real-2*(H[k]*np.exp(-1j*theta[k])).real*qz)/(1-2*np.cos(theta[k])*qz+qz*qz)
ck('9-21e real paired branches',(1-qz**N)*paired/N,val)
v=x.copy();v[N:]-=x[:-N];out=np.zeros_like(x,dtype=complex)
for k in range(N):out+=H[k]*signal.lfilter([1],[1,-np.exp(1j*theta[k])],v)/N
ck('9-21d parallel resonator samples',out,signal.lfilter(h,[1],x),1e-9)
# 8-26 step invariance: compare sampled analog step difference and digital filter.
T=.1;alpha=np.exp(-2*T);n=np.arange(80);step=.05*(1-alpha**n)
h=np.diff(np.r_[0,step]);num=[0,.05*(1-alpha)]
ck('8-26 sampled step difference',h,signal.lfilter(num,[1,-alpha],np.eye(1,80)[0]))
ck('8-26 first two samples',h[:2],[0,.00906346234610091])
ck('8-26 zero pole limiting case',np.diff(np.r_[0,T*T*n]),np.r_[0,np.full(79,T*T)])
# Third edition 8-26 explicitly samples the impulse response, unlike edition 2.
# Analog exponentials sampled directly versus a digital difference equation.
for poles,residues in [([-2.],[1.]),([-2.,-4.],[.5,-.5]),([-1+2j,-1-2j],[.5,.5])]:
    p=np.asarray(poles);r=np.asarray(residues);a=np.exp(p*T)
    direct=T*np.sum(r[None,:]*np.exp(n[:,None]*T*p[None,:]),axis=1)
    recursive=sum(signal.lfilter([T*rr],[1,-aa],np.eye(1,80)[0]) for rr,aa in zip(r,a))
    ck(f'8-26 edition3 impulse samples {poles}',direct,recursive)
ck('8-26 edition3 first two samples',T*np.exp(-2*T*np.arange(2)),[.1,.0818730753077982])
yes('8-26 editions are different',abs(T-h[0])>.09)
ck('8-26 edition3 zero pole',signal.lfilter([T],[1,-1],np.eye(1,80)[0]),np.full(80,T))
dp=1/19;ds=1/95;ck('8-27 normalized specs',[2*dp/(1+dp),ds/(1+dp)],[.1,.01])
ck('8-27 restored passband',[.9*(1+dp),1+dp],[1-dp,1+dp])
ck('8-28 frequency map',(1+q)/(1-q),-1j/np.tan(w/2),1e-9)
ck('8-28 cutoff inverse',1/np.tan(2*np.arctan(1/np.array([1.,2.]))/2),[1,2])
# 8-29 Parseval on a finite reference avoids a truncation error in the comparison.
hd=rng.normal(size=31);M=12;rect=np.r_[hd[:M+1],np.zeros(30-M)];win=rect.copy();win[:M+1]*=np.hamming(M+1)
E=lambda a:np.mean(abs(np.fft.fft(a-hd,512))**2)
ck('8-29 Parseval projection',E(rect),np.sum(hd[M+1:]**2))
yes('8-29 rectangle minimizes fixed-support L2',E(win)>=E(rect))
# Source corrections, independent of homework grading.
c=.787;b,aa=signal.butter(3,c,analog=True);bd,ad,_=signal.cont2discrete((b,aa),1,method='impulse');R,p,_=signal.residue(b,aa)
hc=np.sum(R[None,:]*np.exp(np.arange(12)[:,None]*p[None,:]),axis=1).real
ck('book167 impulse invariance first sample',hc[0],0)
ck('book167 residues versus state-space discretization',signal.lfilter(bd.ravel(),ad,np.eye(1,12)[0]),hc)
y=np.convolve([1,1],[1,1])/np.sqrt(2);ck('book211 scaled output energy',y@y,3);yes('book211 total energy bound counterexample',y@y>2)
pout=Path(__file__).with_name('中文作业_核验结果.json')
pout.write_text(json.dumps({'status':'PASS','checks':len(checks),'details':checks,'book167_corrected_b':bd.ravel().tolist(),'book167_corrected_a':ad.tolist(),'g11':g[11]},ensure_ascii=False,indent=2)+'\n')
print('PASS',len(checks),'g11',g[11])
