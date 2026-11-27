"""原卷关键结果独立复算：运行后才写结果。数值不裁决题意歧义/一般证明。"""
from pathlib import Path
import numpy as np
from scipy.signal import lfilter, freqz
import json
R=Path(__file__).resolve().parent
checks=[]
def check(name,a,b,tol=1e-9):
    error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    assert error<tol,(name,error)
    checks.append({'项目':name,'最大误差':error})
w=np.linspace(-np.pi,np.pi,1001); q=np.exp(-1j*w)
check('I1 反馈式相消后的冲激响应',lfilter([1,0,-4],[1,-2],np.r_[1.,np.zeros(19)]),np.r_[1.,2.,np.zeros(18)])
n=np.arange(-8,9); om=np.linspace(-.3*np.pi,.3*np.pi,20001)
hi=np.trapezoid(np.exp(1j*np.outer(n,om)),om,axis=1)/(2*np.pi)
check('I2 数值积分与sinc',hi,.3*np.sinc(.3*n),1e-8)
x=np.array([1.,-2,3,4]); Y=np.fft.fft(np.tile(x,2)); check('I3 偶数系数',Y[::2],2*np.fft.fft(x));check('I3 奇数系数',Y[1::2],0)
check('I4 B幅度',abs(.5*(1-q*q)),abs(np.sin(w)))
H=(1-.25*q)*(1+3*q)/(1-.5*q); G=(1-.5*q)/((1-.25*q)*(3+q));check('I5 幅度补偿',abs(H*G),1)
h=np.sinc(np.arange(32)-15.5);check('I6 A在pi为0',np.sum(h*(-1.)**np.arange(32)),0)
check('I6 D仅代数单位圆恒模',abs((-3+q)/(1-3*q)),1)
wc=2*np.arctan(2*np.pi);check('I7 非标准尺度映射',np.tan(wc/2),2*np.pi)
x=np.array([2,3,-1,4]);check('I8 六频率点IDFT',np.fft.ifft(np.exp(-2j*np.pi*np.outer(np.arange(6),np.arange(4))/6)@x),np.r_[x,0,0])
a=np.r_[1.,-1,1,0,0,0,0]; b=np.r_[0,0,0,1.,-1,1,0];check('I9 相位移位N7',np.fft.fft(b),np.fft.fft(a)*np.exp(2j*np.pi*4*np.arange(7)/7))
X=np.array([1,2+2j,3+3j,4+4j,5,4-4j,3-3j,2-2j]);check('I10 八个不重复点逆变换实性',np.fft.ifft(X).imag,0)
rev=lambda x:int(f'{x:06b}'[::-1],2)
check('I12 相邻倒位位置',[rev(rev(10)-1),rev(rev(10)+1),rev(rev(10)+2)],[50,42,26])
N=64; B=sum(N//2 for _ in range(6)); check('I13 实运算口径',[4*B,2*B+4*B],[2*N*6,3*N*6])
n=np.arange(20); ha=.5*(np.exp(-2*n)-np.exp(-4*n)); hb=lfilter([0,.5*(np.exp(-2)-np.exp(-4))],[1,-np.exp(-2)-np.exp(-4),np.exp(-6)],np.r_[1.,np.zeros(19)]);check('I14 递归与采样冲激',ha,hb)
p=.5*np.exp(1j*np.pi/3);check('II1 共轭极点多项式',np.poly([p,p.conjugate()]),[1,-.5,.25])
d=np.array([1,-.5,.25]);check('II2 冲激响应与逆卷积',lfilter(d,d,np.r_[1.,np.zeros(19)]),np.r_[1.,np.zeros(19)])
h3=np.convolve(d,[1,-2,4]);check('II3 对称FIR系数',h3,[1,-2.5,5.25,-2.5,1]);check('II3 级联结果',lfilter(h3,d,np.r_[1.,np.zeros(19)]),np.r_[1,-2,4,np.zeros(17)])
check('II3 直流归一化',sum(h3)*4/9,1)
# 从连续谱周期求和验证III，避开端点；不是直接复写目标公式。
omega=np.linspace(-.999*np.pi,.999*np.pi,2000)
tri=lambda O:np.maximum(1-abs(O)/(1600*np.pi),0)
spectrum=lambda om,cut:1000*sum(tri((om+2*np.pi*k)/.001)*(abs((om+2*np.pi*k)/.001)<cut) for k in range(-3,4))
check('III1 先滤波再采样',spectrum(omega,1000*np.pi),1000*(1-abs(omega)/(1.6*np.pi)))
raw=lambda om:spectrum(om,np.inf)
wrap=lambda om:(om+np.pi)%(2*np.pi)-np.pi
x2=lambda om:raw(wrap(om))*(abs(wrap(om))<.4*np.pi)
check('III2 未污染中心段',x2(omega),1000*(1-abs(omega)/(1.6*np.pi))*(abs(omega)<.4*np.pi))
x3=.5*(x2(omega/2)+x2(omega/2-np.pi)); expected=500*(1-abs(omega)/(3.2*np.pi))*(abs(omega)<.8*np.pi)
check('III3 下采样频谱副本求和',x3,expected)
check('III3 新采样率实际带宽',.8*np.pi/(2*np.pi)*500,200)
X=np.fft.fft(np.cos(np.pi*np.arange(128)/4)); Xwant=np.zeros(128);Xwant[[16,112]]=64;check('IV1 谱线位置幅度',X,Xwant)
rng=np.random.default_rng(93861); xx=rng.normal(size=128);hh=rng.normal(size=30)
check('IV2 最短补零157',np.fft.ifft(np.fft.fft(xx,157)*np.fft.fft(hh,157)),np.convolve(xx,hh))
# OLS actual blocks128 include29 past and99 new; flush trailing zeros.
xx=rng.normal(size=400); extended=np.r_[np.zeros(29),xx,np.zeros(128)]; yy=[]
for start in range(0,len(xx)+29,99):
    block=extended[start:start+128]
    block=np.pad(block,(0,128-len(block)))
    cyc=np.fft.ifft(np.fft.fft(block)*np.fft.fft(hh,128)).real
    yy.extend(cyc[29:])
check('IV3 OLS与直接卷积',yy[:len(xx)+29],np.convolve(xx,hh))
x=rng.normal(size=8)+1j*rng.normal(size=8); E=np.fft.fft(x[::2]);O=np.fft.fft(x[1::2]);W=np.exp(-2j*np.pi*np.arange(4)/8)
check('V1 DIT两半',np.r_[E+W*O,E-W*O],np.fft.fft(x))
check('V2 DIF奇数半',np.fft.fft((x[:4]-x[4:])*W),np.fft.fft(x)[1::2])
perm=np.array([0,2,1,3]); Ee=E[perm];Oo=O[perm];top=Ee+W[perm]*Oo;bottom=Ee-W[perm]*Oo
check('V3 芯片倒位物理接线',np.r_[top,bottom],np.fft.fft(x)[[0,2,1,3,4,6,5,7]])
L=7; safe=np.linspace(.01,np.pi-.01,500); _,hh=freqz(np.ones(L+1),worN=safe)
check('VI1 矩形移动和幅度',hh,np.exp(-1j*safe*L/2)*np.sin((L+1)*safe/2)/np.sin(safe/2))
result={'date':'2026-11-27','status':'PASS','checks':checks,'count':len(checks),'limits':'有限数值核对不替代一般证明；I6/I10及VI题意和设计口径需保留条件；未完成全书反向教学支持审查。'}
(R/'原卷_结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('PASS',len(checks))
