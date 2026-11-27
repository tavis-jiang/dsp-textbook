from pathlib import Path
import json
import numpy as np
from scipy.signal import lfilter, freqz
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];checks=[];pi=np.pi
def ck(name,a,b,tol=1e-9):
 a=np.asarray(a);b=np.asarray(b);e=float(np.max(np.abs(a-b)));ok=bool(np.allclose(a,b,atol=tol,rtol=1e-9));checks.append(dict(name=name,passed=ok,max_error=e));assert ok,(name,a,b,e)
def H(b,a,w):return np.polynomial.polynomial.polyval(np.exp(-1j*np.asarray(w)),b)/np.polynomial.polynomial.polyval(np.exp(-1j*np.asarray(w)),a)
def gd(b,a,w):
 w=np.asarray(w);eps=1e-6
 return -np.imag((H(b,a,w+eps)-H(b,a,w-eps))/(2*eps)/H(b,a,w))
ck('例13复数增益',H([1],[1,-.5],pi/2),.8-.4j)
ck('例14串联dB',20*np.log10(.2)+20*np.log10(.5),-20)
ck('例15部分分式',-1/3/(1-.5/3)+4/3/(1-2/3),1/((1-.5/3)*(1-2/3)))
ck('例16几何',(-1+1j)*(1+1j)/(1j)**2,2)
ck('练习10几何',(1j-1)/1j,1+1j)
# 与独立相位中心差分比群延时，检查书中符号疑误
w=np.linspace(.001,pi-.001,400)
for rad,theta in [(.5,0),(.8,.4),(.4,pi/3),(1.5,.7)]:
 a=rad*np.exp(1j*theta);formula=(rad**2-rad*np.cos(w-theta))/(1+rad**2-2*rad*np.cos(w-theta))
 ck(f'零因子群延时{rad},{theta}',gd([1,-a],[1],w),formula,2e-8)
 ck(f'极因子群延时{rad},{theta}',gd([1],[1,-a],w),-formula,2e-8)
ck('一阶极点0频率',gd([1],[1,-.5],0),1,2e-8)
ck('零因子0负群延时',gd([1,-.5],[1],0),-1,2e-8)
ck('例20群延时',gd([1],[1,-.5],pi/2),-.2,2e-8)
ck('例20相位延时',-np.angle(H([1],[1,-.5],pi/2))/(pi/2),.2951672353008665)
for rad in [.4,.5,.9]:
 theta=pi/3;c=(1+rad**2)*np.cos(theta)/(2*rad);pred=np.arccos(np.clip(c,-1,1));opt=minimize_scalar(lambda w:1/abs(H([1],[1,-2*rad*np.cos(theta),rad*rad],w))**2,bounds=(0,pi),method='bounded',options={'xatol':1e-13})
 ck(f'二阶峰位{rad}',opt.x,pred,1e-6)
print('练习11峰位',np.arccos(.725))
for a in [.2,.5,.6,.5*np.exp(1j*pi/3)]:
 b=[-np.conj(a),1];den=[1,-a];val=H(b,den,w)
 ck(f'全通模{a}',abs(val),1)
 ck(f'全通群延时{a}',gd(b,den,w),(1-abs(a)**2)/abs(1-a*np.exp(-1j*w))**2,3e-8)
ck('例22二阶全通模',abs(H([.25,-.5,1],[1,-.5,.25],w)),1)
ck('例22端点群延时',gd([.25,-.5,1],[1,-.5,.25],np.array([0,pi])),[2,6/7],2e-8)
ck('例23稳定非因果代数群延时',gd([-3,1],[1,-3],0),-2,2e-8)
imp=np.zeros(200);imp[0]=1;allp=lfilter([-.5,1],[1,-.5],imp)
ck('例24冲激',allp[:4],[-.5,.75,.375,.1875]);ck('例24能量',sum(allp**2),1)
ck('例25幅度平方1',abs(H([2,-1],[1],w))**2,5-4*np.cos(w));ck('例25幅度平方2',abs(H([-1,2],[1],w))**2,5-4*np.cos(w))
ck('例26复零点反射',abs(H([1,-2,4],[1],w)),abs(H([4,-2,1],[1],w)))
ck('例26分解',H([4,-2,1],[1],w)*H([.25,-.5,1],[1,-.5,.25],w),H([1,-2,4],[1],w))
ck('例27补幅',abs(H([1,-2,4],[4,-2,1],w)),1)
ck('例28累积能量',np.cumsum(np.array([2,-1])**2),[4,5]);ck('例28另支能量',np.cumsum(np.array([-1,2])**2),[1,5])
ck('例29能量',np.cumsum(np.array([4,-2,1])**2),[16,20,21]);ck('例29反向能量',np.cumsum(np.array([1,-2,4])**2),[1,5,21])
# 因果全通对前缀能量的约束及截断证明中的相等，非仅复核两抽头例
rng=np.random.default_rng(7);v=rng.normal(size=12);av=lfilter([-.6,1],[1,-.6],np.r_[v,np.zeros(250)])
assert np.all(np.cumsum(v*v)+1e-10 >= np.cumsum(av*av)[:len(v)])
checks.append(dict(name='一般有限输入因果全通前缀能量',passed=True,max_error=0))
ck('一般全通总能量',sum(v*v),sum(av*av))
for N in [0,3,7]:
 trunc=np.r_[v[:N+1],np.zeros(300)];out=lfilter([-.6,1],[1,-.6],trunc)
 ck(f'截断因果前缀N={N}',out[:N+1],av[:N+1]);ck(f'截断能量守恒N={N}',sum(out*out),sum(trunc*trunc))
cases=[([1,2,3,2,1],2,3+4*np.cos(w)+2*np.cos(2*w),1),([1,2,2,1],1.5,4*np.cos(w/2)+2*np.cos(1.5*w),1),([1,2,0,-2,-1],2,4*np.sin(w)+2*np.sin(2*w),1j),([1,2,-2,-1],1.5,4*np.sin(w/2)+2*np.sin(1.5*w),1j)]
for i,(b,delay,F,phase) in enumerate(cases,1):
 ck(f'四型展开{i}',H(b,[1],w),phase*np.exp(-1j*delay*w)*F)
 mask=abs(F)>.05;ck(f'四型延时{i}',gd(b,[1],w[mask]),delay,3e-7)
ck('II型强制pi',H([1,2,2,1],[1],pi),0);ck('III型强制端点',H([1,2,0,-2,-1],[1],np.array([0,pi])),0);ck('IV型强制0',H([1,2,-2,-1],[1],0),0)
ck('例32系数',np.convolve([1,-2,4],[1,-.5,.25]),[1,-2.5,5.25,-2.5,1])
ck('例33系数',np.convolve([1,-2.5,5.25,-2.5,1],[1,0,-1]),[1,-2.5,4.25,0,-4.25,2.5,-1])
ck('例35卷积',np.convolve([2,-1],[-1,2]),[-2,5,-2]);ck('例35严格相位',H([-2,5,-2],[1],w),np.exp(-1j*w)*(5-4*np.cos(w)))
ck('例36端点增益',H([1,-.5],[1,-.8],np.array([0,pi])),[2.5,5/6]);ck('例36群延时',gd([1,-.5],[1,-.8],np.array([0,pi])),[3,-1/9],3e-8)
ck('练习9单点',H([1,.5],[1,-.5],pi/2),.6-.8j)
ck('练习12群延时',gd([1,-.8],[1],np.array([0,pi])),[-4,4/9],3e-8)
ck('练习13参数',(.6+1)/(1-.6),4);ck('练习13pi群延时',gd([-.6,1],[1,-.6],pi),.25,2e-8)
ck('练习14群延时',gd([-2,1],[1,-2],0),-3,3e-8)
for b in [[3,-1],[-1,3]]:ck('练习15幅度'+str(b),abs(H(b,[1],w))**2,10-6*np.cos(w))
b=np.convolve([1,-2],[1,.25]);bm=2*np.convolve([1,-.5],[1,.25]);a=[1,-.6]
ck('练习16分解',H(bm,a,w)*H([.5,-1],[1,-.5],w),H(b,a,w));ck('练习16补幅',abs(H(b,bm,w)),1)
ck('练习19对称展开',H([2,1,1,2],[1],w),np.exp(-1.5j*w)*(2*np.cos(w/2)+4*np.cos(1.5*w)))
ck('练习19反对称展开',H([2,1,-1,-2],[1],w),1j*np.exp(-1.5j*w)*(2*np.sin(w/2)+4*np.sin(1.5*w)))
ck('练习20零点构造',np.convolve([1,0,4],[1,0,.25]),[1,0,17/4,0,1]);ck('练习21最短构造',np.convolve([1,0,17/4,0,1],[1,-1]),[1,-1,17/4,-17/4,1,-1])
ck('练习22系数',np.convolve([1,-.6,.36],[1,-5/3,25/9])*225/361,np.array([225,-510,931,-510,225])/361);ck('练习22归一化',sum(np.array([225,-510,931,-510,225])/361),1)
# 全通与最小相位比较图
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');plt.rcParams['font.family']=font.get_name()
fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained');ww=np.linspace(0,pi,800)
for b,label in [([2,-1],'最小相位 [2,−1]'),([-1,2],'最大相位 [−1,2]')]:
 f=H(b,[1],ww);axs[0,0].plot(ww/pi,abs(f),label=label);axs[0,1].plot(ww/pi,np.unwrap(np.angle(f)),label=label);axs[1,0].plot(ww/pi,gd(b,[1],ww),label=label);axs[1,1].step([0,1,2],np.r_[np.cumsum(np.array(b)**2),5],where='post',label=label)
for ax in axs.flat:ax.grid(alpha=.25);ax.legend(fontsize=9)
for ax in axs.flat[:3]:ax.set_xlabel('ω / π')
axs[0,0].set(title='幅度重合',ylabel='|H|');axs[0,1].set(title='直流正号归一化后的连续相位',ylabel='相位 / rad');axs[1,0].set(title='最小群延时是相对比较',ylabel='群延时 / 样本');axs[1,1].set(title='前缀能量：最终总量相等',xlabel='截止下标 N',ylabel='部分能量');axs[1,1].set_xticks([0,1,2]);fig.savefig(r/'assets/07_最小相位与能量.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained');theta=np.linspace(0,2*pi,500);axs[0].plot(np.cos(theta),np.sin(theta),color='gray');point=1j
for start,color,label in [(1,'tab:blue','零点 +1'),(-1,'tab:green','零点 −1'),(0,'tab:red','二重极点 0')]:
 axs[0].scatter([start],[0],marker='x' if start==0 else 'o',color=color,label=label);axs[0].annotate('',xy=(0,1),xytext=(start,0),arrowprops=dict(arrowstyle='->',color=color))
axs[0].set(aspect='equal',xlabel='Re z',ylabel='Im z',title='1 - z^(-2)：原点贡献相位');axs[0].legend()
v=np.linspace(-pi,pi,1401);F=1+2*np.cos(v);fh=np.exp(-1j*v)*F;phase=np.angle(fh);phase[abs(F)<.015]=np.nan
axs[1].plot(v/pi,phase,label='主值相位');axs[1].plot(v/pi,-v,'--',label='线性部分 −ω');axs[1].axvline(2/3,color='gray',ls=':');axs[1].axvline(-2/3,color='gray',ls=':');axs[1].set(xlabel='ω / π',ylabel='相位 / rad',title='广义线性相位的π跳跃');axs[1].legend()
for ax in axs:ax.grid(alpha=.25)
fig.savefig(r/'assets/07_几何与相位.png',dpi=150);plt.close(fig)
(r/'重写核验/07_结果.json').write_text(json.dumps(dict(date='2026-11-27',passed=len(checks),checks=checks),ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks))
