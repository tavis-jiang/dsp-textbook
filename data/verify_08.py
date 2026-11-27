from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];checks=[]
def ck(name,a,b):
 a=np.asarray(a);b=np.asarray(b);err=float(np.max(np.abs(a-b))) if a.size else 0
 assert np.allclose(a,b,atol=1e-9,rtol=1e-9),(name,a,b,err)
 checks.append({'name':name,'max_abs_error':err})
def dft(x,N=None):
 x=np.asarray(x,dtype=complex);N=len(x) if N is None else N
 return np.exp(-2j*np.pi*np.outer(np.arange(N),np.arange(len(x)))/N)@x
def circ(x,h,N):
 x=np.pad(x,(0,N-len(x)));h=np.pad(h,(0,N-len(h)))
 return np.array([sum(x[m]*h[(n-m)%N] for m in range(N)) for n in range(N)])
def ola(x,h,B,N):
 y=np.zeros(len(x)+len(h)-1,dtype=complex)
 for k in range(0,len(x),B):
  z=np.fft.ifft(np.fft.fft(x[k:k+B],N)*np.fft.fft(h,N));n=min(len(z),len(y)-k);y[k:k+n]+=z[:n]
 return y
def ols(x,h,N):
 B=N-len(h)+1;M=len(x)+len(h)-1;pad=np.r_[np.zeros(len(h)-1),x,np.zeros(N+len(h))];out=[]
 for k in range(0,M,B):
  z=np.fft.ifft(np.fft.fft(pad[k:k+N])*np.fft.fft(h,N));out.extend(z[len(h)-1:])
 return out[:M]
ck('ex1四点直接DFT',dft([1,2,3,4]),[10,-2+2j,-2,-2-2j])
ck('ex2二点',dft([1,1]),[2,0]);ck('ex2补零',dft([1,1],4),[2,1-1j,0,1+1j])
ck('ex3频率取样IDFT',np.fft.ifft(dft([1,2,3,4,5],4)),[6,2,3,4])
ck('ex4周期倍增',dft([1,2,3,1,2,3])[::2],2*dft([1,2,3]));ck('ex4奇点零',dft([1,2,3,1,2,3])[1::2],0)
ck('ex5循环延迟',dft([4,1,2,3]),dft([1,2,3,4])*np.exp(-2j*np.pi*np.arange(4)/4))
ck('ex6Parseval',np.sum(np.abs(dft([1,2,3,4]))**2)/4,30)
ck('ex7线性',np.convolve([1,2,3],[1,1]),[1,3,5,3]);ck('ex7循环',circ([1,2,3],[1,1],3),[4,3,5])
ck('ex8长度',[7+5-1,2**int(np.ceil(np.log2(11)))],[11,16])
for name,x,h,B,N,expected in [('ex9',[1,2,3,4],[1,1,1],2,4,[1,3,6,9,7,4]),('ex10',[1,2,3],[1,1,1],2,4,[1,3,6,5,3]),('ex31',[1,2,3],[1,1,1,1],1,4,[1,3,6,6,5,3])]:
 ck(name+' OLA',ola(x,h,B,N),expected);ck(name+' OLS',ols(x,h,N),expected)
ck('ex12长度',[128+30-1,128-30+1],[157,99])
n=np.arange(8);v=dft(np.cos(2*np.pi*n/8));ck('ex13整点实余弦',v,[0,4,0,0,0,0,0,4])
ck('ex14补零保留原栅格',dft(np.cos(2*np.pi*1.5*n/8),64)[::8],dft(np.cos(2*np.pi*1.5*n/8)))
x=2*np.cos(np.pi*n/2+np.pi/3);v=np.zeros(8,complex);v[2]=8*np.exp(1j*np.pi/3);v[6]=v[2].conjugate();ck('ex15合成',dft(x),v)
for title,x,ks,amps in [('复指数',3*np.exp(2j*np.pi*3*n/8),[3],[24]),('实余弦',3*np.cos(2*np.pi*3*n/8),[3,5],[12,12]),('Nyquist',3*(-1.)**n,[4],[24]),('直流',3+0*n,[0],[24])]:
 v=np.zeros(8,complex);v[ks]=amps;ck('ex16'+title,dft(x),v)
ck('ex17三点DFT',dft([1,2,0]),[3,-1j*np.sqrt(3),1j*np.sqrt(3)])
ck('ex18冲激列一周期',dft([1,0,0,0]),[1,1,1,1])
ck('ex19重复',dft([1,2,1,2]),[6,0,-2,0]);ck('ex19补零',dft([1,2],4),[3,1-2j,-1,1+2j])
k=np.arange(4);ck('ex20无限尾巴',np.fft.ifft(1/(1-.5*np.exp(-2j*np.pi*k/4))),np.array([16,8,4,2])/15)
x=np.arange(1,21);ck('ex21单点折叠',dft(x.reshape(4,5).sum(axis=0))[2],sum(x*np.exp(-4j*np.pi*np.arange(20)/5)))
x=np.array([1,2,3,4]);X=dft(x);w=.371;D=lambda z:sum(np.exp(-1j*z*np.arange(4)));ck('频谱核精确插值',sum(X[k]*D(w-2*np.pi*k/4) for k in range(4))/4,sum(x*np.exp(-1j*w*np.arange(4))))
ck('ex22反转',dft(x[::-1]),np.exp(-2j*np.pi*3*np.arange(4)/4)*X[(-np.arange(4))%4])
ck('ex22调制',dft([1,-2,3,-4]),[-2,-2-2j,10,-2+2j]);ck('ex23对偶',dft(X),[4,16,12,8])
ck('ex23循环偶',dft([1,3,3,3]),[10,-2,-2,-2]);ck('ex23循环奇',dft([0,-1,0,1]),[0,2j,0,-2j])
ck('ex24奇点数能量',np.sum(np.abs(np.array([5,2+1j,3-2j,3+2j,2-1j]))**2)/5,61/5)
ck('ex27起点局部',np.convolve([1,2,3],[1,-1]),[1,1,1,-3]);ck('ex27真实起点',np.roll([1,1,1,-3],-1),[1,1,-3,1])
ck('ex28循环相关',np.fft.ifft(dft([0,1,0,-1])*dft([1,0,-1,0]).conjugate()),[0,2,0,-2])
ck('ex29循环逆',circ(np.array([16,8,4,2])/15,[1,-.5],4),[1,0,0,0])
for x,y in [([0,0,1,2],[3,2,1,3]),([1,2,3,4],[8,7,6,9]),([3,4,0,0],[3,7,7,4])]:ck('ex30OLS全部输出'+str(x),circ(x,[1,1,1],4),y)
ck('ex32块长',[256-65+1,128-65+1],[192,64])
x=2*np.cos(2*np.pi*3*np.arange(16)/16+np.pi/6);X=dft(x,64);ck('ex33谱线',X[[12,52]],16*np.exp(1j*np.array([1,-1])*np.pi/6));ck('ex33能量',sum(abs(X)**2),2048)
x=np.exp(2j*np.pi*1.5*np.arange(8)/8);ck('ex34半栅格',abs(dft(x)[1])/8,1/(8*np.sin(np.pi/16)));ck('ex34补零对峰',abs(dft(x,16)[3]),8)
w=.5-.5*np.cos(2*np.pi*np.arange(8)/8);ck('ex36窗DFT',dft(w),[4,-2,0,0,0,0,0,-2]);ck('ex36窗频移',dft(w*np.exp(2j*np.pi*2*np.arange(8)/8)),[0,-2,4,-2,0,0,0,0])
for N in [8,32]:
 x=2*np.cos(2*np.pi*np.arange(8)/8);S=abs(dft(x,N))**2/64;ck('ex37周期图积分N'+str(N),sum(S)*8/N,2)
ck('ex38时间',[256/8000,64/8000,8000/1024,(192+127.5)/8000],[.032,.008,7.8125,.0399375])
# 逐题数值，不以正文答案为程序算法
ck('q1',dft([1,0,-1,0]),[0,2,0,2]);ck('q2',dft([2,3,4,1]),dft([1,2,3,4])*np.exp(2j*np.pi*np.arange(4)/4))
ck('q3',np.fft.ifft(dft([1,2,3,4,5,6],4)),[6,8,3,4]);ck('q4',[10+8-1,2**int(np.ceil(np.log2(17)))],[17,32])
ck('q5线性',np.convolve([1,2,1],[1,-1]),[1,1,-1,-1]);ck('q5循环',circ([1,2,1],[1,-1],3),[0,1,-1]);ck('q6',ola([1,2,3,4],[1,-1],2,4),[1,1,1,1,-4])
ck('q7',[5-1,16-5+1],[4,12]);ck('q8',[80/8000,8000/1024],[.01,7.8125]);v=np.zeros(128);v[[16,112]]=64;ck('q9',dft(np.cos(np.pi*np.arange(128)/4)),v)
X=np.array([1,2+2j,3+3j,4+4j,5,4-4j,3-3j,2-2j]);ck('q10实恢复',np.fft.ifft(X).imag,0)
ck('q11',np.fft.ifft([4,0,0,0]),[1]*4);v=np.zeros(8,complex);v[1]=4j;v[7]=-4j;ck('q12',np.fft.ifft(v),-np.sin(np.pi*np.arange(8)/4))
v=np.zeros(9,complex);v[[0,3,6]]=3*dft([2,-1,0]);ck('q13',dft([2,-1,0]*3),v)
ck('q14',np.fft.ifft(1/(1-np.exp(-2j*np.pi*np.arange(3)/3)/3)),np.array([27,9,3])/26)
x=np.arange(15);ck('q15',dft(x.reshape(5,3).sum(axis=0))[1],sum(x*np.exp(-2j*np.pi*np.arange(15)/3)))
x=[1,1j,2,-1j];ck('q16DFT',dft(x),[3,1,3,-3]);ck('q16对偶',dft(dft(x)),[4,-4j,8,4j])
ck('q17',sum(abs(np.array([2,1+2j,3-1j,4,3+1j,1-2j]))**2)/6,25/3)
ck('q18线性',np.convolve([1]*4,[1]*4),[1,2,3,4,3,2,1]);ck('q18循环',circ([1]*4,[1]*4,4),[4]*4)
ck('q19',np.convolve([1,2],[1,0,-1]),[1,2,-1,-2]);ck('q20',ols([1,2,3,4,5],[1,-1],4),[1,1,1,1,1,-5]);ck('q20块1',circ([0,1,2,3],[1,-1],4),[-3,1,1,1]);ck('q20块2',circ([3,4,5,0],[1,-1],4),[3,1,1,-5])
ck('q21',ola([1,-1,2],[1,2,1],1,4),[1,1,1,3,2]);ck('q22',[32-16,64-16,16+17-1],[16,48,32])
x=3*np.cos(2*np.pi*4*np.arange(20)/20-np.pi/4);ck('q23',dft(x,100)[[20,80]],30*np.exp(1j*np.array([-1,1])*np.pi/4))
x=1+2*np.cos(2*np.pi*np.arange(8)/8);S=abs(dft(x))**2/128;ck('q25点值',S[[0,1,7]],[.5]*3);ck('q25积分',sum(S)*2,3)
ck('q27参数',[160/4000,40/4000,4000/512],[.04,.01,7.8125]);ck('q28窗',np.hanning(5),[0,.5,1,.5,0]);ck('q29相关',np.fft.ifft(dft([0,1,2,0])*dft([1,2,0,0]).conjugate()),[2,5,2,0]);ck('q30参数',[120+25-1,128-25+1,12000/2048],[144,104,5.859375])
# 任意复数据交叉验证性质与两种分块实现；固定种子可复现
rng=np.random.default_rng(20261127)
x=rng.normal(size=37)+1j*rng.normal(size=37);h=rng.normal(size=7)
ck('随机复输入OLA',ola(x,h,10,16),np.convolve(x,h));ck('随机复输入OLS',ols(x,h,16),np.convolve(x,h))
x=rng.normal(size=9)+1j*rng.normal(size=9);h=rng.normal(size=9)+1j*rng.normal(size=9)
ck('复数据直接DFT与FFT',dft(x),np.fft.fft(x));ck('时域乘法对应频域循环卷积',dft(x*h),circ(dft(x),dft(h),9)/9);ck('复内积Parseval',np.vdot(h,x),np.vdot(dft(h),dft(x))/9)
# 原页两处错误的反证与正确值
ck('原页566正确循环移位符号',np.exp(-2j*np.pi*2/7),np.exp(2j*np.pi*(7-2)/7))
n=np.arange(64);x=np.cos(2*np.pi*n/16)+.75*np.cos(2*np.pi*n/8);assert not np.allclose(x[:56],x[8:]);ck('原页708周期应为16',x[:48],x[16:])
# 反向移位长度：枚举验证完整波形，排除额外长度
for N in [7]:
 x=np.zeros(N);x[:3]=[1,-1,1];y=np.zeros(N);y[3:6]=[1,-1,1]
 ck('ex40反求长度',dft(y),dft(x)*np.exp(2j*np.pi*4*np.arange(N)/N))
valid=[]
for N in range(4,50):
 x=np.zeros(N);x[:2]=[1,2];y=np.zeros(N);y[2:4]=[1,2]
 if np.allclose(np.roll(x,-10),y):valid.append(N)
ck('q31全候选',valid,[4,6,12])
# 原创科学图，展示数值计算而非生成式绘图
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(12,4.3),constrained_layout=True);f0=.183;grid=np.linspace(.1,.27,1600)
for L,color in [(32,'#1864ab'),(128,'#d9480f')]:
 n=np.arange(L);xx=np.exp(2j*np.pi*f0*n);dense=abs(np.exp(-2j*np.pi*np.outer(grid,n))@xx)/L
 if L==32:
  axs[0].plot(grid,dense,label='DTFT, L=32',color=color)
  for N,m in [(32,'o'),(512,'.')]:
   f=np.arange(N)/N;mask=(f>.1)&(f<.27);axs[0].plot(f[mask],abs(dft(xx,N)[mask])/L,m,label=f'DFT, N={N}',ms=5)
 axs[1].plot(grid,dense,label=f'L={L}',color=color)
for ax,title in zip(axs,['补零：同一曲线，更多取样点','真实记录变长：主瓣缩窄']):
 ax.set_title(title,fontproperties=font);ax.set_xlabel('f / fs (cycles/sample)');ax.set_ylabel('Magnitude / L');ax.grid(alpha=.2);ax.legend()
fig.savefig(r/'assets/08_补零与记录长度.png',dpi=160);plt.close(fig)
(r/'重写核验/verify_08结果.json').write_text(json.dumps({'status':'PASS','count':len(checks),'checks':checks,'scope':'数值样本交叉核对；不能代替一般证明、来源与教学审查'},ensure_ascii=False,indent=2)+'\n')
print('PASS',len(checks),'最大误差',max(v['max_abs_error'] for v in checks))
