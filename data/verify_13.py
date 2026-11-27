from pathlib import Path
import json,re
import numpy as np
from scipy import signal
import scipy
r=Path(__file__).resolve().parents[1];checks=[]
def ck(name,a,b,tol=1e-10):
 a=np.asarray(a);b=np.asarray(b);err=float(np.max(abs(a-b)));assert np.isfinite(err) and err<tol,(name,a,b,err);checks.append({'name':name,'max_abs_error':err})
def ok(name,v):ck(name,int(bool(v)),1)
def H(b,a,w):return signal.freqz(b,a,worN=np.asarray(w,dtype=float))[1]
x=np.r_[1.,np.zeros(127)];nn=np.arange(128);q=np.exp(-1j*np.linspace(0,np.pi,301))
ck('ex1输出',signal.lfilter([1,1],[1,-.5],[1,-1,0,0]),[1,.5,-.75,-.375]);ck('ex2频率',[2*600/8000,2*2600/8000,2*600/4000,2*600/16000],[.15,.65,.3,.075]);ck('ex3别名相位',np.sin(1.8*np.pi*nn),-np.sin(.2*np.pi*nn),1e-12);ck('ex4反因果总和',sum(-2.**(-np.arange(1,100))),-1);ck('ex5线性',np.convolve([1,2,3],[1,1,1]),[1,3,6,5,3]);ck('ex5循环',np.fft.ifft(np.fft.fft([1,2,3])*np.fft.fft([1,1,1])),[6,6,6]);ck('ex6w',signal.lfilter([1],[1,-.75,.125],x)[:3],[1,.75,.4375]);ck('ex6y',signal.lfilter([1,.5],[1,-.75,.125],x)[:3],[1,1.25,.8125]);ck('ex8零根',np.sort(np.roots([1,3,1])),np.sort([(-3-np.sqrt(5))/2,(-3+np.sqrt(5))/2]))
ck('q1非线性反例',(2*3)**2,4*3**2);ck('q2周期',np.exp(2j*np.pi/7*(nn+7)),np.exp(2j*np.pi/7*nn));ok('q3因果不稳',1.2>1);ck('q4绝对和',1,1)
# 基础卷完整计算逐问
h=signal.lfilter([1,-.8],[1,-.5],x);ck('q11冲激',h[:4],[1,-.3,-.15,-.075]);ck('q11阶跃',signal.lfilter([1,-.8],[1,-.5],np.ones(128)),.4+.6*.5**nn);ck('q11稳定逆',signal.lfilter([1,-.5],[1,-.8],h),x);ck('q11终值',(.2/.5),.4)
ck('q12初频',[2*800/6000,2*2200/6000],[4/15,11/15]);ck('q12抽取',np.cos(4*np.pi*(3*nn)/15),np.cos(.8*np.pi*nn),1e-12);ck('q12别名',np.cos(11*np.pi*(3*nn)/15),np.cos(.2*np.pi*nn),1e-12);ck('q12插值频率',2*800/4000,.4)
xx=[1,2,0,-1];hh=[1,1];ck('q13DFT',np.fft.fft(xx),[2,1-3j,0,1+3j]);ck('q13卷积',np.convolve(xx,hh),[1,3,2,-1,-1]);ck('q13循环',np.fft.ifft(np.fft.fft(xx)*np.fft.fft(hh,4)),[0,3,2,-1]);ck('q13OLS新点',8-(2-1),7)
op,os=16000*np.tan(np.pi*np.array([1,3])/8);ck('q14比值',os/op,3+2*np.sqrt(2));ck('q14阶数',np.ceil(np.log(10**1.5-1)/(2*np.log(os/op))),1);bb=np.array([1,1])*(1-1/np.sqrt(2));aa=[1,1-np.sqrt(2)];ck('q14边缘',-20*np.log10(abs(H(bb,aa,[np.pi/4,3*np.pi/4]))),[10*np.log10(2),10*np.log10(1+(3+2*np.sqrt(2))**2)]);ck('q14显示阻带',10*np.log10(1+(3+2*np.sqrt(2))**2),15.437026,1e-6)
win=signal.windows.hamming(7);ck('q15窗',win,[.08,.31,.77,1,.77,.31,.08]);m=np.arange(7)-3;hh=.5*np.sinc(.5*m)*win;ck('q15系数',hh,[-.08/(3*np.pi),0,.77/np.pi,.5,.77/np.pi,0,-.08/(3*np.pi)]);ck('q15直流',hh.sum(),.5+(1.54-.16/3)/np.pi);gg=-hh/hh.sum();gg[3]+=1;ck('q15高通DC',gg.sum(),0)
# 迁移卷选择与系统
ck('q17恒模',abs((1-2*q)/(1-.5*q)),np.ones(301)*2);rng=np.random.default_rng(20261127);z=np.fft.fft(rng.normal(size=16));ck('q18共轭',z[13],np.conj(z[3]));ck('q19sin别名',np.sin(2.6*np.pi*nn),np.sin(.6*np.pi*nn),1e-12)
rev=lambda n,N:int(format(n,f'0{N}b')[::-1],2);ck('q20两次反转',[rev(12,4),rev(rev(12,4)+1,4)],[3,2]);ck('q21OLS',16-4,12);ck('q22零点映射',(3+1e15)/(3-1e15),-1,1e-12);ht=np.r_[1,2,3,4,-4,-3,-2,-1];ck('q23IV的DC',H(ht,[1],[0]),[0]);ok('q23IV的pi非零',abs(H(ht,[1],[np.pi])[0])>1);ck('q25权重',.04/.002,20)
h=signal.lfilter([1,-2],[1,-.25],x);ck('q26冲激',h,np.r_[1,-1.75*.25**np.arange(127)]);nleft=-np.arange(1,120);ck('q26非因果逆DC',.125+sum(-.875*2.**nleft),(1-.25)/(1-2));ck('q26逆频响分解',.125+.875/(1-2*q),(1-.25*q)/(1-2*q));hmin=signal.lfilter([2,-1],[1,-.25],x);ck('q26乘积分解',(2*(1-.5*q)/(1-.25*q))*((.5-q)/(1-.5*q)),(1-2*q)/(1-.25*q));ck('q26全通',abs((.5-q)/(1-.5*q)),np.ones(301));ck('q26均衡',((1-2*q)/(1-.25*q))*((1-.25*q)/(2*(1-.5*q))),( .5-q)/(1-.5*q));ck('q26总能量',[sum(h*h),sum(hmin*hmin)],[64/15,64/15]);ck('q26首能量',[h[0]**2,hmin[0]**2],[1,4]);w=signal.lfilter([1],[1,-.25],x);ck('q26DFII',w-2*np.r_[0,w[:-1]],h)
intervals=[(2*3500/m,2*2500/(m-1)) for m in [2,3]];ck('q27带通区间',intervals,[(3500,5000),(7000/3,2500)]);ok('q27采样率',7000/3<2400<2500);ck('q27采样正弦',np.cos(2*np.pi*2700/2400*nn)+.4*np.cos(2*np.pi*3300/2400*nn),np.cos(np.pi/4*nn)+.4*np.cos(3*np.pi/4*nn),1e-12);ck('q27污染合并',np.cos(np.pi/4*(2*nn))+.4*np.cos(3*np.pi/4*(2*nn)),1.4*np.cos(np.pi/2*nn),1e-12);ck('q27插值物频',2*300/3600,1/6)
xx=np.array([1,2,3,4,-1,-2,-3,-4]);hh=np.array([1,-1,1]);X=np.fft.fft(xx);ck('q28偶频',X[::2],np.zeros(4));bn=2*xx[:4]*np.exp(-2j*np.pi*np.arange(4)/8);ck('q28奇频DFT',np.fft.fft(bn),X[1::2]);ck('q28X1X3',X[[1,3]],[2-2*np.sqrt(2)-1j*(6+6*np.sqrt(2)),2+2*np.sqrt(2)+1j*(6-6*np.sqrt(2))]);ck('q28共轭',X[[5,7]],np.conj(X[[3,1]]));ylin=np.convolve(xx,hh);ck('q28线性',ylin,[1,1,2,3,-2,3,-2,-3,1,-4]);cyc=np.fft.ifft(X*np.fft.fft(hh,8));ck('q28循环',cyc,[2,-3,2,3,-2,3,-2,-3]);blocks=[[0,0,1,2,3,4,-1,-2],[-1,-2,-3,-4,0,0,0,0]];outs=[np.fft.ifft(np.fft.fft(v)*np.fft.fft(hh,8)).real[2:] for v in blocks];ck('q28块1',outs[0],[1,1,2,3,-2,3]);ck('q28块2',outs[1],[-2,-3,1,-4,0,0]);ck('q28完整冲洗',np.r_[*outs][:10],ylin)
D=4+np.sqrt(6);bb=np.array([1,2,1])/D;aa=np.array([1,-4/D,(4-np.sqrt(6))/D]);ck('q29预畸变',3*np.tan(np.array([np.pi/3,2*np.pi/3])/2),[np.sqrt(3),3*np.sqrt(3)]);ck('q29阶数',np.ceil(np.log(10**1.8-1)/(2*np.log(3))),2);bref,aref=signal.bilinear([3],[1,np.sqrt(6),3],fs=1.5);ck('q29系数b',bb,bref);ck('q29系数a',aa,aref);ck('q29极点模',abs(np.roots(aa)),np.sqrt((4-np.sqrt(6))/D));ck('q29边缘',-20*np.log10(abs(H(bb,aa,[np.pi/3,2*np.pi/3]))),[10*np.log10(2),10*np.log10(82)]);b10,a10=signal.bilinear([300],[1,10*np.sqrt(6),300],fs=15);ck('q29尺度b',b10,bb);ck('q29尺度a',a10,aa)
ck('q30I型',[21-1,(21-1)/2],[20,10]);M=2*int(np.ceil((52/(2.285*.2*np.pi))/2));ck('q30窗估计',[M,M+1,M/2,.1102*(60-8.7)],[38,39,19,5.65326]);ck('q30交错',19+2,21);b=2-np.sqrt(2);delta=1.5-np.sqrt(2);hh=np.array([b/2,.5,b/2]);we=np.array([0,np.pi/4,3*np.pi/4,np.pi]);A=np.real(H(hh,[1],we)*np.exp(1j*we));E=np.array([1,1,0,0])-A;ck('q30交错四点',E,delta*np.array([-1,1,-1,1]));wg=np.r_[np.linspace(0,np.pi/4,1001),np.linspace(3*np.pi/4,np.pi,1001)];Ag=np.real(H(hh,[1],wg)*np.exp(1j*wg));Eg=np.r_[np.ones(1001),np.zeros(1001)]-Ag;ok('q30全带',max(abs(Eg))<=delta+1e-12)
ck('q31定义域',[n for n in range(-5,6) if 0<=2*n+1<=4],[0,1])
ck('q32反因果绝对和',sum(2.**(-np.arange(1,100))),1)
ck('q33能量',sum(.6**(2*np.arange(100))),25/16)
ck('q34混叠符号',np.sin(1.4*np.pi*nn),-np.sin(.6*np.pi*nn),1e-12)
ck('q35循环',np.fft.ifft(np.fft.fft([1,2,3],4)*np.fft.fft([1,-1,1],4)),[4,1,2,-1])
ck('q36倒位',[int(format(19,'05b')[::-1],2),int(format(26,'05b')[::-1],2)],[25,11])
w=signal.lfilter([1],[1,-.8],x); yy=w+.2*np.r_[0,w[:-1]]
ck('q37内部状态',yy,signal.lfilter([1,.2],[1,-.8],x))
ck('q38频率',[5*np.tan(np.pi/4),1000/4],[5,250])
ck('q39端点',H([1,2,3,4,0,-4,-3,-2,-1],[1],[0,np.pi]),[0,0])
ck('q40权重自由度',[.03/.002,(31+1)//2,(31+3)//2],[15,16,17])
# 结构核对不替代数学：每题答案/显式锚点、训练两卷分数
main=(r/'13_闭卷公式与综合训练.md').read_text();ans=(r/'习题解析/13_解析.md').read_text()
for i in range(1,41):ok('题答匹配'+str(i),f'id="q13-{i}"' in main and re.search(r'^## 13-'+str(i)+r'(?:\s|$)',ans,re.M) is not None)
ck('两卷分数',[10*2+5*16,10*2+5*16],[100,100]);ok('8个例题锚点',len(re.findall('id="ex13-',main))==8)
out={'status':'PASS','checks':len(checks),'max_abs_error':max(c['max_abs_error'] for c in checks),'numpy':np.__version__,'scipy':scipy.__version__,'training_only':True,'actual_student_score':None,'details':checks};(r/'重写核验/13_核验结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks),'max_error',out['max_abs_error'])
