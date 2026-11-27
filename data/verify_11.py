from pathlib import Path
import re,json
import numpy as np
import scipy
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];ns={};checks=[]
for code in re.findall(r'```python\n(.*?)```',(r/'11_IIR滤波器设计.md').read_text(),re.S):exec(code,ns)
def ck(name,a,b,tol=1e-9):
 a=np.asarray(a);b=np.asarray(b);err=float(np.max(abs(a-b)))
 assert a.shape==b.shape or a.size==1 or b.size==1,(name,a.shape,b.shape)
 assert np.isfinite(err) and err<tol,(name,a,b,err)
 checks.append({'name':name,'max_abs_error':err})
def truth(name,a):ck(name,int(bool(a)),1)
def mag(b,a,w):return abs(signal.freqz(b,a,worN=np.array(w,dtype=float))[1])
def am(b,a,w):return abs(signal.freqs(b,a,worN=np.array(w,dtype=float))[1])
def db(v):return -20*np.log10(v)
def bw(p,s,ap,ast):
 ep=10**(ap/10)-1;es=10**(ast/10)-1;n=int(np.ceil(np.log(es/ep)/2/np.log(s/p)))
 return n,p/ep**(1/(2*n)),s/es**(1/(2*n))
ck('ex1',10**(-1/20),.8912509381337456);ck('ex2',-20*np.log10(.01),40)
ck('ex3一阶',am([100],[1,100],[100]),[1/np.sqrt(2)]);ck('ex4同幅反稳',am([100],[1,-100],[0,100]),am([100],[1,100],[0,100]))
ck('ex5阶数',bw(1,10,10*np.log10(2),20)[0],1);ck('ex6阶数',bw(1,2,10*np.log10(2),20)[0],4)
w=np.linspace(0,3,501);ck('ex7原型幅度',am([.5],[1,1,1.25,.5],w),1/np.sqrt(1+.25*(4*w**3-3*w)**2));ck('ex7极点',np.sort_complex(np.roots([1,1,1.25,.5])),np.sort_complex([-.5,-.25+1j*np.sqrt(15)/4,-.25-1j*np.sqrt(15)/4]));ck('ex8阶数',bw(1,2,10*np.log10(1.25),20)[0],5)
ck('ex9DC',.1/(1-np.exp(-.1)),1.050833194477505);ck('ex10DC',.01*np.exp(-.1)/(1-np.exp(-.1))**2,.999167083168046)
ck('ex11',mag([.5,.5],[1],[0,np.pi/2,np.pi]),[1,1/np.sqrt(2),0]);ck('ex12错误截止',8000/np.pi*np.arctan(2*np.pi*1000/16000),952.884022300225,1e-5)
ck('ex13高通',am([1,0],[1,2],[0,2]),[0,1/np.sqrt(2)]);ck('ex14带通',am([300,0],[1,300,40000],[100,200,400]),[1/np.sqrt(2),1,1/np.sqrt(2)])
ck('ex15规格',[20*np.log10(1.05/.95),20*np.log10(1.05/.01)],[.8693,40.4238],5e-5);ck('ex16Q',200/50,4)
n,lo,hi=bw(2*np.pi*1000,2*np.pi*2000,1,15);ck('ex17区间',[n,lo,hi],[4,7439.316467101072,8193.213902572994]);ck('ex17上界衰减',10*np.log10(1+(2*np.pi*2000/hi)**8),15)
ck('ex18N',bw(1,2,1,20)[0],5);ck('ex19奇偶',1/np.sqrt(1+(2*np.array([0,1/np.sqrt(2),1])**2-1)**2),[1/np.sqrt(2),1,1/np.sqrt(2)])
ck('ex20零点',np.sort_complex(np.roots([.1,0,.2])),np.array([-1j*np.sqrt(2),1j*np.sqrt(2)]));ck('ex20幅度',am([.1,0,.2],[1,.6,.2],[0,1,np.sqrt(2)]),[1,.1,0]);bb,aa=signal.cheby2(2,20,1,analog=True);ck('ex20库分子',bb,[.1,0,.2]);ck('ex20库分母',aa,[1,.6,.2]);ck('ex21阶数',[v[0] for v in ns['compare_orders']().values()],[8,5,5,4])
x=np.r_[1.,np.zeros(31)];nn=np.arange(len(x));r2,r4=np.exp(-2),np.exp(-4);b=[0,(r2-r4)/2];a=[1,-r2-r4,r2*r4]
ck('ex22时域',signal.lfilter(b,a,x),(.5*r2**nn-.5*r4**nn));ck('ex22首值',signal.lfilter(b,a,x)[:2],[0,(r2-r4)/2])
for td in [.1,.25,1]:
 rr=np.exp(-2*td);ck('ex23重根'+str(td),signal.lfilter([0,td**2*rr],[1,-2*rr,rr**2],x),td**2*nn*rr**nn)
for td in [1,.1,.01]:ck('ex24尺度'+str(td),[td*.1/td,np.exp(-(.1/td)*td)],[.1,np.exp(-.1)])
ck('ex25端点',.1*(1-.5),.05);ck('ex26实际频率',2000*np.arctan(2*np.pi),2825.930273013475,1e-4)
C=1;bb,aa=signal.bilinear([1],[1,np.sqrt(2),1],fs=.5);ck('ex27分子',bb,np.array([1,2,1])/(2+np.sqrt(2)));ck('ex27分母',aa,[1,0,(2-np.sqrt(2))/(2+np.sqrt(2))]);ck('ex27三频',mag(bb,aa,[0,np.pi/2,np.pi]),[1,1/np.sqrt(2),0]);ww=np.array([.01,.3,1]);ck('ex28微分',C*(1-np.exp(-1j*ww))/(1+np.exp(-1j*ww)),1j*C*np.tan(ww/2))
N,oc,sos=ns['design_lowpass']();b,a=signal.sos2tf(sos)
ck('ex29N',N,4);ck('ex29截止',oc,7846.888162154455,1e-4)
ck('ex29显示分子',b,[.0166772773223,.0667091092892,.1000636639338,.0667091092892,.0166772773223],1e-12);ck('ex29显示分母',a,[1,-1.6475876365684,1.3562782585735,-.5252379489916,.0833837641434],1e-12)
f=np.unique(np.r_[np.linspace(0,4000,20001),1000,2000]);_,h=signal.sosfreqz(sos,worN=f,fs=8000)
ck('ex29理论幅度',abs(h[:-1]),1/np.sqrt(1+(16000*np.tan(np.pi*f[:-1]/8000)/oc)**8),1e-12)
edge=db(abs(signal.sosfreqz(sos,worN=[1000,2000],fs=8000)[1]));ck('ex29边缘',edge,[1,24.768311949],1e-8);truth('ex29稳定',np.max(abs(np.roots(a)))<1);truth('ex29通带',min(abs(h[f<=1000]))>=10**(-1/20)-1e-12);truth('ex29阻带',max(abs(h[f>=2000]))<=.1+1e-12)
nlib,wnlib=signal.buttord(1000,2000,1,20,fs=8000);sslib=signal.butter(nlib,wnlib,fs=8000,output='sos');ck('ex29与数字API交叉',signal.sosfreqz(sslib,worN=f,fs=8000)[1],h,1e-11)
designs={}
for tag,wp,ws,typ in [('ex30',2000,1000,'highpass'),('ex31',[1000,2000],[500,2500],'bandpass'),('ex32',[500,2500],[1000,2000],'bandstop')]:
 n,wn=signal.buttord(wp,ws,1,20,fs=8000);ss=signal.butter(n,wn,btype=typ,fs=8000,output='sos');ef=np.r_[wp,ws];ed=db(abs(signal.sosfreqz(ss,worN=ef,fs=8000)[1]));truth(tag+'通带边',np.max(ed[:np.size(wp)])<=1+1e-10);truth(tag+'阻带边',np.min(ed[np.size(wp):])>=20-1e-10)
 gg=abs(signal.sosfreqz(ss,worN=f,fs=8000)[1]);pm=(f>=2000) if tag=='ex30' else ((f>=1000)&(f<=2000) if tag=='ex31' else (f<=500)|(f>=2500));sm=(f<=1000) if tag=='ex30' else ((f<=500)|(f>=2500) if tag=='ex31' else (f>=1000)&(f<=2000))
 truth(tag+'全带通',np.min(gg[pm])>=10**(-1/20)-1e-10);truth(tag+'全带阻',np.max(gg[sm])<=.1+1e-10);truth(tag+'稳定',all(max(abs(np.roots(row[3:])))<1 for row in ss));designs[tag]={'order_prototype':int(n),'Wn_Hz':np.asarray(wn).tolist(),'sos':ss.tolist(),'edge_attenuation_dB':ed.tolist()}
r0=2-np.sqrt(3);q=np.exp(-1j*np.linspace(0,np.pi,601))
for theta in [np.pi/3,np.pi/2,.7*np.pi]:
 c=np.tan(theta/2)
 for wt in [.2*np.pi,np.pi/3,.8*np.pi]:
  t=np.tan(wt/2);al=(c-t)/(c+t);Q=(q-al)/(1-al*q);ck('LP全通'+str((theta,wt)),abs(Q),np.ones(len(q)))
  qe=np.exp(-1j*wt);ck('LP边缘'+str((theta,wt)),(qe-al)/(1-al*qe),np.exp(-1j*theta))
  al=(c*t-1)/(c*t+1);Q=-(q+al)/(1+al*q);ck('HP全通'+str((theta,wt)),abs(Q),np.ones(len(q)));ck('HP边缘'+str((theta,wt)),-(qe+al)/(1+al*qe),np.exp(1j*theta))
ck('ex33低通边缘',mag([(1-r0)/2]*2,[1,-r0],[0,np.pi/3]),[1,1/np.sqrt(2)])
Bbp=np.array([1-r0,0,-(1-r0)])/2;Bbs=np.array([1+r0,0,1+r0])/2;Ab=[1,0,r0]
ck('ex34BP',mag(Bbp,Ab,[0,np.pi/3,np.pi/2,2*np.pi/3,np.pi]),[0,1/np.sqrt(2),1,1/np.sqrt(2),0]);ck('ex34BS',mag(Bbs,Ab,[0,np.pi/3,np.pi/2,2*np.pi/3,np.pi]),[1,1/np.sqrt(2),0,1/np.sqrt(2),1]);ck('ex34互补',signal.freqz(Bbp,Ab,worN=601)[1]+signal.freqz(Bbs,Ab,worN=601)[1],np.ones(601))
for w1,w2,theta in [(.2*np.pi,.6*np.pi,.4*np.pi),(np.pi/3,2*np.pi/3,np.pi/2)]:
 c=np.tan(theta/2);t1,t2=np.tan(np.array([w1,w2])/2);P=t1*t2;D=t2-t1;v=(1-q)**2+P*(1+q)**2
 for name,Q in [('BP',(D*(1-q*q)-c*v)/(D*(1-q*q)+c*v)),('BS',(v-c*D*(1-q*q))/(v+c*D*(1-q*q)))]:ck('一般'+name+'全通'+str(w1),abs(Q),np.ones(len(q)))
ck('ex35错误反例',(1+1/3)/(1-1/3),2);bad=signal.butter(4,.25);ck('ex36错误边缘',db(mag(*bad,[np.pi/4])),[10*np.log10(2)])
# 逐练习重新计算主要数值
ck('q1',[-20*np.log10(.9),40],[.9151498112135024,40]);ck('q2',bw(1,2,10*np.log10(2),20)[0],4);ck('q3极点实部',np.real(np.roots([1,100*np.sqrt(2),10000])),[-100/np.sqrt(2)]*2);ck('q4映射',np.exp((-.1+.2j)+2j*np.pi),np.exp(-.1+.2j));ck('q5边缘',2*np.tan(np.pi/6),2/np.sqrt(3));ck('q6双线性',signal.bilinear([1],[1,1],fs=.5)[0],[.5,.5]);ck('q8B中心',[800-200,np.sqrt(800*200)],[600,400])
ck('q9',[20*np.log10(1.02/.98),20*np.log10(51)],[.34748,34.1514],5e-5);ck('q10边缘',np.sqrt(1010000)+np.array([-100,100]),[904.9876,1104.9876],5e-5);print('q11 interval',bw(1,3,1,20));ck('q11N',bw(1,3,1,20)[0],3);ck('q12分母',np.convolve([1,1],[1,1,1]),[1,2,2,1]);ck('q13DC',1/np.sqrt(1.25),.8944271909999159);ck('q14',am([.1,0,.2],[1,.6,.2],[0,1,np.sqrt(2)]),[1,.1,0])
r1,r3=np.exp(-.5),np.exp(-1.5);ck('q16冲激',signal.lfilter([0,(r1-r3)/4],[1,-r1-r3,np.exp(-2)],x),.25*(r1**nn-r3**nn));ck('q17重根',signal.lfilter([0,r1/16],[1,-2*r1,r1*r1],x),nn*r1**nn/16);ck('q18尺度',.1*(.2/.1),.2);ck('q19端点',.1/2,.05);ck('q20映射',[(3-6)/(3+6),200*np.arctan(2)],[-1/3,221.4297435588181]);bb,aa=signal.bilinear([4],[1,2,4],fs=1);ck('q21b',bb,[1/3,2/3,1/3]);ck('q21a',aa,[1,0,1/3]);print('q22误差截止',8000/np.pi*np.arctan(np.pi/4));ck('q22预畸变',16000*np.tan(np.pi/4),16000);ck('q23映射',[(16-1)/6,(256-16)/96],[2.5,2.5]);ck('q24映射',[16/5,48/27],[3.2,16/9]);al=np.sqrt(3)-2;ck('q25边缘',mag([(1-al)/2]*2,[1,-al],[2*np.pi/3]),[1/np.sqrt(2)]);ck('q26边缘',mag([(1-al)/2,-(1-al)/2],[1,al],[0,np.pi/3,np.pi]),[0,1/np.sqrt(2),1]);ck('q27极点模',np.sqrt(r0),.5176380902050416)
n2,oc2,ss2=ns['design_lowpass'](12000,1500,3000);ck('q29尺度阶数',n2,N);ck('q29模拟截止',oc2,1.5*oc,1e-10);ck('q29实际数字SOS',ss2,sos,1e-12)
for args in [(8000,2000,1000,1,20),(8000,1000,4000,1,20),(8000,1000,2000,20,1)]:
 try:ns['design_lowpass'](*args)
 except ValueError:ck('非法规格'+str(args),1,1)
 else:raise AssertionError('未拒绝规格')
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');fig,ax=plt.subplots(figsize=(9,4.5));ax.plot(f,20*np.log10(np.maximum(abs(h),1e-7)));ax.axvline(1000,c='gray',ls='--');ax.axvline(2000,c='gray',ls='--');ax.axhline(-1,c='orange',ls=':');ax.axhline(-20,c='red',ls=':');ax.set(xlim=(0,4000),ylim=(-80,3),xlabel='f / Hz',ylabel='20 log10 |H| / dB');ax.set_title('四阶 Butterworth：实际数字响应与指标',fontproperties=font);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(r/'assets/11_iir.png',dpi=180);plt.close(fig)
out={'status':'PASS','checks':len(checks),'max_abs_error':max(c['max_abs_error'] for c in checks),'numpy':np.__version__,'scipy':scipy.__version__,'lowpass':{'N':N,'analog_cutoff_rad_s':oc,'b':b.tolist(),'a':a.tolist(),'sos':sos.tolist(),'edge_attenuation_dB':edge.tolist()},'other_designs':designs,'details':checks}
(r/'重写核验/11_核验结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');(r/'核验/11_设计参数.json').write_text(json.dumps(out['lowpass'],ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks),'max_error',out['max_abs_error'])
