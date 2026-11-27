from pathlib import Path
import json,re,importlib.util
import numpy as np
import scipy
from scipy import signal,integrate,special
from numpy.polynomial import chebyshev as ch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];ns={};checks=[]
for code in re.findall(r'```python\n(.*?)```',(r/'12_FIR滤波器设计.md').read_text(),re.S):exec(code,ns)
kl=ns['kaiser_lowpass'];er=ns['equiripple_example']
def ck(name,a,b,tol=1e-10):
 a=np.asarray(a);b=np.asarray(b);e=float(np.max(abs(a-b)))
 assert a.shape==b.shape or a.size==1 or b.size==1,(name,a.shape,b.shape)
 assert np.isfinite(e) and e<tol,(name,a,b,e)
 checks.append({'name':name,'max_abs_error':e})
def truth(name,a):ck(name,int(bool(a)),1)
def H(h,w):return signal.freqz(h,worN=np.asarray(w,dtype=float))[1]
def db(v):return -20*np.log10(v)
def extrema_poly(h,lo,hi):
 K=(len(h)-1)//2;assert len(h)%2==1 and max(abs(h-h[::-1]))<1e-13
 c=np.r_[h[K],2*h[K+1:]];roots=ch.chebroots(ch.chebder(c));valid=[v.real for v in roots if abs(v.imag)<1e-8 and np.cos(hi)<v.real<np.cos(lo)]
 x=np.r_[np.cos(lo),valid,np.cos(hi)];vals=abs(ch.chebval(x,c));return {'min':float(vals.min()),'max':float(vals.max()),'points':len(x)}
sp=importlib.util.spec_from_file_location('oldverify',r/'核验/滤波器核验.py');old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
ck('ex1系数',kl(5,np.pi/2,0,False),[0,1/np.pi,.5,1/np.pi,0]);ck('ex1DC',sum(kl(5,np.pi/2,0,False)),.5+2/np.pi)
ck('ex2偶长',kl(4,np.pi/2,0,False),[.150053,.450158,.450158,.150053],6e-7);ck('ex2Nyquist',abs(H(kl(4,np.pi/2,0),[np.pi])),[0]);ck('ex5Hamming',signal.windows.hamming(5),[.08,.54,1,.54,.08]);ck('ex6Hann',signal.windows.hann(5),[0,.5,1,.5,0])
beta=.5842*(50-21)**.4+.07886*(50-21);M0=(50-8)/(2.285*np.pi/8);ck('ex7beta',beta,4.533514120981248);truth('ex7初阶',46<M0<47);ck('ex7I型M',2*np.ceil(M0/2),48);ck('ex8缩带',42/(2.285*np.pi/16),2*M0)
hlp=kl(5,np.pi/2,0,False);hp=-hlp;hp[2]+=1;ck('ex9高通',hp,[0,-1/np.pi,.5,-1/np.pi,0]);ck('ex10中心',(.75*np.pi-.25*np.pi)/np.pi,.5)
ck('ex11零点',abs(H(np.ones(4)/4,[0,np.pi/2,np.pi])),[1,0,0]);n=np.arange(5);h13=(1+2*np.cos(2*np.pi*(n-2)/5))/5;h14=(1+np.cos(2*np.pi*(n-2)/5))/5
ck('ex13采样',np.fft.fft(h13),np.array([1,1,0,0,1])*np.exp(-2j*np.pi*np.arange(5)*2/5));ck('ex14采样',np.fft.fft(h14),np.array([1,.5,0,0,.5])*np.exp(-2j*np.pi*np.arange(5)*2/5))
ck('ex15手算',kl(7,np.pi/3,0,False),[0,np.sqrt(3)/(4*np.pi),np.sqrt(3)/(2*np.pi),1/3,np.sqrt(3)/(2*np.pi),np.sqrt(3)/(4*np.pi),0])
for L,wc in [(7,np.pi/3),(4,np.pi/2),(6,.7*np.pi)]:
 m=np.arange(L)-(L-1)/2;integ=np.array([integrate.quad(lambda w:np.cos(w*mm),-wc,wc)[0]/(2*np.pi) for mm in m]);ck('逆积分'+str((L,wc)),kl(L,wc,0,False),integ)
ck('ex17首零点',abs(H(np.ones(51),[2*np.pi/51])),[0],1e-12);ck('Gibbs常数',special.sici(np.pi)[0]/np.pi-.5,.08948987223608362);ck('ex19周期窗',signal.windows.hann(5,sym=False),[0,.3454915028125263,.9045084971874737,.9045084971874737,.3454915028125263]);ck('ex20边中心',signal.windows.kaiser(5,3)[[0,2,4]],[1/np.i0(3),1,1/np.i0(3)]);ck('ex20单点',kl(1,.2,0,False),[.2/np.pi]);truth('ex20偶窗峰',max(signal.windows.kaiser(4,3))<1)
w=np.linspace(0,np.pi,50001);q=np.exp(-1j*w);L=9;M=8;R=lambda v: H(np.ones(L),v);wh=.54*R(w)-.23*R(w-2*np.pi/M)-.23*R(w+2*np.pi/M);ck('Hamming移谱公式',wh,H(signal.windows.hamming(L),w),1e-12)
ck('ex21两规范',[1-10**(-1/20),(10**(1/20)-1)/(10**(1/20)+1)],[.10874906186625444,.05750112778453722])
course=[]
for L,cut,win,passed in [(27,.62,'hamming',False),(25,.665,'hamming',True),(29,.62,('kaiser',3.3953210522614574),True),(19,.662,('kaiser',3.2953),False)]:
 h=signal.firwin(L,cut,pass_zero=False,window=win);pb=extrema_poly(h,.7*np.pi,np.pi);sb=extrema_poly(h,0,.54*np.pi);ap=db(pb['min']);ast=db(sb['max']);truth('课件方案判定'+str((L,cut)),(ap<=3 and ast>=40)==passed);course.append({'length':L,'cutoff_over_pi':cut,'window':win,'passband_attenuation':float(ap),'stopband_attenuation':float(ast),'passed':passed});print('课件',L,ap,ast)
 # 独立从理想高通与窗生成
 mm=np.arange(L)-(L-1)/2;ideal=np.sinc(mm)-cut*np.sinc(cut*mm);ww=signal.windows.hamming(L) if win=='hamming' else signal.windows.kaiser(L,win[1]);hh=ideal*ww;hh/=np.dot(hh,(-1.)**np.arange(L));ck('课件手公式交叉'+str(L),abs(H(hh,w)),abs(H(h,w)),1e-12)
h=kl(49,5*np.pi/16,beta);href=signal.firwin(49,1250,window=('kaiser',beta),fs=8000);ck('ex24正文代码对库',h,href);ck('完整系数显示',h[[0,1,2,3,24]],[-.00073661487,-.00062573720,.00061664197,.00216257071,.31249459332],6e-12);ck('完整对称',h,h[::-1]);ck('完整DC',h.sum(),1)
pb=old.band_extrema(h,0,np.pi/4);sb=old.band_extrema(h,3*np.pi/8,np.pi);pb2=extrema_poly(h,0,np.pi/4);sb2=extrema_poly(h,3*np.pi/8,np.pi)
# |A|的零点为幅度最小值，本次独立比较最大阻带、通带最大最小。
ck('极值两方法通带',[pb['min'],pb['max']],[pb2['min'],pb2['max']],1e-12);ck('极值两方法阻带峰',sb['max'],sb2['max'],1e-12);truth('完整通带',pb['min']>=1-.0575011278 and pb['max']<=1+.0575011278);truth('完整阻带',sb['max']<=10**(-50/20));ck('完整阻带dB',db(sb['max']),51.541842,1e-6);ck('完整纹波dB',20*np.log10(pb['max']/pb['min']),.043296,1e-6)
ck('ex25漏峰',abs(H([1,-1],[0,np.pi])),[0,2]);h0=np.array([.2,.6,.2]);ck('ex26调制频移',H(h0*(-1.)**np.arange(3),w),H(h0,w-np.pi));wo=.4*np.pi;ck('ex26余弦调制',H(2*np.cos(wo*(np.arange(3)-1))*h0,w),np.exp(-1j*wo)*H(h0,w-wo)+np.exp(1j*wo)*H(h0,w+wo),1e-12)
ck('ex27中心',.25+2*.5,1.25)
for L in [5,6]:
 m=np.arange(L)-(L-1)/2;hd=np.array([0 if abs(v)<1e-13 else np.cos(np.pi*v)/v-np.sin(np.pi*v)/(np.pi*v*v) for v in m]);ref=np.array([-integrate.quad(lambda w:w*np.sin(w*v),-np.pi,np.pi)[0]/(2*np.pi) for v in m]);ck('微分逆积分'+str(L),hd,ref);ck('微分反对称'+str(L),hd,-hd[::-1]);hh=np.array([0 if abs(v)<1e-13 else (1-np.cos(np.pi*v))/(np.pi*v) for v in m]);ref=np.array([integrate.quad(lambda w:np.sin(w*v),0,np.pi)[0]/np.pi for v in m]);ck('Hilbert逆积分'+str(L),hh,ref)
ck('ex28三点',H([1,0,-1],w),2j*np.exp(-1j*w)*np.sin(w));ck('ex29去延时',H([0,-2/np.pi,0,2/np.pi,0],w)*np.exp(2j*w),-1j*4/np.pi*np.sin(w))
hp=signal.firwin(19,.5,pass_zero=False,window=('kaiser',6));n=np.arange(101);xx=10*np.cos(.1*np.pi*n)+3*np.sin(.8*np.pi*n);yy=signal.lfilter(hp,[1],xx);hs=H(hp,[.1*np.pi,.8*np.pi]);steady=10*np.real(hs[0]*np.exp(.1j*np.pi*n))+3*np.imag(hs[1]*np.exp(.8j*np.pi*n));ck('ex30开启稳态',yy[18:],steady[18:],1e-12);ck('ex30关断长度',len(np.convolve(hp,xx[:20])),38)
AA=np.array([1,1,0,-1]);hh=np.fft.ifft(AA*np.exp(-2j*np.pi*np.arange(4)*1.5/4));ck('ex31系数',hh,(1+np.sqrt(2)*np.array([-1,1,1,-1]))/4);ck('ex31实对称',hh,hh[::-1]);wrong=np.fft.ifft(np.array([1,1,0,1])*np.exp(-2j*np.pi*np.arange(4)*1.5/4));truth('ex31错相位有虚部',max(abs(wrong.imag))>.1);ck('ex32点间泄漏',abs(H(h13,[np.pi])),[.2944271909999159]);ck('ex33均方g',1/4,.25)
ck('ex34四点',np.real(H([1/3,.5,1/3],[0,np.pi/3,2*np.pi/3,np.pi])*np.exp(1j*np.array([0,np.pi/3,2*np.pi/3,np.pi]))),[7/6,5/6,1/6,-1/6]);ck('ex35交错计数',[(27-1)//2+2,(28-2)//2+2],[15,15])
remez=[]
for L in [27,28]:
 hh=er(L);resp=H(hh,w);Ar=np.real(resp*np.exp(1j*w*(L-1)/2));ep=max(abs(Ar[w<=.4*np.pi]-1));es=max(abs(Ar[w>=.6*np.pi]));truth('ex36达标'+str(L),(ep<=.01 and es<=.001)==(L==28));ck('ex36对称'+str(L),hh,hh[::-1]);remez.append({'length':L,'h':hh.tolist(),'delta_p':float(ep),'delta_s':float(es)});print('remez',L,ep,es)
ck('ex37ZOH补偿',np.array([1,(np.pi/4)/np.sin(np.pi/4)])*np.sinc(np.array([0,np.pi/2])/(2*np.pi)),[1,1])
for b1,a1 in [(.2,-.5),(-.3,-1.2)]:
 qi=np.exp(-1j*np.array([0,np.pi/3,2*np.pi/3,np.pi]));D=(1+b1*qi)/(1+a1*qi);mat=np.column_stack([np.ones(4),qi,-D*qi]);coef=np.linalg.lstsq(np.r_[mat.real,mat.imag],np.r_[D.real,D.imag],rcond=None)[0];ck('IIR频率拟合'+str(a1),coef,[1,b1,a1]);truth('IIR稳定判定'+str(a1),(abs(-coef[2])<1)==(a1==-.5))
# 练习逐项核算
ck('q1',kl(7,np.pi/3,0,False)[2:5],[np.sqrt(3)/(2*np.pi),1/3,np.sqrt(3)/(2*np.pi)]);ck('q2Hann',signal.windows.hann(5)[[0,2,4]],[0,1,0]);ck('q3类型',[2*np.ceil(31.2/2),33,16],[32,33,16]);ck('q4尺度',42/(2.285*.1),2*42/(2.285*.2));ck('q5高通',H([-.1,-.2,.6,-.2,-.1],[0,np.pi]),[0,.8]);ck('q6偶长Nyquist',H(signal.windows.hamming(20),[np.pi]),[0],1e-12);ck('q7时间',[24/8000,24/16000],[.003,.0015])
ck('q9DC',1/3+3*np.sqrt(3)/(2*np.pi),1.160327,6e-7);ck('q11主瓣比',(4*np.pi/81)/(4*np.pi/41),41/81);ck('q12错末值',.54-.46*np.cos(12*np.pi/7),.253195,6e-7);ck('q13零beta',signal.windows.kaiser(4,0),np.ones(4));print('q14初估',52/(2.285*.1*np.pi));ck('q14M',2*np.ceil((52/(2.285*.1*np.pi))/2),74);ck('q15delta',[(10**(.5/20)-1)/(10**(.5/20)+1),1-10**(-.5/20)],[.0287744,.0559391],6e-8);ck('q16中心',1-.62,.38);ck('q17真实dB',db(.0102),39.8280,5e-5)
ck('q18反转',np.array([0,1,0])-h0,[-.2,.4,-.2]);ck('q18调制',h0*(-1.)**np.arange(3),[.2,-.6,.2]);ck('q19BP',kl(5,.75*np.pi,0,False)-kl(5,.25*np.pi,0,False),[-1/np.pi,0,.5,0,-1/np.pi]);ck('q20中心',2/3+1/3,1);ck('q21频响',H([.5,0,-.5],w),1j*np.exp(-1j*w)*np.sin(w));ck('q22Hilbert',H([0,-2/np.pi,0,2/np.pi,0],[np.pi/2])*np.exp(1j*np.pi),[-1j*4/np.pi]);ck('q23长度',20+19-1,38);ck('q24IDFT',np.fft.ifft([1,1,0,1]),[.75,.25,-.25,.25]);ck('q25IDFT',np.fft.ifft(np.array([1,.5,0,-.5])*np.exp(-2j*np.pi*np.arange(4)*1.5/4)),(1+np.array([-1,1,1,-1])/np.sqrt(2))/4);ck('q26均方导数',2*(1/3)-2/3,0);ck('q27权重',.02/.001,20);ck('q28交错',15+2,17);ck('q29归一后误差',1-(3+4*np.cos(np.pi/3))/7,2/7);ck('q30直流未归一',sum(np.ones(8)),8)
for L,wc,b in [(1,.4,0),(2,.2,2),(8,.7,3),(31,.4*np.pi,5)]:
 ck('正文代码多组'+str(L),kl(L,wc,b),signal.firwin(L,wc,window=('kaiser',b),fs=2*np.pi),1e-12)
for args in [(0,.5,2),(4.5,.5,2),(5,0,2),(5,.5,-1)]:
 try:kl(*args)
 except ValueError:ck('非法参数'+str(args),1,1)
 else:raise AssertionError('未拒绝参数')
# 保存设计及独立极值方法证据
par={'length':49,'order':48,'h':h.tolist(),'beta':float(beta),'fs_Hz':8000,'fc_Hz':1250,'delay_samples':24,'delay_s':.003,'passband_extrema':pb,'stopband_extrema':sb,'chebyshev_extrema_crosscheck':{'passband':pb2,'stopband':sb2},'stopband_attenuation_dB':float(db(sb['max'])),'passband_ripple_dB':float(20*np.log10(pb['max']/pb['min'])),'passed':True,'numpy':np.__version__,'scipy':scipy.__version__}
(r/'核验/12_设计参数.json').write_text(json.dumps(par,ensure_ascii=False,indent=2)+'\n')
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].stem(np.arange(49),h,basefmt=' ');ax[0].set(xlabel='n',ylabel='h[n]');ax[0].set_title('49点 Kaiser 核：中心24',fontproperties=font);f=np.linspace(0,4000,10001);ah=abs(H(h,2*np.pi*f/8000));ax[1].plot(f,20*np.log10(np.maximum(ah,1e-6)));ax[1].axvline(1000,c='gray',ls='--');ax[1].axvline(1500,c='gray',ls='--');ax[1].axhline(-50,c='red',ls=':');ax[1].set(xlabel='f / Hz',ylabel='20 log10 |H| / dB',ylim=(-100,2));ax[1].set_title('实际幅频与50dB阻带指标',fontproperties=font)
for aa in ax:aa.grid(alpha=.2)
fig.tight_layout();fig.savefig(r/'assets/12_fir.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4))
for L in [31,61,121]:
 hh=kl(L,np.pi/2,0,False);ww=np.linspace(.35*np.pi,.65*np.pi,2001);A=np.real(H(hh,ww)*np.exp(1j*ww*(L-1)/2));ax[0].plot(ww/np.pi,A,label=f'L={L}')
ax[0].axvline(.5,c='gray',ls=':');ax[0].set(xlabel='omega / pi',ylabel='A(omega)');ax[0].set_title('加长矩形截断：超调仍在',fontproperties=font);ax[0].legend()
for item in remez:
 L=item['length'];hh=np.array(item['h']);A=np.real(H(hh,w)*np.exp(1j*w*(L-1)/2));E=np.where(w<=.4*np.pi,1-A,-10*A);E[(w>.4*np.pi)&(w<.6*np.pi)]=np.nan;ax[1].plot(w/np.pi,E,label=f'L={L}')
ax[1].set(xlabel='omega / pi',ylabel='weighted error');ax[1].set_title('等波纹：27点未过，28点达标',fontproperties=font);ax[1].legend()
for aa in ax:aa.grid(alpha=.2)
fig.tight_layout();fig.savefig(r/'assets/12_截断与等波纹.png',dpi=180);plt.close(fig)
out={'status':'PASS','checks':len(checks),'max_abs_error':max(c['max_abs_error'] for c in checks),'numpy':np.__version__,'scipy':scipy.__version__,'course_highpass':course,'remez':remez,'design':par,'details':checks};(r/'重写核验/12_核验结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks),'max_error',out['max_abs_error'])
