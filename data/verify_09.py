from pathlib import Path
import json,re,cmath
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];s=(r/'09_FFT与蝶形计算.md').read_text();ns={}
for block in re.findall(r'```python\n(.*?)```',s,re.S):exec(compile(block,'正文09代码','exec'),ns)
rec=ns['fft_radix2'];dit=ns['dit_kernel'];dif=ns['dif_kernel'];rev=ns['bitrev_indices'];checks=[]
def ck(name,a,b):
 a=np.asarray(a);b=np.asarray(b);e=float(np.max(abs(a-b)))
 assert np.allclose(a,b,atol=2e-9,rtol=1e-9),(name,a,b,e)
 checks.append({'name':name,'max_abs_error':e})
def D(x,N=None):
 N=len(x) if N is None else N
 return np.exp(-2j*np.pi*np.outer(np.arange(N),np.arange(len(x)))/N)@x
def fft(x):return np.asarray(dit(np.array(x)[rev(len(x))]))
def stages(x,mode):
 N=len(x);z=np.array(x,dtype=complex);out=[]
 if mode=='DIT':z=z[rev(N)];ms=[2**i for i in range(1,N.bit_length())]
 else:ms=[2**i for i in range(N.bit_length()-1,0,-1)]
 for m in ms:
  for start in range(0,N,m):
   for k in range(m//2):
    i=start+k;j=i+m//2;a,b=z[i],z[j];w=np.exp(-2j*np.pi*k/m)
    z[i],z[j]=(a+w*b,a-w*b) if mode=='DIT' else (a+b,(a-b)*w)
  out.append(z.copy())
 return out
def split(Z):
 M=len(Z);R=np.conj(Z[(-np.arange(M))%M]);return (Z+R)/2,(Z-R)/(2j)
def realfft(x):
 N=len(x);M=N//2;Z=fft(np.array(x)[::2]+1j*np.array(x)[1::2]);E,O=split(Z);T=np.exp(-2j*np.pi*np.arange(M)/N)*O;return np.r_[E+T,E-T]
def goertzel(x,w):
 sm2=sm1=0j
 for xx in x:snow=xx+2*np.cos(w)*sm1-sm2;sm2,sm1=sm1,snow
 return np.exp(-1j*w*len(x))*(np.exp(1j*w)*sm1-sm2)
def chirp(x,M,w0,dw,K):
 N=len(x);assert K>=N+M-1
 g=np.zeros(K,complex);h=np.zeros(K,complex);n=np.arange(N);g[:N]=x*np.exp(-1j*w0*n-1j*dw*n*n/2)
 for d in range(-(N-1),M):h[d%K]=np.exp(1j*dw*d*d/2)
 y=np.fft.ifft(np.fft.fft(g)*np.fft.fft(h));k=np.arange(M)
 return y[:M]*np.exp(-1j*dw*k*k/2)
def pipe(x,h,N):
 a=np.pad(x,(0,N-len(x)));b=np.pad(h,(0,N-len(h)));raw=np.array(dif(a))*np.array(dif(b));return np.array(dit(raw,inverse=True))/N
ck('ex1',np.exp(-2j*np.pi*np.array([1,5,3])/4),[-1j,-1j,1j]);ck('ex2',np.exp(-2j*np.pi*np.array([1,2,3])/8),np.array([1-1j,-1j*np.sqrt(2),-1-1j])/np.sqrt(2))
ck('ex3',rec([1,2,3,4]),[10,-2+2j,-2,-2-2j]);ck('ex4',rec([1,1,1,1,0,0,0,0]),D([1,1,1,1,0,0,0,0]))
ck('ex5DIF存储',dif([1,2,3,4]),[10,-2,-2+2j,-2-2j]);n=np.arange(4);ck('ex6奇频分支',D(-4*np.exp(-2j*np.pi*n/8)),D(np.arange(8))[1::2])
ck('ex7DIT一层',stages([1,2,3,4],'DIT')[0],[4,-2,6,-2]);ck('ex8DIF一层',stages([1,2,3,4],'DIF')[0],[4,6,-2,2j])
ck('ex9计数',[8/2*3,8*3],[12,24]);ck('ex10计数',[1024/2*10,1024*10,1024**2,1024*1023],[5120,10240,1048576,1047552])
a=1+1j;b=2-1j;w=-1j;ck('ex11DIT',[a+w*b,a-w*b],[-1j,2+3j]);ck('ex11DIF',[a+b,(a-b)*w],[3,2+1j]);u,v=-1j,2+3j;ck('ex12逆',[(u+v)/2,(u-v)/(2*w)],[a,b])
c=np.sqrt(2);expectedX=[28,-4+4j*(1+c),-4+4j,-4+4j*(c-1),-4,-4-4j*(c-1),-4-4j,-4-4j*(1+c)]
st=stages(np.arange(8),'DIT')
for i,expected in enumerate([[4,-4,8,-4,6,-4,10,-4],[12,-4+4j,-4,-4-4j,16,-4+4j,-4,-4-4j],expectedX]):ck('ex13DIT级'+str(i+1),st[i],expected)
ck('ex14路径',1*(-1)*(-1j),np.exp(-2j*np.pi*7*2/8))
st=stages(np.arange(8),'DIF')
for i,expected in enumerate([[4,6,8,10,-4,-2*c+2j*c,4j,2*c+2j*c],[12,16,-4,4j,-4+4j,4j*c,-4-4j,4j*c],np.array(expectedX)[rev(8)]]):ck('ex15DIF级'+str(i+1),st[i],expected)
ck('ex16重复',fft([1,0,0,0,1,0,0,0]),[2,0,2,0,2,0,2,0]);ck('ex16反重复',fft([1,0,0,0,-1,0,0,0]),[0,2,0,2,0,2,0,2]);ck('ex17倒位',np.array(rev(16))[[1,3,6]],[8,12,6])
rng=np.random.default_rng(3301);x=rng.normal(size=8)+1j*rng.normal(size=8);k=np.array([0,2,1,3]);E=D(x[::2])[k];O=D(x[1::2])[k];T=np.exp(-2j*np.pi*k/8)*O;ck('ex18芯片物理输出',np.r_[E+T,E-T],D(x)[np.r_[k,k+4]])
Onat=D(x[1::2]);ck('ex19接口重接',E+np.exp(-2j*np.pi*k/8)*Onat[k],D(x)[k])
for n in range(8):
 x=np.eye(8)[n];ck('ex20冲激系数列'+str(n),fft(x),np.exp(-2j*np.pi*np.arange(8)*n/8))
nontrivial=lambda N:sum(N//m*sum(not np.isclose(np.exp(-2j*np.pi*k/m).real,0) and not np.isclose(np.exp(-2j*np.pi*k/m).imag,0) for k in range(m//2)) for m in [2**i for i in range(1,N.bit_length())])
ck('ex21非平凡复乘',nontrivial(8),2);p,q,rr=1*3,2*(-4),(1+2)*(3-4);ck('ex22三实乘',(p-q)+1j*(rr-p-q),11+2j)
ck('ex23平均复乘',np.array([64*7,128*8,256*9,512*10])/np.array([35,99,227,483]),[12.8,1024/99,2304/227,5120/483]);ck('ex24标度',fft([.75]*8)/8,[.75,0,0,0,0,0,0,0]);ck('ex25方差',[.25**2+.5**2+1,(.25+.5+1)**2],[21/16,49/16])
ck('ex26N1',fft([3+2j]),[3+2j])
for f in [rec,dit,dif]:
 for x in [[],[1]*6]:
  try:f(x)
  except ValueError:checks.append({'name':f.__name__+'长度拒绝'+str(len(x)),'max_abs_error':0})
  else:raise AssertionError('invalid length accepted')
X=np.array([1+1j,2,3-1j,0]);ck('ex27IFFT',fft(X.conjugate()).conjugate()/4,[1.5,-.5+1j,.5,-.5])
a=np.array([1,2,3,4]);b=np.array([0,1,0,-1]);Z=fft(a+1j*b);ck('ex28Z',Z,[10,2j,-2,-4-2j]);A,B=split(Z);ck('ex28分离A',A,D(a));ck('ex28分离B',B,D(b))
x=np.arange(1,9);ck('ex29打包Z',fft(x[::2]+1j*x[1::2]),[16+20j,-8,-4-4j,-8j]);ck('ex29实FFT',realfft(x),D(x));ck('ex30免置换卷积',pipe([1,2,3],[1,-1],4),[1,1,1,-3])
ck('ex31Goertzel',goertzel([1,2,3,4],np.pi/2),-2+2j);ck('ex32六点',D(np.arange(1,7)),[21,-3+3j*np.sqrt(3),-3+1j*np.sqrt(3),-3,-3-1j*np.sqrt(3),-3-3j*np.sqrt(3)])
x=np.array([0,1,0,0,0]);ck('ex33chirp',chirp(x,5,0,2*np.pi/5,16),D(x))
# 旧练习和新增练习数值
ck('q1旋转',np.exp(-2j*np.pi*np.array([2,6,9])/8),[-1j,1j,(1-1j)/np.sqrt(2)]);ck('q2',fft([1,0,2,0]),[3,-1,3,-1]);ck('q3',fft([1,2,0,0]),[3,1-2j,-1,1+2j]);ck('q4',np.array(rev(16))[[3,6,12]],[12,6,3]);ck('q5',D([1,0,0,0]),[1]*4);ck('q6',[np.log2(256),256/2*8,256*8],[8,1024,2048]);ck('q7',np.fft.ifft([4,0,0,0]),[1]*4);ck('q8模块顺序',rev(4),[0,2,1,3])
a=2+1j;b=1-2j;ck('q9DIT',[a-1j*b,a+1j*b],[0,4+2j]);ck('q9DIF',[a+b,(a-b)*(-1j)],[3-1j,3-1j]);u,v=3+1j,1-3j;ck('q10DIT逆',[(u+v)/2,(u-v)/(-2j)],[2-1j,-2+1j]);ck('q10DIF逆',[(u+v/(-1j))/2,(u-v/(-1j))/2],[3+1j,0])
x=np.array([1,0]*4)
for mode,expected in [('DIT',[[2,0,2,0,0,0,0,0],[4,0,0,0,0,0,0,0],[4,0,0,0,4,0,0,0]]),('DIF',[[2,0,2,0,0,0,0,0],[4,0,0,0,0,0,0,0],[4,4,0,0,0,0,0,0]])]:
 for i,v in enumerate(stages(x,mode)):ck('q11/12'+mode+str(i),v,expected[i])
ck('q13因子',np.exp(-2j*np.pi*np.arange(4)/8),np.exp(-2j*np.pi*2*np.arange(4)/16));ck('q14路径',np.exp(-2j*np.pi*15/8),(1+1j)/np.sqrt(2));ck('q16模块位序',rev(8),[0,4,2,6,1,5,3,7]);ck('q18操作',[16/2*4,16*4,4*32,2*32+2*64,nontrivial(16)],[32,64,128,192,10])
ck('q19逆',np.fft.ifft([2,1+1j,0,1-1j]),[1,0,0,1]);a=np.array([1,0,-1,0]);b=np.array([0,1,0,-1]);Z=fft(a+1j*b);ck('q20打包',Z,[0,4,0,0]);A,B=split(Z);ck('q20A',A,[0,2,0,2]);ck('q20B',B,[0,-2j,0,2j]);ck('q21',realfft([1,0,2,0,3,0,4,0]),[10,-2+2j,-2,-2-2j,10,-2+2j,-2,-2-2j]);ck('q22卷积',pipe([1,2,1],[1,1,1],8),[1,3,4,3,1,0,0,0]);ck('q23缩放',fft([.5]+[0]*15)/16,[.03125]*16);ck('q24Goertzel',goertzel([1,0,-1,0],np.pi/2),2);ck('q25六点',D([1,0,0,1,0,0]),[2,0,2,0,2,0]);ck('q26长度',[7+4-1,2*7+4-2],[10,16])
# 一般复输入、退化N=1/2、未读写污染、非格点相位与chirp负下标
for N in [1,2,4,8,16,32]:
 x=rng.normal(size=N)+1j*rng.normal(size=N);ref=D(x)
 ck('直接复DFTvs递归N'+str(N),rec(x),ref);ck('直接复DFTvsDIT N'+str(N),fft(x),ref);ck('直接复DFTvsDIF N'+str(N),np.asarray(dif(x))[rev(N)],ref);ck('共轭IFFT N'+str(N),fft(ref.conjugate()).conjugate()/N,x)
 if N>=2:
  xr=rng.normal(size=N);ck('半长实FFT N'+str(N),realfft(xr),D(xr))
for w in [.31,1.23,np.pi/2]:
 x=rng.normal(size=11)+1j*rng.normal(size=11);ck('任意频率Goertzel '+str(w),goertzel(x,w),sum(x*np.exp(-1j*w*np.arange(11))))
for N,M,w0,dw in [(5,5,0,2*np.pi/5),(7,4,.31,.071),(11,13,-.2,.137)]:
 x=rng.normal(size=N)+1j*rng.normal(size=N);K=2**int(np.ceil(np.log2(N+M-1)));ck('chirp一般网格'+str((N,M)),chirp(x,M,w0,dw,K),np.exp(-1j*np.outer(w0+dw*np.arange(M),np.arange(N)))@x)
ck('ex35相邻',[rev(64)[19],rev(64)[20],rev(64)[21]],[50,10,42]);ck('q29相邻',[rev(32)[11],rev(32)[12],rev(32)[13],rev(32)[31]],[26,6,22,31])
# 出版用原创教学图：逻辑配对而非复刻原卷扫描图
font=FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc');fig,ax=plt.subplots(figsize=(12,5.3),constrained_layout=True);ax.set_xlim(0,12);ax.set_ylim(-.7,4.1);ax.axis('off')
ax.text(6,3.9,'两个四点倒位模块：每个蝶形跟随真实频率 k',ha='center',fontproperties=font,fontsize=15)
for row,k in enumerate([0,2,1,3]):
 y=3-row
 ax.text(.1,y,f'行 {row}：k={k}',fontproperties=font,va='center',fontsize=11)
 ax.text(2.1,y+.2,f'E[{k}]',ha='center',va='center',bbox=dict(boxstyle='round',fc='#e7f5ff',ec='#1864ab'))
 ax.text(2.1,y-.2,f'O[{k}]',ha='center',va='center',bbox=dict(boxstyle='round',fc='#fff4e6',ec='#d9480f'))
 ax.text(5.2,y,f'T = $W_8^{k}$ O[{k}]',ha='center',va='center',fontproperties=font,bbox=dict(boxstyle='round',fc='#f1f3f5',ec='#868e96'))
 ax.annotate('',(4,y),(2.6,y-.2),arrowprops=dict(arrowstyle='->',color='#d9480f'))
 for yy,text,color in [(y+.21,f'X[{k}] = E[{k}] + T','#1864ab'),(y-.21,f'X[{k+4}] = E[{k}] − T','#d9480f')]:
  ax.annotate('',(8.2,yy),(6.5,y),arrowprops=dict(arrowstyle='->',color=color));ax.text(8.4,yy,text,va='center',color=color,fontsize=12)
 ax.annotate('',(7.4,y+.21),(2.6,y+.2),arrowprops=dict(arrowstyle='->',color='#1864ab',alpha=.4))
ax.text(6,-.5,'所有和输出放上半、差输出放下半时：0, 2, 1, 3, 4, 6, 5, 7',ha='center',fontproperties=font,fontsize=12)
fig.savefig(r/'assets/09_模块位序.png',dpi=160);plt.close(fig)
(r/'重写核验/verify_09结果.json').write_text(json.dumps({'status':'PASS','count':len(checks),'checks':checks,'scope':'正文代码块已实际执行；定义求和与中间层及标度交叉核验'},ensure_ascii=False,indent=2)+'\n')
print('PASS',len(checks),'最大误差',max(c['max_abs_error'] for c in checks))
