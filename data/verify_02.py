from pathlib import Path
from fractions import Fraction as F
import json
C=[]
def ck(name,a,b):
 assert a==b,(name,a,b);C.append({'项目':name,'实际':str(a),'期望':str(b),'通过':True})
u=lambda n:int(n>=0);delta=lambda n:int(n==0)
ck('窗口端点',[u(n+2)-u(n-3) for n in range(-3,5)],[0,1,1,1,1,1,0,0])
ck('指数窗口',[F(1,2)**(n+2)*(u(n+2)-u(n-3)) for n in range(-2,3)],[1,F(1,2),F(1,4),F(1,8),F(1,16)])
x={-1:1,0:2,1:3};ck('例2-3偶奇',([F(x[n]+x[-n],2) for n in range(-1,2)],[F(x[n]-x[-n],2) for n in range(-1,2)]),([2,2,2],[-1,0,1]))
x={1:2+1j};cs=lambda n:(x.get(n,0)+complex(x.get(-n,0)).conjugate())/2;ca=lambda n:(x.get(n,0)-complex(x.get(-n,0)).conjugate())/2
ck('例2-20复分解',([cs(n) for n in [-1,0,1]],[ca(n) for n in [-1,0,1]]),([1-.5j,0,1+.5j],[-1+.5j,0,1+.5j]))
ck('例2-22双边能量闭式',1+2*F(1,4)/(1-F(1,4)),F(5,3))
ck('例2-22平方和功率',[F(sum(n*n for n in range(-k,k+1)),2*k+1) for k in [1,2,5,10]],[F(k*(k+1),3) for k in [1,2,5,10]])
ck('题2-9窗口能量',sum(F(1,3)**(2*n) for n in range(4)),F(820,729))
x={0:1+2j,1:2-1j};cs=lambda n:(x.get(n,0)+complex(x.get(-n,0)).conjugate())/2;ca=lambda n:(x.get(n,0)-complex(x.get(-n,0)).conjugate())/2
ck('题2-10共轭对称', [cs(n) for n in [-1,0,1]],[1+.5j,1,1-.5j]);ck('题2-10共轭反对称',[ca(n) for n in [-1,0,1]],[-1-.5j,2j,1-.5j])
ck('题2-11周期功率',F(sum(z*z for z in [1,2,-1,-2]),4),F(5,2))
ck('题2-14标定',((7-3)//2,F(2,100)/2),(2,F(1,100)))
ck('题2-18逆求能量',[F(c*c)*(1+F(1,4))/(1-F(1,4)) for c in [-3,3]],[15,15])
# Independent recursion versus closed form for fixed state, then superposition.
def recur(x,a,init):
 y=[];v=init
 for z in x:v=a*v+z;y.append(v)
 return y
x=[F(2),F(-1),F(3),F(0),F(4)];a=F(1,2);init=F(2)
ck('例2-23闭式与递推',recur(x,a,init),[a**(n+1)*init+sum(a**(n-k)*x[k] for k in range(n+1)) for n in range(len(x))])
x2=[F(-1),F(3),F(0),F(2),F(-4)];p=F(3);q=F(-2)
ck('题2-17零状态叠加',recur([p*u+q*v for u,v in zip(x,x2)],a,0),[p*u+q*v for u,v in zip(recur(x,a,0),recur(x2,a,0))])
ck('题2-17非零初始反例',recur([0],a,1),[F(1,2)])
for k in [1,2,5,10]:
 ck('固定起点累加反例'+str(k), (sum(delta(r+1) for r in range(k+1)),sum(delta(r) for r in range(k+1))),(0,1))
result={'日期':'2026-11-27','检查数':len(C),'检查':C,'一般性证明':'正文以任意输入、任意系数、任意延迟、不等式和合法反例证明；本脚本只交叉核对算例'}
Path(__file__).with_name('02_结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('PASS',len(C))
