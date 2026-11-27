from pathlib import Path
import json,math
from fractions import Fraction as F
checks=[]
def check(name,actual,expected):
 assert actual==expected,(name,actual,expected)
 checks.append({'检查':name,'实际':str(actual),'期望':str(expected),'通过':True})
def seq(d):return lambda n:d.get(n,0)
def values(fn,a,b):return {n:fn(n) for n in range(a,b+1) if fn(n)!=0}
x=seq({-1:2,0:-1,1:3})
check('例1-1采样率/二号时刻/跨度',(F(1,1)/F(1,2),2+2*F(1,2),3*F(1,2)),(F(2),F(3),F(3,2)))
check('例1-2反求编号',(F(2)/F(1,4),F(21,10)/F(1,4)),(F(8),F(42,5)))
check('例1-6延迟',values(lambda n:x(n-2),-5,5),{1:2,2:-1,3:3})
v=seq({0:1,1:-3,2:4})
check('例1-7相加/乘法',(values(lambda n:x(n)+v(n),-4,4),values(lambda n:x(n)*v(n),-4,4)),({-1:2,2:4},{0:-1,1:-9}))
c=seq(dict(zip(range(-4,3),[1,-2,4,6,-5,8,10])))
check('PPT物理25-26课件例', [3*c(n+2)+c(n-4) for n in range(-6,7)],[3,-6,12,18,-15,24,31,-2,4,6,-5,8,10])
check('例1-9半整数中心',values(lambda n:x(1-n),-4,4),{0:3,1:-1,2:2})
a=seq({n:n+3 for n in range(-2,3)})
check('例1-11两支路组合',values(lambda n:a(2-n)+2*a(2*n+1),-8,8),{-1:4,0:13,1:4,2:3,3:2,4:1})
check('例1-12奇相位',values(lambda n:a(2*n+1),-5,5),{-1:2,0:4})
q=seq({0:2,1:-1,2:3})
def up(fn,I):return lambda n:fn(n//I) if n%I==0 else 0
check('例1-14插零3',values(up(q,3),-4,10),{0:2,3:-1,6:3})
check('例1-15插零3再抽取2',values(lambda n:up(q,3)(2*n),-5,7),{0:2,3:3})
z=seq({0:0,1:2,2:2,3:0})
check('例1-16平滑差分',([F(z(n)+z(n-1),2) for n in range(4)],[z(n)-z(n-1) for n in range(4)]),([0,1,2,1],[0,2,0,-2]))
check('习题1-2', (F(1000,2500),3+7*F(2,5),F(4)/F(2,5),F(41,10)/F(2,5)),(F(2,5),F(29,5),F(10),F(41,4)))
check('习题1-3端点样本数',(len([n for n in range(20) if F(n,800)<=F(1,100)]),len([n for n in range(20) if F(n,800)<F(1,100)])),(9,8))
check('习题1-5三个变换',(values(lambda n:x(n+2),-6,6),values(lambda n:x(-n),-6,6),values(lambda n:x(1-n),-6,6)),({-3:2,-2:-1,-1:3},{-1:3,0:-1,1:2},{0:3,1:-1,2:2}))
check('习题1-6对齐运算',values(lambda n:2*x(n)-v(n),-5,5),{-1:4,0:-3,1:9,2:-4})
check('习题1-7整数筛选',values(lambda n:a(2*n-1),-5,5),{0:2,1:4})
check('习题1-8插零4',values(up(seq({0:1,1:2,2:4}),4),-5,12),{0:1,4:2,8:4})
t=seq({1:1});check('习题1-9不交换',(values(lambda n:t(2*n-1),-4,4),values(lambda n:t(2*n-2),-4,4)),({1:1},{}))
y=seq({0:2,2:-1,5:4});check('习题1-11逆映射',values(lambda m:y(3-m),-6,7),{-2:4,1:-1,3:2})
r=seq({0:1,1:-1,2:1});check('习题1-12周期化后相等',[r((n-3)%7)==r((n+4)%7) for n in range(-14,15)],[True]*29)
t=seq({0:1,1:2,2:3,3:4});check('习题1-13两种次序',(values(lambda n:up(t,2)(2*n),-3,7),values(up(lambda n:t(2*n),2),-3,7)),({0:1,1:2,2:3,3:4},{0:1,2:3}))
check('习题1-14量化码率',(F(1,10)*math.floor(F(26,100)/F(1,10)),F(2,10)-F(26,100),2000*4),(F(1,5),F(-3,50),8000))
check('习题1-15采样率',1/F(6,10000),F(5000,3))
for n in range(5):check('综合同步时间'+str(n),F(2)+F(1,5)*(3*n+2),F(12,5)+F(3,5)*n)
result={'日期':'2026-11-27','检查数':len(checks),'结果':checks,'局限':'定义、未知域和不可逆性依赖正文逻辑审查；不声称有限计算证明一般性结论'}
Path(__file__).with_name('01_结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('PASS',len(checks))
