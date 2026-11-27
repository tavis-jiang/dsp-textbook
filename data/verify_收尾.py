from pathlib import Path
import numpy as np,json
from scipy import signal
checks=[]
def ck(name,a,b,tol=1e-12):
 err=float(np.max(abs(np.asarray(a)-np.asarray(b))));assert err<tol,(name,err);checks.append({'name':name,'max_abs_error':err})
ck('增强核保留直流',5-8*.5,1);ck('纯高通核常数抑制',4-8*.5,0)
n=np.arange(30);ck('1.9pi正确别名',np.cos(.1*np.pi*n),np.cos(1.9*np.pi*n))
assert abs(np.cos(.1*np.pi)-np.cos(.9*np.pi))>1
checks.append({'name':'.9pi错误别名反例','max_abs_error':0.})
x=np.array([1,2,-1,0,3.]);ck('因果累加和与递推',np.cumsum(x),signal.lfilter([1],[1,-1],x))
ck('双线性高通边缘',signal.freqz([2/3,-2/3],[1,-1/3],worN=[0,np.pi])[1],[0,1]);ck('双线性高通极点',np.roots([1,-1/3]),[1/3])
p=Path(__file__).with_name('收尾_核验结果.json');p.write_text(json.dumps({'status':'PASS','checks':len(checks),'details':checks},ensure_ascii=False,indent=2)+'\n');print('PASS',len(checks))
