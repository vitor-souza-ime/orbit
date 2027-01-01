MODE = "PAPER"
SAVE_TO_DRIVE = True
MAX_MINUTES = 0
ALL_TRACES = False
OUTPUT_ROOT = ""
SHOW_FIGURES = True

import os, sys, subprocess, tempfile, venv, platform
from pathlib import Path
def run_orbit(program):
    on_colab = 'google.colab' in sys.modules or bool(os.environ.get('COLAB_RELEASE_TAG'))
    kaggle = Path('/kaggle/working').exists()
    if OUTPUT_ROOT:
        root=Path(OUTPUT_ROOT).expanduser()
    elif on_colab and SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
        root=Path('/content/drive/MyDrive/ORBIT_v0_results')
    else:
        root=(Path('/kaggle/working') if kaggle else Path.cwd())/'ORBIT_v0_results'
    root=root.resolve()
    if MODE not in ('SMOKE','PILOT','DEVELOPMENT','PAPER') or MAX_MINUTES<0:raise ValueError("Check MODE and MAX_MINUTES")
    if not sys.platform.startswith('linux') or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError("Use a Linux x86-64 CPU, e.g. a Colab hosted runtime.")
    root.mkdir(parents=True,exist_ok=True)
    print('Results:',root,'| Python',sys.version.split()[0],flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',
             MUJOCO_GL='egl',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    env.pop('PYTHONPATH',None)
    with tempfile.TemporaryDirectory(prefix='orbit_v0_') as td:
        base=Path(td)
        venv.EnvBuilder(with_pip=False).create(base)
        py=str(base/'bin'/'python')
        deps=['numpy==2.3.5','scipy==1.17.0','matplotlib==3.10.8','casadi==3.8.2','mujoco==3.11.0','bsk==2.13.0','ruckig==0.19.4']
        print('Installing binary wheels in a temporary environment. Internet access is required.',flush=True)
        install=[sys.executable,'-m','pip','--python',py,'install','--only-binary=:all:','--disable-pip-version-check','-q',*deps]
        try:subprocess.run(install,env=env,cwd=td,check=True)
        except subprocess.CalledProcessError:
            print('Check Internet access and select a Python 3.12 Linux runtime. Existing results are untouched.')
            raise
        script=base/'engine.py';script.write_text(program,encoding='utf8')
        cmd=[py,'-u',str(script),MODE,str(root),str(MAX_MINUTES),str(int(ALL_TRACES))]
        with subprocess.Popen(cmd,cwd=td,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            out=None
            try:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    if line.startswith('Checkpoint folder '):out=Path(line[len('Checkpoint folder '):].strip())
                if proc.wait():raise RuntimeError("ORBIT exited early. See the log above. Completed cases remain on disk.")
            except BaseException:
                if proc.poll() is None:proc.terminate()
                raise
        if SHOW_FIGURES and 'IPython' in sys.modules and out:
            from IPython.display import display,Image
            for name in ('sequence.png','telemetry.png','tradeoff.png'):
                if (out/name).is_file():display(Image(filename=str(out/name),width=850))


ENGINE = r'''"""ORBIT v0 | Finite-library pre-contact retreat experiment. All physical quantities in SI."""
import os,sys,time,math,json,csv,hashlib,zipfile,platform,io,itertools
from pathlib import Path
import numpy as np
import casadi as ca
ca.GlobalOptions.setNumpyMode(-1)
import mujoco as mj
from scipy.spatial.transform import Rotation
from importlib.metadata import version
from functools import lru_cache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VER="0"
DT=.01
Q0=np.array([0.,-1.235,0,2.28,0,-1.045,0])
L=np.array([.155,.385,.16,.395,.155,.16,.145])
AX=np.eye(3)[[2,1,0,1,0,1,2]]
MASS=np.array([1.,1.8,.8,1.6,.70,.65,.80])
M0=108. # bus and rotors
MOUNT=np.array([.43,0,.12])
JW=.012
HMAX=1.8
TW=1.05
TJ=np.array([6.,6.,4.,5.,3.,3.,2.])
QL=np.array([2.6,2.5,2.6,2.75,2.6,2.4,2.6])
VL=1.55
TIMES=[2.4,3.6,5.2]
RET=[1.8,2.9,4.2]
BENDS=[0.,-.095,.095]
RHO=.10
GAP=.008
NCHK=11
NR=25
METHODS=['Fast-fixed','Reactive','Min-torque','Forward-reserve','Ruckig','Grid-0','Grid-10','Retimed','ORBIT']
LABELS=['Nominal','Slow spin','Fast spin','Tracking loss','Late abort','Wheel preload','Inertia error','Combined']
EYE=np.eye(3)

def case(s,k):
    rng=np.random.default_rng([71037,s,k])
    center=np.array([2.26,0.,.22])+rng.uniform([-.034,-.055,-.04],[.034,.055,.04])
    rate=rng.choice([-1.,1.])*rng.uniform(*[(0,0),(.018,.04),(.065,.102),(.04,.06),(.02,.055),(.0,.033),(.01,.05),(.05,.091)][s-1])
    phi=rng.uniform(-.08,.08)
    f=rng.uniform(.3,.82) if s!=5 else rng.uniform(.80,.96)
    h=rng.uniform(-.22,.22,3)
    if s in [6,8]:
        h[1]=rng.choice([-1,1])*rng.uniform(.68,.885)
    scale=rng.uniform(.76,1.24,7) if s in [7,8] else np.ones(7)
    delay=.16 if s in [4,8] else 0.
    # During loss of target updates the true spin changes, with a continuous phase.
    dw=rng.choice([-1.,1.])*rng.uniform(.02,.065) if delay else 0.
    return dict(s=s,k=k,c=center.tolist(),w=rate,phi=phi,f=f,h=(h*HMAX).tolist(),
                scale=scale.tolist(),delay=delay,dw=dw,deadline=(RET[k%3] if s in (5,6,8) else RET[-1]))
def normal(a):
    return np.stack([np.cos(a),np.sin(a),np.zeros_like(a)],axis=-1)

def symbolic():
    # Zero base angular velocity, zero linear momentum. Wheel spin carries H0 - H_arm.
    q=ca.SX.sym('q',7); v=ca.SX.sym('v',7); a=ca.SX.sym('a',7)
    p=ca.DM(MOUNT); R=ca.DM.eye(3); w=ca.DM.zeros(3,1)
    com=ca.DM.zeros(3,1); data=[]; pts=[p]
    for i,(ax,l,m) in enumerate(zip(AX,L,MASS)):
        w=w+ca.mtimes(R,ax)*v[i]
        K=ca.skew(ca.DM(ax))
        R=R@(ca.DM.eye(3)+ca.sin(q[i])*K+(1-ca.cos(q[i]))*(K@K))
        r=p+R[:,0]*l/2
        com=com+m*r
        data.append((r,R,w,m,l))
        p=p+R[:,0]*l; pts.append(p)
    com=com/(M0+sum(MASS))
    com0=ca.Function('com0',[q],[com])(Q0)
    b=com0-com
    db=ca.jtimes(b,q,v)
    T=.5*M0*ca.dot(db,db); H=ca.SX.zeros(3,1)
    for r,U,omega,m,l in data:
        dr=ca.jtimes(r,q,v)+db
        J=U@ca.diag(ca.DM(inert(m,l)))@U.T
        T+=.5*(m*ca.dot(dr,dr)+ca.dot(omega,J@omega))
        H+=ca.cross(r,m*dr)+J@omega
    def derivative(y):
        return ca.jtimes(y,q,v)+ca.jtimes(y,v,a)
    tau=derivative(ca.gradient(T,v))-ca.gradient(T,q)
    # Proxy geometry. Cover the arm by spheres spaced <= 6 cm.
    A=ca.horzcat(*pts)
    dyn=ca.Function('dyn',[q,v,a],[ca.vertcat(-H,-derivative(H),tau,b,ca.reshape(A,24,1))],{'cse':True})
    goal=ca.SX.sym('goal',6)
    # Pose is constrained in position and tool direction, roll is free.
    obj=ca.sumsqr(q-Q0)+.3*ca.sumsqr(q[[2,4]])
    nlp=dict(x=q,p=goal,f=obj,g=ca.vertcat(p+b-goal[:3],R[1:,0]-goal[4:]))
    solver=ca.nlpsol('ik','ipopt',nlp,{'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-9,
            'ipopt.max_iter':90,'print_time':False,'error_on_fail':False})
    # Search the redundant endpoint manifold. Penalize momentum along a
    # unit-duration path in both directions, weighted by the wheel headroom.
    global MIK
    mph=ca.Function('mph',[q,v],[H])
    weight=ca.SX.sym('weight',3)
    delta=q-ca.DM(Q0)
    cost=0
    for t in (.15,.50,.85):
        cost+=ca.sumsqr(weight*mph(ca.DM(Q0)+t*delta,delta))
    nlp['f']=.025*obj+cost/3
    nlp['p']=ca.vertcat(goal,weight)
    MIK=ca.nlpsol('momentum_ik','ipopt',nlp,{'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-8,
        'ipopt.max_iter':75,'print_time':False,'error_on_fail':False})
    global PATHIK
    # Momentum-weighted curve in joint space. Roll at the approach endpoint is free.
    d=q-ca.DM(Q0)
    B=ca.SX.sym("B",7);C=ca.SX.sym("C",7)
    y=ca.SX.sym("y")
    curve=ca.DM(Q0)+y*d+4*y*(1-y)*(B+(2*y-1)*C)
    tang=ca.jacobian(curve,y)
    loss=ca.Function("cost",[q,B,C,y,weight],[ca.sumsqr(weight*mph(curve,tang))])
    cost=sum(loss(q,B,C,t,weight) for t in np.linspace(.025,.975,7))/7
    nlp['x']=ca.vertcat(q,B,C)
    nlp['g']=ca.vertcat(nlp['g'],d[3]+4*(B[3]-C[3]),2*d[3]+4*(B[3]+C[3]))
    nlp['f']=.004*obj+.015*ca.sumsqr(B)+.05*ca.sumsqr(C)+cost
    PATHIK=ca.nlpsol('curve_ik','ipopt',nlp,{'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-7,
        'ipopt.max_iter':28,'ipopt.acceptable_tol':1e-5,
        'print_time':False,'error_on_fail':False})
    return dyn,solver

def inert(m,l):
    return m*np.array([.001,(l*l+.005)/12,(l*l+.005)/12])
def spheres():
    W=[]; ids=[]
    for i,l in enumerate(L):
        for f in np.linspace(0,1,math.ceil(l/.06)+1):
            W.append((1-f)*np.eye(8)[i]+f*np.eye(8)[i+1]); ids.append(i)
    ids=np.array(ids)
    return np.array(W),np.where((ids[:,None]-ids[None,:])>=2)
W,(I1,I2)=spheres()
def timed_curve(z,scalars):
    x,v,a=scalars
    B=np.asarray(z['B']);C=np.asarray(z['C'])
    d=np.asarray(z['q'])-Q0
    u=4*x*(1-x);du=4-8*x
    F=B+(2*x-1)*C
    tangent=d+du*F+2*u*C
    return (Q0+x*d+u*F,v*tangent,a*tangent+v*v*(-8*F+4*du*C))
def progress(T,n,warping=0.):
    t=np.linspace(0,1,n)[None,:,None]
    p=(t**3*(10+t*(-15+6*t)),30*t*t*(1-t)**2/T,60*t*(1-t)*(1-2*t)/(T*T))
    return tuple(y-warping*b/T**i for i,(y,b) in enumerate(zip(p,warp(n))))
def arc(cfg,T,q):
    n=normal(cfg['phi']+cfg['w']*T)
    g=np.r_[cfg['c']-.59*n,n]
    wt=1./np.maximum(1-np.abs(cfg['h'])/HMAX-RHO,.05)
    lim=np.r_[QL,np.full(7,.35),np.full(7,.18)]
    x=PATHIK(x0=np.r_[q,np.zeros(14)],p=np.r_[g,wt/wt.max()],lbx=-lim,ubx=lim,lbg=[0.]*5+[-10.,-10.],ubg=0)
    if not np.isfinite(float(x['f'])) or np.max(np.abs(x['g'][:5]))>1e-5:return
    q,B,C=np.split(np.array(x["x"]).ravel(),3)
    if np.linalg.multi_dot(Rotation.from_rotvec(AX*q[:,None]).as_matrix())[:,0]@n<0:return
    return dict(T=T,b=0.,q=q.tolist(),B=B.tolist(),C=C.tolist())

def geometry(P,b,R,c,theta):
    # Minimum modeled clearances. Arm vs bus/panels, target front plane, handle,
    # handle stem enclosed by a sphere, and nonadjacent links. R maps body to world.
    n=normal(theta)
    loc=W@P
    bus=loc[:,:,0].min(axis=1)-.335-.055
    world=loc@R.swapaxes(-1,-2)+b[:,None,:]
    tip=world[:,-1,:]
    proj=np.einsum('nki,ni->nk',world-c,n)
    plane=-.30-proj.max(axis=1)-.055
    diff=world-(c-.383*n)[:,None,:]
    handle=np.sqrt(np.einsum('nki,nki->nk',diff,diff).min(axis=1))-.055-.109
    # Chunking limits peak RAM in batched branch evaluation.
    def selfdist(z):
        d=z[:,I1]-z[:,I2]
        return np.sqrt(np.einsum('nki,nki->nk',d,d).min(axis=1))-.11
    selfg=np.concatenate([selfdist(loc[i:i+160]) for i in range(0,len(loc),160)])
    return np.minimum.reduce([bus,plane,handle,selfg]),tip,np.minimum(plane,handle)

def hermite(q,v,a,end,T,n,bend=0.):
    # Batch of C2 quintics with a sixth-degree zero-end-derivative shape perturbation.
    q,v,a,end=[np.asarray(z).reshape(-1,1,7) for z in (q,v,a,end)]
    T=np.array(T).reshape(-1,1,1)
    d=end-q; u=T*v; r=T*T*a
    B=np.asarray(bend).reshape(-1,1,1)*np.array([0,1,0,-.45,0,-.55,0])
    coef=[q,u,r/2,10*d-6*u-1.5*r+64*B,-15*d+8*u+1.5*r-192*B,6*d-3*u-.5*r+192*B,-64*B]
    t=np.linspace(0,1,n)[None,:,None]
    return tuple(sum(coef[i]*(math.factorial(i)/math.factorial(i-o))*t**(i-o) for i in range(o,7))/T**o for o in range(3))

# Optional compiled evaluator. Only the locally generated symbolic function and
# the fixed geometry checks below are compiled. No downloaded code is compiled here.
import ctypes,subprocess,tempfile,shutil
FAST=None
def compile_screen():
    global FAST
    if not shutil.which("gcc") or os.getenv("ORBIT_NO_C")=="1":return
    old=os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            DYN.generate("dyn.c",{"with_header":True})
            with open('dyn.c','a') as cf:
                cf.write(r"""
#include <math.h>
#include "dyn.h"
void batch(int B,int N,const double *q,const double *v,const double *a,
 const double *theta,const double *c,const double *h0,const double *ql,
 const double *tj,const double *limits,const double *weights,int ns,const int *pairs,int np,
 double *out,double *tip){
  const double *args[dyn_SZ_ARG]; double *res[dyn_SZ_RES];
  casadi_int iw[dyn_SZ_IW+1]; double w[dyn_SZ_W+1],f[40],r[128][3];
  res[0]=f;
  const double tw=limits[0],hmax=limits[1],vl=limits[2],gap=limits[3];
  for(int b=0;b<B;b++){
    int ok=1;double ph=0,pt=0;
    for(int i=b*N;i<(b+1)*N;i++){
      args[0]=q+7*i;args[1]=v+7*i;args[2]=a+7*i;
      dyn(args,res,iw,w,0);
      for(int j=0;j<3;j++){
        ph=fmax(ph,fabs(f[j]+h0[j]));pt=fmax(pt,fabs(f[3+j]));
        tip[3*i+j]=f[37+j]+f[13+j];
      }
      for(int j=0;j<7;j++)
        if(fabs(q[7*i+j])>ql[j]||fabs(v[7*i+j])>vl||fabs(f[6+j])>tj[j])ok=0;
      if(!ok||pt>tw)continue;
      double co=cos(theta[i]),sn=sin(theta[i]);
      for(int l=0;l<ns;l++){
        int id=(int)weights[2*l];double t=weights[2*l+1];
        for(int j=0;j<3;j++)r[l][j]=(1-t)*f[16+id*3+j]+t*f[19+id*3+j];
        double x=r[l][0]+f[13]-c[0],y=r[l][1]+f[14]-c[1],z=r[l][2]+f[15]-c[2];
        if(r[l][0]<.390+gap||x*co+y*sn>-.355-gap)ok=0;
        x+=.383*co;y+=.383*sn;
        if(x*x+y*y+z*z<(.164+gap)*(.164+gap))ok=0;
      }
      for(int l=0;l<np;l++){
        double *p=r[pairs[2*l]], *s=r[pairs[2*l+1]];
        double x=p[0]-s[0],y=p[1]-s[1],z=p[2]-s[2];
        if(x*x+y*y+z*z<(.11+gap)*(.11+gap)){ok=0;break;}
      }
    }
    out[2*b]=(ok&&pt<=tw)?1.-ph/hmax:-INFINITY;out[2*b+1]=pt;
  }
}
""")
            subprocess.run(['gcc','-O2','-fPIC','-shared','dyn.c','-lm','-o','eval.so'],check=True,capture_output=True)
            fun=ctypes.CDLL(os.path.abspath('eval.so')).batch
            arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
            fun.argtypes=[ctypes.c_int]*2+[arr]*10+[ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),ctypes.c_int,arr,arr]
            fun.restype=None
            FAST=fun
    except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
        print("Fallback to array evaluator",exc,flush=True)
    finally:os.chdir(old)
WP=np.array([(i,t) for i,l in enumerate(L) for t in np.linspace(0,1,math.ceil(l/.06)+1)])
PP=np.ascontiguousarray(np.column_stack((I1,I2)),dtype=np.int32)
LIMITS=np.array([TW,HMAX,VL,GAP])
def evaluate(paths,t,cfg):
    if not all(np.isfinite(a).all() for a in paths):raise ArithmeticError("Nonfinite candidate")
    if FAST is None:return slow(paths,t,cfg)
    B,N,J=paths[0].shape
    if not (J==7 and all(p.shape==(B,N,J) for p in paths) and t.size==B*N and len(WP)<=128):raise ValueError('batch shapes')
    out=np.empty((B,2));tip=np.empty((B,N,3))
    buf=[np.ascontiguousarray(x,dtype=float) for x in (*paths,cfg['phi']+cfg['w']*t,cfg['c'],cfg['h'])]
    if buf[4].size!=3 or buf[5].size!=3:raise ValueError('state shapes')
    FAST(B,N,*buf,QL,TJ,LIMITS,WP,len(WP),PP,len(PP),out,tip)
    return out[:,0],out[:,1],tip

def slow(paths,t,cfg):
    Q,V,A=paths
    B,N=Q.shape[:2]
    flat=lambda x:x.reshape(-1,7).T
    val=np.asarray(DYN(flat(Q),flat(V),flat(A))).T
    h=val[:,:3]+cfg['h']; u=val[:,3:6]; tau=val[:,6:13]
    gap,tip,tg=geometry(val[:,16:].reshape(-1,8,3),val[:,13:16],EYE,cfg['c'],cfg['phi']+cfg['w']*t.ravel())
    peak=lambda x:np.abs(x).reshape(B,-1).max(axis=1)
    ok=(peak(Q/QL)<=1)&(peak(V)<=VL)&(peak(tau/TJ)<=1)&(peak(u)<=TW)&(gap.reshape(B,N).min(axis=1)>=GAP)
    margin=1-peak(h)/HMAX
    return np.where(ok,margin,-np.inf),peak(u),tip.reshape(B,N,3)
def retreats(paths,ts,cfg):
    p=[np.repeat(x.reshape(-1,7),len(RET),axis=0) for x in paths]
    rt=np.tile(RET,len(ts))
    branches=hermite(*p,Q0,rt,NR)
    timeline=np.repeat(ts,len(RET))[:,None]+rt[:,None]*np.linspace(0,1,NR)
    m=evaluate(branches,timeline,cfg)[0].reshape(-1,len(RET))
    m[:,np.asarray(RET)>cfg["deadline"]]=-np.inf
    return m
@lru_cache(None)
def warp(n):
    # Endpoint-flat, antisymmetric perturbation of the normalized clock.
    t=np.polynomial.Polynomial([0.,1.])
    w=t**3*(1-t)**3*(2*t-1)
    return [w.deriv(k)(np.linspace(0,1,n))[None,:,None] for k in range(3)]

def forward(z,n):
    if 'B' not in z:return hermite(Q0,Q0*0,Q0*0,z['q'],z['T'],n,z['b'])
    return timed_curve(z,progress(z['T'],n,z.get('warp',0.)))

def alternatives(z,cfg,ts,n=49,event=None):
    # Grid evaluates possible aborts. An actual trigger reuses the same representation.
    rts=[r for r in RET if r<=cfg['deadline']]
    c=len(rts); durations=np.tile(rts,len(ts))
    T=durations[:,None,None]
    timeline=np.repeat(ts,c)[:,None]+durations[:,None]*np.linspace(0,1,n)
    if event is None:
        ref=progress(z['T'],len(ts),z.get('warp',0.)) if 'B' in z else forward(z,len(ts))
    else:
        j,nf=event
        path=progress(z['T'],nf,z.get('warp',0.)) if 'B' in z else forward(z,nf)
        ref=tuple(x[:,j:j+1] for x in path)
    x,v,a=[np.repeat(r[0],c,axis=0)[:,None,:] for r in ref]
    d=(0 if 'B' in z else Q0)-x
    u=v*T;r=a*T*T;t=np.linspace(0,1,n)[None,:,None]
    coef=[x,u,r/2,10*d-6*u-1.5*r,-15*d+8*u+1.5*r,6*d-3*u-.5*r]
    raw=tuple(sum(coef[i]*(math.factorial(i)/math.factorial(i-o))*t**(i-o) for i in range(o,6))/T**o for o in range(3))
    def candidate(alpha,count=n):
        vals=tuple(raw[o]-alpha*d*b/T**o for o,b in enumerate(warp(n)))
        return timed_curve(z,vals) if 'B' in z else vals
    best=evaluate(candidate(0.),timeline,cfg)[0]
    alphas=np.zeros(len(best))
    for w in (9.,-4.,14.):
        if np.all(best.reshape(-1,c).max(axis=1)>=RHO+.005):break
        mm=evaluate(candidate(w),timeline,cfg)[0]
        ids=mm>best
        best[ids]=mm[ids];alphas[ids]=w
    if event is None:
        return np.pad(best.reshape(-1,c),((0,0),(0,len(RET)-c)),constant_values=-np.inf),alphas.reshape(-1,c)
    i=int(best.argmax()) if np.isfinite(best).any() else c-1
    B=rts[i]; w=float(alphas[i]);nret=round(B/DT)+1
    if 'B' in z:
        # Evaluate the exact same scalar polynomial on the controller grid.
        tt=np.linspace(0,1,nret)[None,:,None]
        vals=tuple((sum(coef[l][i:i+1]*(math.factorial(l)/math.factorial(l-o))*tt**(l-o) for l in range(o,6))
             -w*d[i:i+1]*warp(nret)[o])/B**o for o in range(3))
        path=timed_curve(z,vals)
    else:
        rawret=hermite(x[i],v[i],a[i],Q0,B,nret)
        path=tuple(rawret[o]-w*d[i]*b/B**o for o,b in enumerate(warp(nret)))
    return path,B,best[i],w

def oldplan(cfg):
    start=time.perf_counter()
    cand=[];endpoints=[]
    for T in TIMES:
        n=normal(cfg['phi']+cfg['w']*T);g=np.r_[cfg['c']-.59*n,n]
        sol=IK(x0=Q0,p=g,lbx=-QL,ubx=QL,lbg=0,ubg=0)
        q=np.array(sol['x']).ravel()
        if not IK.stats()['success'] or np.max(np.abs(sol['g']))>1e-6:continue
        if np.linalg.multi_dot(Rotation.from_rotvec(AX*q[:,None]).as_matrix())[:,0]@n<0:continue
        endpoints.append((T,q))
        paths=hermite(Q0,Q0*0,Q0*0,q,T,51,BENDS)
        m,u,tip=evaluate(paths,np.tile(np.linspace(0,T,51),len(BENDS)),cfg)
        for i,bend in enumerate(BENDS):
            if m[i]<-1e-9 or np.linalg.norm(tip[i,-1]-g[:3])>1e-5:continue
            cand.append(dict(T=T,b=bend,q=q.tolist(),forward=float(m[i]),peak=float(u[i]),family='standard'))
    t1=time.perf_counter()
    if cand:
        paths=hermite(Q0,0*Q0,0*Q0,[z['q'] for z in cand],[z['T'] for z in cand],NCHK,[z['b'] for z in cand])
        ts=(np.array([z['T'] for z in cand])[:,None]*np.linspace(0,1,NCHK)).ravel()
        scores=retreats(paths,ts,cfg).reshape(len(cand),NCHK,len(RET))
        for z,m in zip(cand,scores):
            z['margin']=float(np.min(np.max(m,axis=1)));z['grid']=m.tolist()
    return cand,endpoints,t1-start,time.perf_counter()-t1

def choose(cand,method):
    choices=[]
    for i,z in enumerate(cand):
        if method=='Forward-reserve' and z['forward']<RHO:continue
        if method=='Grid-0' and z['margin']<0:continue
        if method=='Grid-10' and min(z['forward'],z['margin'])<RHO:continue
        choices.append((z['peak'],z['T'],abs(z['b']),i) if method=='Min-torque' else (z['T'],abs(z['b']),z['peak'],i))
    return min(choices)[-1] if choices else None

def rescue(cfg,base,endpoints):
    # Only the target estimate, preload and deadline enter the predictive check.
    start=time.perf_counter();extra=[]
    def trial(z):
        T=z['T']
        m,u,tip=evaluate(forward(z,101),np.linspace(0,T,101),cfg)
        g=cfg['c']-.59*normal(cfg['phi']+cfg['w']*T)
        if m[0]<RHO or np.linalg.norm(tip[0,-1]-g)>1e-5:return
        ts=np.linspace(0,T,21)
        # Both the coarse trigger grid and all midpoints must pass.
        grid,clock=alternatives(z,cfg,ts)
        worst=float(grid.max(axis=1).min())
        z.update(forward=float(m[0]),peak=float(u[0]),grid=grid.tolist(),margin=worst,clock=clock.tolist())
        extra.append(z)
        if worst>=RHO:return len(base)+len(extra)-1
    idx=None
    for orig in sorted(base,key=lambda z:(z['T'],abs(z['b']),z['peak'])):
        if orig['forward']<RHO:continue
        idx=trial(dict(orig,family='retimed'))
        if idx is not None:break
    stage1=time.perf_counter()-start
    if idx is not None:return extra,idx,idx,stage1,stage1
    wt=1./np.maximum(1-np.abs(cfg['h'])/HMAX-RHO,.05)
    for T,q0 in endpoints:
        n=normal(cfg['phi']+cfg['w']*T);g=np.r_[cfg['c']-.59*n,n]
        sol=MIK(x0=q0,p=np.r_[g,wt/wt.max()],lbx=-QL,ubx=QL,lbg=0,ubg=0)
        if not MIK.stats()['success'] or np.max(np.abs(sol['g']))>1e-6:continue
        q=np.array(sol['x']).ravel()
        if np.linalg.multi_dot(Rotation.from_rotvec(AX*q[:,None]).as_matrix())[:,0]@n<0:continue
        idx=trial(dict(T=T,b=0.,q=q.tolist(),family='momentum-IK'))
        if idx is not None:break
    if idx is None:
        for T,q0 in endpoints:
            z=arc(cfg,T,q0)
            if z is None:continue
            for w in (0.,9.,14.):
                idx=trial(dict(z,family='curved',warp=w))
                if idx is not None:break
            if idx is not None:break
    return extra,None,idx,stage1,time.perf_counter()-start

def jerk_limited(ref,cfg,t0):
    # Independent synchronized joint-space trajectory generator, with a request for
    # each allowed duration. Use the same nonlinear evaluator to rank the results.
    import ruckig as rk
    gen=rk.Ruckig(7,DT)
    inp=rk.InputParameter(7)
    inp.current_position,inp.current_velocity,inp.current_acceleration=[x.tolist() for x in ref]
    inp.target_position=Q0.tolist();inp.target_velocity=[0.]*7;inp.target_acceleration=[0.]*7
    inp.max_velocity=[VL]*7;inp.max_acceleration=[4.]*7;inp.max_jerk=[24.]*7
    inp.duration_discretization=rk.DurationDiscretization.Discrete
    choices=[]
    for r in RET:
        if r>cfg['deadline']:continue
        inp.minimum_duration=r
        tr=rk.Trajectory(7)
        try:status=gen.calculate(inp,tr)
        except rk.RuckigError:continue
        if status not in (rk.Result.Working,rk.Result.Finished):continue
        T=round(tr.duration/DT)*DT
        def sample(t):
            y=np.asarray([tr.at_time(float(x)) for x in t])
            return tuple(y[None,:,o,:] for o in range(3))
        t=np.linspace(0,T,49);m=evaluate(sample(t),t0+t,cfg)[0][0]
        choices.append((T<=cfg['deadline']+1e-8,float(m),-T,sample(np.arange(round(T/DT)+1)*DT)))
    if not choices:return None
    _,score,neg,p=max(choices,key=lambda x:x[:3])
    return p,-neg,score

def vec(a):
    return ' '.join(f'{x:.14g}' for x in a)
def xml(cfg,show=False):
    # Mass properties always explicit. Decorative parts are massless. No contact impulses.
    h=['<mujoco model="ORBIT"><compiler angle="radian" inertiafromgeom="false"/>',
       f'<option timestep="{DT}" gravity="0 0 0" integrator="RK4"/>',
       '<default><geom contype="0" conaffinity="0" group="0"/></default>']
    if show:
        h+=['<visual><global offwidth="2000" offheight="1400"/><quality offsamples="4" numslices="48" numstacks="20"/><headlight ambient=".46 .46 .5" diffuse=".58 .58 .58" specular=".3 .3 .3"/><map znear=".004" zfar="16"/></visual>',
            '<asset><texture name="bg" type="skybox" builtin="gradient" rgb1=".84 .89 .94" rgb2=".98 .99 1" width="512" height="512"/></asset>']
    h+=['<worldbody>']
    if show:
        h+=['<light pos="1 -2 4" dir="0 .3 -1" diffuse=".55 .54 .49" castshadow="false"/>']
    h+=['<body name="bus"><freejoint/><inertial pos="0 0 0" mass="105" diaginertia="16 9 17"/>',
       '<geom type="box" size=".32 .34 .32" rgba=".23 .30 .39 1"/>']
    white='.84 .88 .91'; ink='.115 .18 .25'; gold='.91 .52 .10'; blue='.07 .23 .44'; teal='.015 .54 .56'
    def detail(kind,pos,size,color,extra=''):
        if show:h.append(f'<geom type="{kind}" pos="{vec(pos)}" size="{vec(size)}" rgba="{color} 1" {extra}/>')
    def panel(x,sign,offset,width,z):
        y=sign*(offset+width/2)
        detail('box',[x,y,z],[.275,width/2,.019],ink)
        for j in range(4):
            for k in range(8):
                detail('box',[x+(j-1.5)*.131,y+(k-3.5)*width/8,z+.021],[.062,width/16-.004,.004],blue if k%2 else '.10 .295 .52')
    if show:
        for sign in [-1,1]:
            detail('box',[0,sign*.408,0],[.04,.09,.04],gold)
            panel(0,sign,.48,.98,0)
            for z in [-.23,0,.23]:detail('box',[0,sign*.343,z],[.286,.009,.099],white)
        detail('box',[0,0,.322],[.30,.31,.009],white)
        for x in [-.23,.23]:detail('box',[x,0,.34],[.018,.318,.013],gold)
        for i in range(8):detail('box',[0,(i-3.5)*.046,.335],[.13,.014,.007],ink)
        detail('box',[.327,0,.12],[.008,.14,.14],gold)
        detail('cylinder',[.375,0,.12],[.044,.055],ink,'quat=".7071 0 .7071 0"')
    names=[]
    for i,ax in enumerate(EYE):
        names.append(f'w{i}')
        h.append(f'<body name="rotor{i}"><inertial pos="0 0 0" mass="1" diaginertia="{vec(.0065+.0055*ax)}"/><joint name="w{i}" axis="{vec(ax)}"/></body>')
    for i,(ax,l,m) in enumerate(zip(AX,L,MASS*np.asarray(cfg['scale']))):
        names.append(f'j{i}')
        pos=MOUNT if i==0 else [L[i-1],0,0]
        h.append(f'<body name="link{i}" pos="{vec(pos)}"><inertial pos="{l/2} 0 0" mass="{m}" diaginertia="{vec(inert(m,l))}"/><joint name="j{i}" axis="{vec(ax)}"/>')
        h.append(f'<geom type="capsule" fromto="0 0 0 {l} 0 0" size=".029" rgba="{white} 1"/>')
        detail('sphere',[0,0,0],[.047],ink)
        for sign in [-1,1]:
            detail('sphere',sign*.032*ax,[.016],teal)
        for dist in [.063,l-.063]:detail('cylinder',[dist,0,0],[.032,.010],gold if i%2 else ink,'quat=".7071 0 .7071 0"')
    detail('sphere',[L[-1],0,0],[.041],teal)
    h+=['</body>'*8]
    if show:
        h+=['<body name="client" mocap="true">']
        quat='quat=".7071 0 .7071 0"'
        detail('cylinder',[0,0,0],[.316,.265],ink,quat)
        for x in [-.264,.264]:detail('cylinder',[x,0,0],[.323,.012],gold,quat)
        for x in [-.175,0,.175]:detail('cylinder',[x,0,0],[.32,.076],white,quat)
        detail('cylinder',[-.282,0,0],[.20,.014],white,quat)
        detail('cylinder',[-.295,0,0],[.119,.005],ink,quat)
        detail('cylinder',[-.36,0,0],[.037,.066],gold,quat)
        detail('sphere',[-.445,0,0],[.043],gold)
        for sign in [-1,1]:
            detail('box',[0,sign*.363,0],[.035,.07,.035],gold)
            panel(0,sign,.43,.67,0)
        h+=['</body>']
    h+=['</worldbody><actuator>']+[f'<motor name="u{i}" joint="{name}"/>' for i,name in enumerate(names)]+['</actuator></mujoco>']
    return ''.join(h)

def model(cfg):
    return mj.MjModel.from_xml_string(xml(cfg))
def init(m,cfg):
    d=mj.MjData(m); d.qpos[10:]=Q0; d.qvel[6:9]=np.asarray(cfg['h'])/JW
    mj.mj_forward(m,d)
    return d
def control(qp,qv,r,v,a,nom,d,M):
    d.qpos[:]=qp; d.qvel[:]=qv
    mj.mj_fwdPosition(nom,d); mj.mj_fwdVelocity(nom,d); mj.mj_fullM(nom,d,M)
    # Inverse dynamics. Base translation and wheel accelerations are the unknowns.
    acc=np.empty(16)
    acc[9:]=a+144*(r-qp[10:])+24*(v-qv[9:])
    acc[3:6]=-2*25*qp[4:7]*np.sign(qp[3])-10*qv[3:6]
    rhs=-d.qfrc_bias[:6]-M[:6,9:]@acc[9:]-M[:6,3:6]@acc[3:6]
    acc[:3]=rhs[:3]/M[0,0]
    acc[6:9]=(rhs[3:]-M[3:6,:3]@acc[:3])/JW
    raw=M[6:]@acc+d.qfrc_bias[6:]
    momentum=JW*(qv[6:9]+qv[3:6])
    u=raw.copy()
    u[:3]=np.clip(np.clip(raw[:3],-TW,TW),(-HMAX-momentum)/DT,(HMAX-momentum)/DT)
    u[3:]=np.clip(raw[3:],-TJ,TJ)
    return u,raw
def runpath(m,nom,initial,paths):
    d=mj.MjData(m);dc=mj.MjData(nom); M=np.empty((16,16))
    d.qpos[:]=initial[:17]; d.qvel[:]=initial[17:]
    ref=np.stack(paths,axis=2)[0]
    states=np.zeros((len(ref),33));us=np.empty((len(ref)-1,20))
    for i,(q,v,a) in enumerate(ref[:-1]):
        states[i,:17]=d.qpos;states[i,17:]=d.qvel
        u,raw=control(d.qpos,d.qvel,q,v,a,nom,dc,M)
        us[i,:10]=u;us[i,10:]=raw
        d.ctrl[:]=u
        mj.mj_step(m,d)
    states[-1,:17]=d.qpos;states[-1,17:]=d.qvel
    if not np.isfinite(states).all() or abs(d.time-DT*len(us))>1e-6:raise ArithmeticError("Integration failed")
    return states,us

def measure(x,u,theta,cfg,abort):
    qp=x[:,:17];qv=x[:,17:]
    R=Rotation.from_quat(qp[:,[4,5,6,3]]).as_matrix()
    ang=np.rad2deg(2*np.arctan2(np.linalg.norm(qp[:,4:7],axis=1),np.abs(qp[:,3])))
    q=qp[:,10:];v=qv[:,9:]
    val=np.asarray(DYN(q.T,v.T,np.zeros_like(v.T))).T
    P=val[:,16:].reshape(-1,8,3)
    gap,tip,tg=geometry(P,qp[:,:3],R,cfg['c'],theta)
    h=JW*(qv[:,6:9]+qv[:,3:6])
    mar=1-np.max(np.abs(h),axis=1)/HMAX
    clip=np.abs(u[:,:10]-u[:,10:])>1e-7
    err=np.linalg.norm(tip[-1]-(cfg['c']-.59*normal(theta[-1])))
    Rtool=R[-1]
    for ax,z in zip(AX,q[-1]):Rtool=Rtool@Rotation.from_rotvec(ax*z).as_matrix()
    ae=np.degrees(np.arccos(np.clip(Rtool[:,0]@normal(theta[-1]),-1,1)))
    constraints=(gap.min()>=GAP and ang.max()<=2. and mar.min()>=-1e-6 and np.max(abs(q)/QL)<=1. and np.max(abs(v))<=VL)
    home=np.max(abs(q[-1]-Q0))
    done=(home<.025 and np.linalg.norm(v[-1])<.045 and np.linalg.norm(qv[-1,3:6])<.015) if abort else (err<.025 and ae<3.)
    stats=dict(target_gap=float(tg.min()),success=int(constraints and done),terminal=int(done),min_gap=float(gap.min()),
        violation=int(gap.min()<GAP),overlap=int(gap.min()<0),angle_deg=float(ang.max()),
        reserve=float(mar.min()),saturated=int(mar.min()<1e-5),torque_clip=int(clip.any()),
        peak_motor=float(np.max(abs(u[:,:3]))),home_error=float(home),tool_error=float(err),axis_error_deg=float(ae),
        work_J=float(np.sum(np.abs(u[:,:10]*.5*(qv[1:,6:]+qv[:-1,6:])))*DT))
    return stats,np.column_stack([gap,ang,h,mar,tip,tg])

def trajectory(cfg,z,mode,m,nom):
    T=z['T'];n=round(T/DT)
    paths=forward(z,n+1)
    d=init(m,cfg)
    x,u=runpath(m,nom,np.r_[d.qpos,d.qvel],paths)
    tf=np.arange(n+1)*DT
    normalangle=cfg['phi']+cfg['w']*tf
    normalstats,yn=measure(x,u,normalangle,cfg,False)
    loss=int(round(cfg['f']*n))
    j=min(n,loss+round(cfg['delay']/DT))
    ref=[a[0,j] for a in paths]
    t0=time.perf_counter()
    w=0.;generator_ok=True
    if mode=='orbit':
        rp,B,score,w=alternatives(z,cfg,np.array([j*DT]),event=(j,n+1))
    elif mode=='ruckig':
        ans=jerk_limited(ref,cfg,j*DT)
        if ans is None:
            # The fallback is diagnostic only and cannot earn a successful return.
            generator_ok=False;B=cfg['deadline'];rp=hermite(*ref,Q0,B,round(B/DT)+1);score=-np.inf
        else:rp,B,score=ans
    else:
        scores=retreats(ref,np.array([j*DT]),cfg)[0] if mode!='fixed' else None
        k=0 if scores is None else (int(scores.argmax()) if np.isfinite(scores).any() else RET.index(cfg['deadline']))
        score=-np.inf if scores is None else scores[k]
        B=RET[k];rp=hermite(*ref,Q0,B,round(B/DT)+1)
    cost=time.perf_counter()-t0
    if any(np.max(np.abs(r[0,0]-v))>1e-6 for r,v in zip(rp,ref)):raise RuntimeError('Discontinuous splice')
    xb,ub=runpath(m,nom,x[j],rp)
    xa=np.vstack([x[:j],xb]);ua=np.vstack([u[:j],ub])
    ta=np.arange(len(xa))*DT
    theta=cfg['phi']+cfg['w']*ta+cfg['dw']*np.maximum(0,ta-loss*DT)
    abortstats,ya=measure(xa,ua,theta,cfg,True)
    timely=B<=cfg['deadline']+1e-8
    if not timely or not generator_ok:abortstats['success']=0
    extra=dict(abort_s=j*DT,retreat_s=B,branch_ms=1000*cost,loss_s=loss*DT,
        branch_margin=float(score) if np.isfinite(score) else None,retiming=w,generator_ok=int(generator_ok),
        on_time=int(timely),return_reserve=float(ya[j:,5].min()),trigger_grid_offset=abs(20*j/n-round(20*j/n))/20)
    return normalstats,abortstats,extra,dict(normal=x,normal_u=u,normal_y=yn,normal_theta=normalangle,
              abort=xa,abort_u=ua,abort_y=ya,abort_theta=theta,j=j,dt=DT)

def replay_bsk(cfg,data):
    """Open-loop replay of the applied abort torques. Same MuJoCo dynamics family."""
    from Basilisk.simulation import mujoco as bm
    from Basilisk.architecture import messaging as msg
    from Basilisk.utilities import SimulationBaseClass,macros
    scene=bm.MJScene(xml(cfg))
    sim=SimulationBaseClass.SimBaseClass()
    proc=sim.CreateNewProcess('dynamics')
    tick=macros.sec2nano(DT)
    proc.addTask(sim.CreateNewTask('step',tick))
    sim.AddModelToTask('step',scene)
    writers=[msg.SingleActuatorMsg() for _ in range(10)]
    payload=msg.SingleActuatorMsgPayload()
    for i,w in enumerate(writers):
        w.write(payload)
        scene.getSingleActuator(f'u{i}').actuatorInMsg.subscribeTo(w)
    sim.InitializeSimulation()
    for i,x in enumerate(cfg['h']):
        scene.getBody(f'rotor{i}').getScalarJoint(f'w{i}').setVelocity(x/JW)
    for i,x in enumerate(Q0):
        scene.getBody(f'link{i}').getScalarJoint(f'j{i}').setPosition(x)
    sim.ConfigureStopTime(0);sim.ExecuteSimulation()
    errors=[]
    for j,u in enumerate(data['abort_u'][:,:10],1):
        for w,val in zip(writers,u):
            payload.input=float(val)
            w.write(payload,(j-1)*tick)
        sim.ConfigureStopTime(j*tick);sim.ExecuteSimulation()
        qp=np.asarray(scene.assembleFullQpos()).ravel()
        qv=np.asarray(scene.assembleFullQvel()).ravel()
        dx=np.abs(data['abort'][j]-np.r_[qp,qv])
        errors.append([max(dx[:3]),max(dx[3:7]),max(dx[10:17]),max(dx[23:26])])
    err=np.max(errors,axis=0)
    return dict(bsk=version('bsk'),steps=len(errors),max_xyz_m=err[0],max_quat_component=err[1],
        max_joint_rad=err[2],max_rotor_rate_error=err[3],passed=bool(np.all(err<[1e-4,1e-4,1e-4,1e-3])))

def verify(nom):
    # Independent check of analytic, attitude-locked feedforward torques against MuJoCo.
    d=mj.MjData(nom);M=np.zeros((16,16))
    rng=np.random.default_rng(244)
    err=[]
    for i in range(12):
        q=Q0+rng.normal(0,.1,7);v=rng.normal(0,.25,7);a=rng.normal(0,.3,7)
        z=np.array(DYN(q,v,a)).ravel()
        qp=nom.qpos0.copy();qp[10:]=q;qp[:3]=z[13:16]
        qv=np.zeros(16);qv[9:]=v;qv[6:9]=z[:3]/JW
        d.qpos[:]=qp;mj.mj_fwdPosition(nom,d);mj.mj_fullM(nom,d,M)
        qv[:3]=-M[:3,9:]@v/M[0,0]
        raw=control(qp,qv,q,v,a,nom,d,M)[1]
        err.append(max(np.max(abs(raw-z[3:13])),np.max(abs(M[:6,:]@qv))))
    if max(err)>1e-7:raise RuntimeError(f"Rigid-body model mismatch {max(err)}")
    return float(max(err))

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
    return x
def dump(x):
    return json.dumps(clean(x),allow_nan=False,indent=2).encode()
def atomic(f,b):
    t=f.with_suffix(f.suffix+'.part')
    t.write_bytes(b);os.replace(t,f)
def table(f,rows):
    if not rows:return
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader();w.writerows(rows);atomic(f,s.getvalue().encode())
def experiment(cfg,nom,signature,keep):
    t0=time.perf_counter()
    m=model(cfg)
    # The planner sees no trigger fraction, perturbed mass, delay or hidden spin change.
    known={k:cfg[k] for k in ('c','w','phi','h','deadline')}
    base,endpoints,tf,tgrid=oldplan(known)
    extra,rt,full,ta,tb=rescue(known,base,endpoints)
    cand=base+extra
    rows=[];cache={};traces={}
    for method in METHODS:
        if method in ('Retimed','ORBIT'):
            i,dt=(rt,ta) if method=='Retimed' else (full,tb)
            mode='orbit'
        else:
            i=choose(base,method)
            dt=tgrid if method.startswith('Grid') else 0.
            mode={'Fast-fixed':'fixed','Ruckig':'ruckig'}.get(method,'reactive')
        row=dict(scenario=cfg['s'],seed=cfg['k'],name=LABELS[cfg['s']-1],method=method,deadline=cfg['deadline'],
            accepted=int(i is not None),both=0,protected=0,forward_ok=0,abort_ok=0,plan_ms=1000*(tf+dt))
        rows.append(row)
        if i is None:
            row['status']='NO_FORWARD' if not endpoints else 'POLICY_REJECT'
            continue
        z=cand[i]
        key=(i,mode);tag=f"path{i}_"+mode
        if key not in cache:
            cache[key]=trajectory(cfg,z,mode,m,nom)
            if keep:traces[tag]=cache[key][3]
        f,a,extra_stats,_=cache[key]
        both=f['success']*a['success']
        row.update(status='EXECUTED',candidate=i,family=z['family'],trace=tag if keep else '',both=both,forward_ok=f['success'],
            abort_ok=a['success'],protected=int(both and min(f['reserve'],a['reserve'])>=RHO),
            approach_s=z['T'],bend=z['b'],pred_forward=z['forward'],pred_min_rfm=z['margin'],**extra_stats)
        for prefix,vals in [('f',f),('a',a)]:
            row.update({prefix+'_'+k:v for k,v in vals.items()})
    return dict(cfg=cfg,signature=signature,rows=rows,candidates=cand,wall_s=time.perf_counter()-t0),traces

def savejob(path,record,traces):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as arc:
        arc.writestr('case.json',dump(record))
        for tag,d in traces.items():
            tmp=io.BytesIO();np.savez(tmp,**d);arc.writestr(tag+'.npz',tmp.getvalue())
    atomic(path,buf.getvalue())

def readjob(path,sig,s,k):
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('CRC error')
        r=json.loads(z.read('case.json'))
        if r['signature']!=sig or r['cfg']!=case(s,k) or [x['method'] for x in r['rows']]!=METHODS:
            raise ValueError('incompatible checkpoint')
        for x in r['rows']:
            if x.get('trace'):z.getinfo(x['trace']+'.npz')
        return r
def readtrace(f,tag):
    with zipfile.ZipFile(f) as z:
        with np.load(io.BytesIO(z.read(tag+'.npz')),allow_pickle=False) as f:return dict(f)
def selected(s,k,first):
    return (s==1 and k==first) or (s==5 and k in (first,first+1,first+2)) or (s==8 and k==first)
def jobs(mode):
    keys={'SMOKE':range(1),'PILOT':range(3),'DEVELOPMENT':range(1000,1030),'PAPER':range(4101,4131)}[mode]
    return [(s,k) for k in keys for s in (1,5,2,3,4,6,7,8)]
def filefor(folder,s,k):return folder/'cases'/f'S{s:02d}_K{k:04d}.zip'

def collect(folder,mode,signature,nom,limit=0,alltraces=False):
    todo=jobs(mode);done=[];clock=time.monotonic();durations=[]
    (folder/'cases').mkdir(exist_ok=True,parents=True)
    for s,k in todo:
        f=filefor(folder,s,k)
        if f.exists():
            try:done.append(readjob(f,signature,s,k));continue
            except (zipfile.BadZipFile,KeyError,ValueError,EOFError) as exc:
                print('Invalid checkpoint; saving original and recomputing',f.name,exc,flush=True)
                f.rename(f.with_suffix('.invalid-'+str(time.time_ns())))
        if limit and time.monotonic()-clock>=limit*60 and done:break
        t=time.monotonic()
        rec,tr=experiment(case(s,k),nom,signature,alltraces or selected(s,k,todo[0][1]))
        savejob(f,rec,tr)
        done.append(readjob(f,signature,s,k));durations.append(time.monotonic()-t)
        eta=np.mean(durations)*(len(todo)-len(done))
        print(f"[{len(done):3}/{len(todo)}] S{s} K{k:04} | {durations[-1]:.2f} s | ETA {eta/60:.1f} min | ORBIT {rec['rows'][-1]['status']}",flush=True)
    return done

def validate_screen():
    cfg=case(6,0)
    rng=np.random.default_rng(61001)
    for sd in (.04,.45):
        p=hermite(Q0,Q0*0,Q0*0,Q0+rng.normal(0,sd,(12,7)),2.4,25)
        times=np.tile(np.linspace(0,2.4,25),12)
        for a,b in zip(slow(p,times,cfg),evaluate(p,times,cfg)):
            if not np.allclose(a,b,rtol=1e-9,atol=1e-10):raise ArithmeticError('Inconsistent screen')
    print('Trajectory screening checked:', 'compiled' if FAST else 'array',flush=True)

# END OF EXPERIMENT CORE
def identity(alltraces=False):
    core=Path(__file__).read_bytes().split(b'# END OF EXPERIMENT CORE')[0]
    env={p:version(p) for p in ('mujoco','casadi','numpy','scipy','bsk','ruckig')}
    sig=hashlib.sha256(core+dump(env)+str(alltraces).encode()).hexdigest()[:14]
    return sig,env

INK='#173347'; TEAL='#007773'; AMBER='#b95714';BLUE='#316399';GRAY='#526979'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#aebdc4',
    'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlecolor':INK})
def savefig(fig,path):
    for ext in ('.pdf','.png'):fig.savefig(str(path)+ext,dpi=320,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)
def capture(cfg,tr,folder):
    # Offscreen frames use recorded qpos only. The client is prescribed.
    m=mj.MjModel.from_xml_string(xml(cfg,True)); d=mj.MjData(m)
    j=int(tr['j']);last=len(tr['abort'])-1
    frames=[('01_home',0),('02_approach',round(.54*j)),('03_abort',j),
            ('04_return',j+round(.52*(last-j))),('05_recovered',last)]
    def setpose(k):
        d.qpos[:]=tr['abort'][k,:17];d.mocap_pos[0]=cfg['c']
        ang=tr['abort_theta'][k]/2
        d.mocap_quat[0]=[np.cos(ang),0,0,np.sin(ang)]
        mj.mj_forward(m,d)
    try:
        with mj.Renderer(m,height=1080,width=1920) as renderer:
            for name,k in frames+[('06_closeup',j)]:
                setpose(k)
                cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
                close=name=='06_closeup'
                cam.lookat[:]=([1.53,-.035,.34] if close else [1.07,0,.08])
                cam.distance=1.53 if close else 3.54
                cam.azimuth=106 if close else 99;cam.elevation=-15 if close else -23
                renderer.update_scene(d,camera=cam)
                plt.imsave(folder/(name+'.png'),renderer.render(),dpi=300)
        backend='MuJoCo offscreen'
    except Exception as exc:
        print("Offscreen rendering unavailable. Drawing recorded 3D coordinates.",str(exc),flush=True)
        backend='Matplotlib 3D schematic from MuJoCo poses'
        for name,k in frames+[('06_closeup',j)]:
            setpose(k)
            fig=plt.figure(figsize=(8,4.5))
            ax=fig.add_axes([0,0,1,1],projection='3d')
            pts=np.array([d.body('link'+str(i)).xpos for i in range(7)]+[tr['abort_y'][k,6:9]])
            c=np.array(cfg['c']); g=c-.445*normal(tr['abort_theta'][k])
            ax.plot(*pts.T,'o-',color=TEAL,lw=5,ms=9,mec=INK)
            ax.scatter(*d.body('bus').xpos,s=3000,c=INK,marker='s')
            ax.scatter(*c,s=2400,c=GRAY)
            ax.plot(*np.stack([c,g]).T,'o-',color=AMBER,lw=5)
            ax.set(xlim=(-.48,2.8),ylim=(-.8,.8),zlim=(-.4,1.1))
            ax.set_box_aspect((3.28,1.6,1.5),zoom=1.36);ax.view_init(18,-82);ax.set_axis_off()
            fig.savefig(folder/(name+'.png'),dpi=240);plt.close(fig)
    table(folder/'frame_index.csv',[dict(frame=n,step=k,time_s=k*DT,scenario=cfg['s'],seed=cfg['k'],
        backend=backend,method='ORBIT',**{'qpos_'+str(i):v for i,v in enumerate(tr['abort'][k,:17])}) for n,k in frames+[('06_closeup',j)]])
    fig,axs=plt.subplots(2,2,figsize=(8.1,5.18))
    fig.subplots_adjust(left=.015,right=.99,top=.93,bottom=.025,wspace=.032,hspace=.25)
    for ax,(name,k),lab in zip(axs.ravel(),frames[:4],['Initial configuration','Approach','Abort command','Retreat']):
        ax.imshow(plt.imread(folder/(name+'.png')))
        ax.axis('off')
        ax.set_title(f"({chr(97+frames.index((name,k)))})  {lab}",loc='left',fontsize=10)
        ax.text(1,1.035,f'{k*DT:.2f} s',ha='right',va='bottom',transform=ax.transAxes,color=GRAY)
    savefig(fig,folder/'sequence')
    tm=np.arange(last+1)*DT; y=tr['abort_y']
    fig,axs=plt.subplots(3,1,figsize=(6.9,5.2),sharex=True,layout='constrained')
    for i,(color,lab) in enumerate(zip([TEAL,AMBER,BLUE],'xyz')):
        axs[0].plot(tm,y[:,2+i],label=f'Wheel {lab}',lw=1.45,color=color)
    axs[0].legend(ncol=3,frameon=False,loc='upper right',fontsize=8)
    axs[0].set_ylim(-HMAX*1.1,HMAX*1.1);axs[0].set_ylabel('Momentum (N m s)')
    for l in [-HMAX,HMAX]:axs[0].axhline(l,color=GRAY,lw=.8,ls=':')
    axs[1].plot(tm,100*y[:,5],color=TEAL,lw=1.65);axs[1].set_ylabel('Headroom (%)')
    axs[1].axhline(100*RHO,color=AMBER,ls='--',lw=1);axs[1].set_ylim(-3,105)
    axs[2].plot(tm,100*y[:,9],color=BLUE,lw=1.65);axs[2].set_ylabel('Target gap (cm)')
    axs[2].set_xlabel('Elapsed time (s)')
    for ax in axs:
        ax.axvline(j*DT,color=INK,ls='--',lw=1);ax.grid(axis='y',alpha=.2);ax.margins(x=0)
    axs[2].text(j*DT,.95,'  Abort',transform=axs[2].get_xaxis_transform(),va='top')
    savefig(fig,folder/'telemetry')
    return backend

def report(folder,done):
    rows=[r for item in done for r in item['rows']]
    table(folder/'episodes.csv',rows)
    grid=[]
    for item in done:
        for i,z in enumerate(item['candidates']):
            for j,vals in enumerate(z['grid']):
                grid.append(dict(scenario=item['cfg']['s'],seed=item['cfg']['k'],candidate=i,T=z['T'],bend=z['b'],
                   family=z['family'],fraction=j/(len(z['grid'])-1),margin_forward=z['forward'],margin_worst=z['margin'],**{f'RFM_{t}s':v for t,v in zip(RET,vals)}))
    table(folder/'retreat_grid.csv',grid)
    summary=[]
    for s in range(9):
        for method in METHODS:
            pool=[r for r in rows if r['method']==method and (not s or r['scenario']==s)]
            if not pool:continue
            accept=[r for r in pool if r['accepted']]
            def mean(k):return np.mean([r[k] for r in accept]) if accept else None
            summary.append(dict(scenario=s or 'All',method=method,n=len(pool),executed=len(accept),
                rejected=len(pool)-len(accept),both=sum(r['both'] for r in pool),protected=sum(r['protected'] for r in pool),
                forward_ok=sum(r['forward_ok'] for r in pool),abort_ok=sum(r['abort_ok'] for r in pool),
                both_rate=np.mean([r['both'] for r in pool]),abort_given_execution=mean('abort_ok'),
                abort_saturations=sum(r['a_saturated'] for r in accept),abort_clips=sum(r['a_torque_clip'] for r in accept),
                abort_gap_violations=sum(r['a_violation'] for r in accept),mean_min_reserve=mean('a_reserve'),
                mean_approach_s=mean('approach_s'),mean_retreat_s=mean('retreat_s'),mean_abort_work_J=mean('a_work_J'),
                mean_planning_ms=np.mean([r['plan_ms'] for r in pool])))
    table(folder/'summary.csv',summary)
    # Stratified paired resampling of cases. Deadlines are balanced by design.
    ids=np.array([r['cfg']['s']*100+round(10*r['cfg']['deadline']) for r in done])
    rng=np.random.default_rng(7193)
    draws=np.hstack([rng.choice(np.where(ids==s)[0],size=(4000,sum(ids==s))) for s in np.unique(ids)])
    contrast=[]
    for j,m in enumerate(METHODS[:-1]):
        for key in ['both','protected','accepted','abort_ok']:
            dif=np.array([r['rows'][-1][key]-r['rows'][j][key] for r in done])
            lo,hi=np.quantile(dif[draws].mean(axis=1),[.025,.975])
            eligible=min(sum(ids==s) for s in np.unique(ids))>=5
            contrast.append(dict(contrast='ORBIT minus '+m,endpoint=key,n=len(done),delta=dif.mean(),
                wins=sum(dif>0),losses=sum(dif<0),ties=sum(dif==0),lower95=lo if eligible else '',upper95=hi if eligible else ''))
    table(folder/'paired_differences.csv',contrast)
    fig,ax=plt.subplots(figsize=(7.0,4.1),layout='constrained')
    y=np.arange(len(METHODS))
    for key,color,label in [('executed','#dce5e9','Accepted'),('both','#7396b4','Both successful'),('protected',TEAL,'Both with ≥10% headroom')]:
        width=[100*r[key]/r['n'] for r in summary[:len(METHODS)]]
        ax.barh(y,width,height=.64,color=color,label=label)
    ax.set_yticks(y,METHODS);ax.invert_yaxis()
    ax.set(xlim=(0,100),xlabel='Share of all matched cases (%)')
    ax.legend(loc='lower center',bbox_to_anchor=(.48,1),frameon=False,ncol=3,fontsize=8)
    savefig(fig,folder/'outcomes')
    for r in summary[:len(METHODS)]:print(f"{r['method']:16} accepted {r['executed']:3}/{r['n']} | both {r['both']:3} | protected {r['protected']:3} | abort saturations {r['abort_saturations']:3}")

def common_report(folder,done):
    rows=[]
    for group in ['orbit_accepted','orbit_rejected','all_policies_accepted']:
        cases=[item['rows'] for item in done if (all(r['accepted'] for r in item['rows']) if group=='all_policies_accepted'
            else bool(item['rows'][-1]['accepted'])==(group=='orbit_accepted'))]
        for i,meth in enumerate(METHODS):
            a=[x[i] for x in cases if x[i]['accepted']]
            rows.append(dict(subgroup=group,method=meth,n=len(cases),executed=len(a),both=sum(r['both'] for r in a),
                protected=sum(r['protected'] for r in a),saturations=sum(r['a_saturated'] for r in a),
                clipped=sum(r['a_torque_clip'] for r in a),mean_min_reserve=np.mean([r['a_reserve'] for r in a]) if a else None))
    table(folder/'common_cases.csv',rows)

def audit_grid(folder,done):
    """Post-selection check at 20 extra trigger fractions and finer return spacing."""
    rows=[]; percase=[];families=[]
    for item in done:
        cfg=item['cfg'];r=item['rows'][-1]
        if not r['accepted']:continue
        z=item['candidates'][r['candidate']]
        times=np.linspace(0,z['T'],41)
        # Score all 41 points to reproduce the same C2 references. Compare only unseen midpoints.
        grid,_=alternatives(z,cfg,times,97)
        val=grid[1::2].max(axis=1)
        for j,v in enumerate(val):
            rows.append(dict(scenario=cfg['s'],seed=cfg['k'],fraction=(2*j+1)/40,
                best_margin=float(v) if np.isfinite(v) else None,passes=int(v>=RHO)))
        percase.append(dict(scenario=cfg['s'],seed=cfg['k'],family=r['family'],
            selection_margin=r['pred_min_rfm'],grid_worst=float(val.min()) if np.isfinite(val.min()) else None,
            midpoint_pass=int(np.all(val>=RHO)),fraction_pass=float(np.mean(val>=RHO))))
    table(folder/'midpoints.csv',rows);table(folder/'midpoint_summary.csv',percase)
    for family in ('retimed','momentum-IK','curved'):
        group=[v for v in percase if v['family']==family]
        families.append(dict(family=family,count=len(group),all_midpoints_pass=sum(v['midpoint_pass'] for v in group)))
    table(folder/'selection.csv',families)
    counts=dict(checked=len(rows),passing=sum(v['passes'] for v in rows),
                accepted_cases=len(percase),all_passing=sum(v['midpoint_pass'] for v in percase))
    print("Additional nominal trigger checks",counts,flush=True)
    return counts

def tradeoff(folder,done):
    groups=[];point=[]
    for i,method in enumerate(METHODS):
        r=[d['rows'][i] for d in done];a=[v for v in r if v['accepted']]
        times=np.array([v['plan_ms'] for v in r])
        lat=[v['branch_ms'] for v in a]
        groups.append(dict(method=method,planning_p50_ms=np.median(times),planning_p95_ms=np.percentile(times,95),
           branch_p50_ms=np.median(lat) if a else None,branch_p95_ms=np.percentile(lat,95) if a else None,
           generator_failures=sum(not v['generator_ok'] for v in a),missed_deadlines=sum(not v['on_time'] for v in a),
           off_grid=sum(v['trigger_grid_offset']>1e-8 for v in a)))
        point.append([sum(v['protected'] for v in r),sum(v['both']-v['protected'] for v in r),
                      len(a)-sum(v['both'] for v in r),len(r)-len(a)])
    table(folder/'timing.csv',groups)
    colors=[TEAL,'#6b9ec6',AMBER,'#dfe6ea']
    fig,ax=plt.subplots(figsize=(7.8,4.25),layout='constrained')
    y=np.arange(len(METHODS));bottom=np.zeros_like(y)
    for x,col,lab in zip(np.array(point).T,colors,['Success ≥10%','Success <10%','Failed','Declined']):
        ax.barh(y,x,left=bottom,color=col,label=lab,height=.68)
        for j,b in enumerate(x):
            if b>=len(done)*.053:
                ax.text(bottom[j]+b/2,j,str(b),ha='center',va='center',color=INK if col==colors[-1] else 'white',fontsize=8,fontweight='bold')
        bottom+=x
    ax.set_yticks(y,METHODS);ax.invert_yaxis()
    ax.set(xlim=(0,len(done)),xlabel='Matched cases (count)')
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,fontsize=8.5)
    savefig(fig,folder/'tradeoff')

def finish(folder,done,mode,sig,versions,err,parallel):
    total=len(jobs(mode)); complete=len(done)==total
    report(folder,done);common_report(folder,done)
    # Choose a late interruption by seed order, never by outcome.
    first=jobs(mode)[0][1]
    manifest=dict(version=VER,python=sys.version,platform=platform.platform(),libraries=versions,signature=sig,
        compiled_screen=bool(FAST),local_simulation_workers=parallel,numeric_check_max_abs=err,mode=mode,complete=complete,
        cases=len(done),expected=total,policies=METHODS,case_seconds=sum(r['wall_s'] for r in done))
    manifest["midpoint_audit"]=audit_grid(folder,done)
    tradeoff(folder,done)
    lookup={(a['cfg']['s'],a['cfg']['k']):a for a in done}
    for s,k in [(5,first+1),(5,first+2),(5,first),(1,first)]:
        rec=lookup.get((s,k))
        if rec is None or not rec['rows'][-1].get('trace'):continue
        cfg=rec['cfg']; tag=rec['rows'][-1]['trace']
        tr=readtrace(filefor(folder,s,k),tag)
        manifest.update(figure_scenario=s,figure_seed=k,figure_trace=tag)
        manifest['replay']=replay_bsk(cfg,tr)
        print("Basilisk torque replay",manifest['replay'],flush=True)
        if not manifest['replay']['passed']:raise RuntimeError('Replay mismatch. Preserve checkpoints for diagnosis.')
        folder.joinpath('dynamics.xml').write_text(xml(cfg))
        folder.joinpath('scene.xml').write_text(xml(cfg,True))
        print("Rendering recorded 3D poses...",flush=True)
        manifest['graphics']=capture(cfg,tr,folder)
        break
    atomic(folder/'manifest.json',dump(manifest))
    label='complete' if complete else 'partial'
    bundle=folder.parent/(folder.name+'_'+label+'.zip')
    tmp=bundle.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(folder.glob('*')):
            if f.is_file() and not f.name.endswith('.part'):z.write(f,folder.name+'/'+f.name)
        for r in done:
            f=filefor(folder,r['cfg']['s'],r['cfg']['k'])
            z.write(f,folder.name+'/cases/'+f.name,compress_type=zipfile.ZIP_STORED)
    os.replace(tmp,bundle)
    print('COMPLETE' if complete else 'PAUSED - rerun with the same settings',bundle,flush=True)
    return bundle
if __name__=='__main__':
    mode=sys.argv[1].upper();root=Path(sys.argv[2]).resolve()
    limit=float(sys.argv[3]); keep=sys.argv[4]=='1'
    DYN,IK=symbolic();compile_screen();validate_screen();nom=model(case(1,0))
    err=verify(nom);sig,versions=identity(keep)
    folder=root/('ORBIT_v0_'+mode+'_'+sig)
    print('ORBIT v0 | CPU |',mode,'|',len(jobs(mode)),'cases x',len(METHODS),'policies |',versions,flush=True)
    print('Checkpoint folder',folder,flush=True)
    data=collect(folder,mode,sig,nom,limit,keep)
    finish(folder,data,mode,sig,versions,err,1)
'''
if __name__ == '__main__':
    run_orbit(ENGINE)
