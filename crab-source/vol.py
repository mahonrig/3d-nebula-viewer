"""inner glow volume, star list and packing for the viewer"""
import numpy as np, cv2, json, sys
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
OUT=sys.argv[1]; D=4.6; W=1932; PSR=np.array([2016.7,1959.0])/2-.25; ARC=.3203/1.6502
P=np.load('w/pts.npz'); XY,pz,fl=P['XY'],P['pz'],P['fl']; g=np.load('w/glow.npz'); rng=np.random.default_rng(5)
p=np.c_[(XY-PSR)/W,pz]; p[:,1]*=-1; r=np.linalg.norm(p,axis=1); dirs=p/r[:,None]
# outer edge of the measured gas in every direction
n=600; i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i; fib=np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
T=cKDTree(dirs); hull=np.array([np.percentile(r[q],88) if len(q)>25 else np.nan for q in T.query_ball_point(fib,.24)])
ok=~np.isnan(hull); hull[~ok]=hull[ok][cKDTree(fib[ok]).query(fib[~ok])[1]]; print('hull radius',np.percentile(hull,[0,25,50,75,100]))
N,NZ=192,128; Z0,Z1=-.5,.5
u=(np.arange(N)+.5)/N; z=Z0+(np.arange(NZ)+.5)/NZ*(Z1-Z0)
Zg,V,U=np.meshgrid(z,u,u,indexing='ij'); X=(U-PSR[0]/W); Y=-(V-PSR[1]/W)          # (photo sizes; the viewer applies the perspective)
R=np.sqrt(X*X+Y*Y+Zg*Zg)+1e-6; q=np.stack([X/R,Y/R,Zg/R],-1).reshape(-1,3)
d,k=cKDTree(fib).query(q,k=5,workers=-1); w=np.exp(-(d/.12)**2)+1e-9; H=((hull[k]*w).sum(1)/w.sum(1)).reshape(R.shape); x=R/H
def nz(c,seed,s=(1,1,1)):
    r_=np.random.default_rng(seed); a=r_.standard_normal(tuple(int(m//(c*t))+3 for m,t in zip((NZ,N,N),s))).astype('f4'); a=ndi.zoom(a,[ (m+2*c*t)/k_ for m,t,k_ in zip((NZ,N,N),s,a.shape)],order=3)[:NZ,:N,:N]; return a/a.std()
wisp=1-np.abs(nz(26,1)*.7+nz(12,2)*.45); wisp=np.clip(wisp,-1.5,1); tex=np.exp(.75*wisp+.35*nz(9,4))
sm=lambda a,b,t:(lambda y:y*y*(3-2*y))(np.clip((t-a)/(b-a),0,1))
rho=(1-sm(.72,1.12,x))*(.30+1.3*np.exp(-(R/.15)**2))*tex
# the pulsar's equatorial wind: a tilted disc, near side to the north-west
pa=np.radians(124); a=X*np.sin(pa)-Y*np.cos(pa); b=X*np.cos(pa)+Y*np.sin(pa); b=np.where(True,X*np.cos(pa)+Y*-np.sin(pa)*-1,b)
inc=np.radians(61); h=Zg*np.cos(inc)-a*np.sin(inc); rad=np.sqrt(np.maximum(R*R-h*h,0)); RT=44/ARC/W
rho+=2.6*np.exp(-(h/.016)**2)*np.exp(-((rad-.55*RT)/(.5*RT))**2)*np.exp(.4*wisp)
rho+=1e-3+.25*np.exp(-(Zg/.10)**2)*sm(.95,1.35,np.sqrt(X*X+Y*Y)/np.clip(H,.05,9))    # beyond the measured gas
rho=ndi.gaussian_filter(rho,.7); rho/=rho.sum(0,keepdims=True)*(Z1-Z0)/NZ; EM=float(np.percentile(rho,99.98)); print('EM',EM)
e=np.round(np.sqrt(np.clip(rho/EM,0,1))*255).astype('u1'); at=np.zeros((8*N,16*N),'u1')
for k in range(NZ): at[(k>>4)*N:(k>>4)*N+N,(k&15)*N:(k&15)*N+N]=e[k]
cv2.imwrite(OUT+'/emis.png',at)
G=np.clip(cv2.resize(g['G'].astype('f4'),(480,480),interpolation=cv2.INTER_AREA),0,None); GM=float(G.max()); cv2.imwrite(OUT+'/glow.png',np.round(np.sqrt(G/GM)*255).astype('u1')[...,::-1])
# splats: 13 byte planes, one after another (x y z as 16 bit, r g b on a log scale, size, slope of the depth in x and y, thickness), so the PNG compresses well
A=np.load('w/splats.npy'); A=A[(A[:,4:7].max(1)>.004)]; m=len(A)
E16=lambda v,a,b:np.clip(np.round((v-a)/(b-a)*65535),0,65535).astype('u2')
lo,hi=.002,6.; lg=lambda c:np.where(c<lo*.7,0,np.clip(np.round(np.log(np.maximum(c,1e-9)/lo)/np.log(hi/lo)*254)+1,1,255)).astype('u1')
sl=lambda v:np.round(127.5+127*np.sign(v)*np.sqrt(np.clip(3.5*np.tanh(np.abs(v)/3.5)/8,0,1)))      # slopes up to 8, finer near zero
xx=E16(A[:,0]/W,-.3,1.3); yy=E16(A[:,1]/W,-.3,1.3); zz=E16(A[:,2],-.7,.7)
pl=[xx>>8,xx&255,yy>>8,yy&255,zz>>8,zz&255,lg(A[:,4]),lg(A[:,5]),lg(A[:,6]),np.round(np.clip(A[:,3],0,8)*31.8),sl(A[:,7]*W),sl(A[:,8]*W),np.round(np.clip(A[:,9]*W/12,0,1)**.5*255)]
WP=3072; hp=int(np.ceil(m/3/WP)); img=np.zeros((hp*len(pl),WP,3),'u1')
for k,b_ in enumerate(pl): t=np.zeros(hp*WP*3,'u1'); t[:m]=b_; img[k*hp:(k+1)*hp]=t.reshape(3,hp,WP).transpose(1,2,0)
cv2.imwrite(OUT+'/splats.png',img[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,9])
st=[]
for i,s in enumerate(np.r_[g['S1'],g['S2']]):
    if np.hypot(*(s[:2]-PSR))<5: continue
    zz_=rng.uniform(-3.2,-.65) if rng.random()<.7 else rng.uniform(.6,1.5); f=float(s[2]) if s[2]>=2 else float(-np.log(1-min(.97,s[2]*1.15)))
    st.append([round(float(v),4) for v in (s[0]/W,s[1]/W,zz_,f,*s[3:6])])
json.dump({"tilt":1,"n":m,"hp":hp,"lo":lo,"hi":hi,"EM":EM,"N":N,"NZ":NZ,"Z0":Z0,"Z1":Z1,"GM":GM,"W":W,"PSR":(PSR/W).tolist(),"stars":st},open(OUT+'/meta.json','w'))
print('splats',m,'stars',len(st))
