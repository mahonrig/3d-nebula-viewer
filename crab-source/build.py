"""Crab Nebula scene: Hubble's photo spread over the measured 3D positions of the filaments (Martin et al. 2021, SITELLE).
World: 1 unit = the photo's width (3.63 pc at 2 kpc), pulsar at the origin, +z toward us, viewpoint at z = D."""
import numpy as np, cv2, json, os, sys, time
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
t0=time.time(); log=lambda *a: print(f'{time.time()-t0:5.1f}s',*a,flush=True)
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
D=4.6; W=1932; PSR=np.array([2016.7,1959.0])/2-.25          # pulsar, px in the half-size photo
ARC=.3203/1.6502; PC=W*ARC*9.696e-3; log('photo width pc',PC)   # 2 kpc
rng=np.random.default_rng(3)
blur=lambda a,s: cv2.GaussianBlur(a,(0,0),s)
def noise(n,cell,seed,shape=None):
    r=np.random.default_rng(seed); m=n//cell+4
    return cv2.resize(r.standard_normal((m,m)).astype('f4'),(m*cell,m*cell),interpolation=cv2.INTER_CUBIC)[cell:cell+n,cell:cell+n]
# ---------- photo -> light
im=cv2.imread('img/hst.jpg')[...,::-1]; im=cv2.resize(im,(W,W),interpolation=cv2.INTER_AREA).astype('f4')/255
st=cv2.imread('img/hst_stars.jpg')[...,::-1]; st=cv2.resize(st,(W,W),interpolation=cv2.INTER_AREA).astype('f4')/255
valid=cv2.erode(cv2.morphologyEx((im.max(2)>.012).astype('u1'),cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((5,5)))
valid=ndi.binary_fill_holes(cv2.morphologyEx(valid,cv2.MORPH_OPEN,np.ones((25,25)))).astype('u1')
edge=np.clip((cv2.distanceTransform(np.pad(valid,1),cv2.DIST_L2,5)[1:-1,1:-1]-4)/70,0,1); edge=edge*edge*(3-2*edge)
# stars: compact, isolated, near neutral
def stars(a,thr):
    l=a.min(2); pk=l-blur(l,6); mx=ndi.maximum_filter(pk,9)==pk
    y,x=np.nonzero(mx&(pk>thr)); o=[]
    ang=np.arange(16)/16*2*np.pi; ring=lambda R,x,y:l[np.clip((y+R*np.sin(ang)).round().astype(int),0,W-1),np.clip((x+R*np.cos(ang)).round().astype(int),0,W-1)]
    for X,Y in zip(x,y):
        p=a[Y,X]; b=np.median(ring(9,X,Y)); h=p.min()-b
        if h<thr or p.min()/p.max()<.72: continue
        r5=ring(5,X,Y)-b
        if np.sort(r5)[11]>.33*h or (h<.35 and r5.max()>.55*h): continue
        o.append((X,Y,h,*(p/p.max())))
    return np.array(o)
S1=stars(im,.2); S2=stars(st,.09)
S2=S2[valid[S2[:,1].astype(int),S2[:,0].astype(int)]==0] if len(S2) else S2
# the few brightest stars are saturated discs with spikes, which the test above skips
n,lb,stt,cen=cv2.connectedComponentsWithStats((cv2.GaussianBlur(st.min(2),(0,0),1)>.62).astype('u1')); bright=[]
for i in range(1,n):
    x,y,w,h,ar=stt[i]; X,Y=cen[i]
    if ar<14 or ar>160 or ar<.5*w*h or max(w,h)>60 or max(w,h)>2.2*min(w,h): continue
    X0,Y0=int(round(X)),int(round(Y)); c=st[Y0,X0]; ang=np.arange(8)/8*2*np.pi+np.pi/8; Q=max(w,h)*.75+7
    b=np.median(st[np.clip((Y+Q*np.sin(ang)).astype(int),0,W-1),np.clip((X+Q*np.cos(ang)).astype(int),0,W-1)].min(1))
    if c.min()>.85 and b<.45: bright.append((X,Y,2.+ar/60,1.,1.,1.)); print('bright',X,Y,ar,b)
B=np.array(bright); 
far=lambda S: S[(np.hypot(S[:,None,0]-B[None,:,0],S[:,None,1]-B[None,:,1])>14).all(1)]
S1=far(S1); S2=far(S2); off=cv2.distanceTransform(1-valid,cv2.DIST_L2,5); S2=S2[off[S2[:,1].astype(int),S2[:,0].astype(int)]>14]; inn=valid[B[:,1].astype(int),B[:,0].astype(int)]>0; S1=np.r_[B[inn],S1]; S2=np.r_[B[~inn],S2]
log('stars',len(S1),len(S2),'bright',len(B))
mask=np.zeros((W,W),'u1'); rad=[]
def reach(l,x,y):                      # how far a star's halo runs
    ang=np.arange(24)/24*2*np.pi
    for R in range(3,26):
        v=l[np.clip((y+R*np.sin(ang)).round().astype(int),0,W-1),np.clip((x+R*np.cos(ang)).round().astype(int),0,W-1)]; w=l[np.clip((y+(R+3)*np.sin(ang)).round().astype(int),0,W-1),np.clip((x+(R+3)*np.cos(ang)).round().astype(int),0,W-1)]
        if np.median(v)-np.median(w)<.012: return R
    return 25
Lm=im.mean(2)
for s in S1: r=int(5+1.25*np.sqrt((s[2]-2)*60)) if s[2]>=2 else reach(Lm,s[0],s[1])+1 if s[2]>.3 else 4; rad.append(r); cv2.circle(mask,(int(s[0]),int(s[1])),int(r),1,-1)
for s,r in zip(S1,rad):
    if r>13 or (r>9 and s[2]<2):
        for a in (0,np.pi/2): d=np.array([np.cos(a),np.sin(a)])*(r*3 if s[2]>=2 else r*2.2); c=s[:2]; cv2.line(mask,tuple((c-d).astype(int).tolist()),tuple((c+d).astype(int).tolist()),1,3)
clean=cv2.inpaint((im*255).astype('u1'),mask,4,cv2.INPAINT_TELEA).astype('f4')/255
clean=np.where(mask[...,None]>0,clean,im)
ped=np.array([np.percentile(clean[(valid>0)&(edge>.9)][:,c],1.5) for c in range(3)],'f4'); log('pedestal',ped)
sky=np.clip(clean-ped,0,.985)
L=-np.log(1-sky*.985)*edge[...,None].astype('f4')           # display = 1-exp(-L)
np.save('w/clean.npy',(clean*255).astype('u1'))
# glow volume part (smooth lower envelope), then soft patches, then fine filaments
q=cv2.resize(L,(W//4,W//4),interpolation=cv2.INTER_AREA)
env=np.stack([ndi.percentile_filter(q[...,c],22,size=13) for c in range(3)],-1); env=blur(env.astype('f4'),7)
G=cv2.resize(env,(W,W),interpolation=cv2.INTER_CUBIC); G=np.minimum(G,blur(L,14)*.97)
R=np.clip(L-G,0,None)
C=4; Wc=W//C
rs=cv2.resize(R,(Wc,Wc),interpolation=cv2.INTER_AREA); soft=np.stack([ndi.percentile_filter(rs[...,c],35,size=5) for c in range(3)],-1).astype('f4'); soft=blur(soft,1.2)
Rf=np.clip(R-cv2.resize(soft,(W,W),interpolation=cv2.INTER_CUBIC),0,None)
log('light: glow/soft/fine/total',G.mean(),soft.mean(),Rf.mean(),L.mean())
# ---------- measured points -> photo pixels
P=fits.open('m1_paper/3dmap_XYZflux.fits')[0].data.astype('f8'); F=np.load('w/M.npy'); s=.0025789974
gx=P[:,0]/s+600; gy=599-P[:,1]/s; px=F[0,0]*gx+F[0,1]*gy+F[0,2]; py=F[1,0]*gx+F[1,1]*gy+F[1,2]
pz=P[:,2]/PC; fl=np.clip(P[:,3],0,np.percentile(P[:,3],99.5)); r3=np.hypot(np.hypot((px-PSR[0])/W,(py-PSR[1])/W),pz)
XY=np.c_[px,py]; T3=cKDTree(np.c_[px/W,py/W,pz]); d,_=T3.query(np.c_[px/W,py/W,pz],k=7,workers=-1)
keep=(d[:,6]<.010)&(r3<.62); log('points',len(P),'kept',keep.sum(),'z range',np.percentile(pz[keep],[1,50,99]))
XY=XY[keep]; pz=pz[keep]; fl=fl[keep]; T=cKDTree(XY)
np.savez('w/pts.npz',XY=XY,pz=pz,fl=fl)
# ---------- depth: the measured points scatter in depth from one to the next (spectral noise), which broke the filaments into dots from the side.
# Each point's depth is refitted with a small tilted plane through its neighbours on the same filament, three times over.
gr2=lambda Z:np.gradient(Z)[::-1]
def planefit(dx,dy,Z,w):
    """weighted plane z = c + a dx + b dy (slightly damped slopes): c, a, b"""
    s0=w.sum(1)+1e-12; mx=(w*dx).sum(1)/s0; my=(w*dy).sum(1)/s0; mz=(w*Z).sum(1)/s0; x=dx-mx[:,None]; y=dy-my[:,None]; z=Z-mz[:,None]
    e=.9; xx=(w*x*x).sum(1)/s0+e; yy=(w*y*y).sum(1)/s0+e; xy=(w*x*y).sum(1)/s0; xz=(w*x*z).sum(1)/s0; yz=(w*y*z).sum(1)/s0; q=xx*yy-xy*xy
    a=(xz*yy-yz*xy)/q; b=(yz*xx-xz*xy)/q; return mz-a*mx-b*my,a,b
pz0=pz.copy(); HZ=.016
for it in range(3):
    Q=np.c_[XY/6,pz/HZ]; Tz=cKDTree(Q); nzv=np.empty_like(pz)
    for a in range(0,len(Q),100000):
        sl=slice(a,a+100000); d,i=Tz.query(Q[sl],k=40,workers=-1); w=np.exp(-.5*(d/.8)**2)*np.sqrt(fl[i]+1)
        nzv[sl]=planefit(XY[i,0]-XY[sl,0][:,None],XY[i,1]-XY[sl,1][:,None],pz[i],w)[0]
    pz=nzv; log('depth smoothing',it,'moved',np.sqrt(np.mean((pz-pz0)**2)))
# front and back wall as smooth maps, for the light with no measurement nearby (filled in from fine to coarse)
g2=W//2; ix2=np.clip((XY/2).astype(int),0,g2-1); zmid=0.
def fill(mk,val):
    wt=np.zeros((g2,g2),'f4'); np.add.at(wt,(ix2[mk,1],ix2[mk,0]),fl[mk]**.5+1); v=np.zeros((g2,g2),'f4'); np.add.at(v,(ix2[mk,1],ix2[mk,0]),(fl[mk]**.5+1)*val[mk]); o=None
    for s_ in (160,80,40,20,10,5,2.5):
        bw=blur(wt,s_); bv=blur(v,s_)/np.maximum(bw,1e-9); c=bw/(bw+.12) if o is not None else np.ones_like(bw); o=bv if o is None else o*(1-c)+bv*c
    return o
front=pz>zmid; ZF=fill(front,pz); ZB=fill(~front,pz); SF=fill(np.ones(len(pz),bool),front.astype('f8')); log('walls',ZF.mean(),ZB.mean())
nA,nB=noise(W,64,1),noise(W,22,2); nC=noise(W,9,6)*.55+noise(W,5,7)*.3; nBx,nBy=gr2(nB); nCx,nCy=gr2(nC)      # nC: fine ripples, so that threads look torn rather than polished
wig=lambda s1,s2:(noise(W,120,s1)*.55+noise(W,48,s2)*.3)[::2,::2]*.016          # gentle waves, so that the filled-in walls are not perfectly smooth
ZF=ZF+wig(11,12)[:g2,:g2]; ZB=ZB+wig(13,14)[:g2,:g2]; gr=lambda Z:np.gradient(Z)[::-1]; GF,GB=gr(ZF),gr(ZB)
def depths(X,Y,R=6.,K=36):
    """up to two depths (front / back wall) with their slopes, and the share of the first, from the measured points around each pixel"""
    n=len(X); o=np.zeros((n,8))                                       # z a b (first), z a b (second), share, distance to the measured gas
    for a0 in range(0,n,120000):
        sl=slice(a0,a0+120000); x,y=X[sl],Y[sl]; d,i=T.query(np.c_[x,y],k=K,workers=-1); Z=pz[i]; m=len(x); r_=np.arange(m)
        rr=np.maximum(R,d[:,5]*1.05)[:,None]; w=np.exp(-.5*(d/(rr*.5))**2)*np.sqrt(fl[i]+1)
        dx,dy=XY[i,0]-x[:,None],XY[i,1]-y[:,None]
        so=np.argsort(Z,1); Zs=np.take_along_axis(Z,so,1); ws=np.take_along_axis(w,so,1)
        cl=np.c_[np.zeros(m,int),np.cumsum(np.diff(Zs,axis=1)>.018,1)]; sw=np.zeros((m,K)); sz=np.zeros((m,K)); np.add.at(sw,(r_[:,None],cl),ws); np.add.at(sz,(r_[:,None],cl),ws*Zs)
        b=np.argsort(-sw,1)[:,:2]; W_=[]
        for j in (0,1):
            c=sz[r_,b[:,j]]/np.maximum(sw[r_,b[:,j]],1e-9); a=bb=np.zeros(m)
            for _ in range(4):
                u=w*np.exp(-.5*((Z-c[:,None]-a[:,None]*dx-bb[:,None]*dy)/.012)**2); c1,a1,b1=planefit(dx,dy,Z,u); ok=u.sum(1)>1e-6; lim=np.abs(c1-c)<.03; ok&=lim
                c=np.where(ok,c1,c); a=np.where(ok,a1,a); bb=np.where(ok,b1,bb)
            o[sl,3*j]=c; o[sl,3*j+1]=a; o[sl,3*j+2]=bb; W_.append(np.where(sw[r_,b[:,j]]>0,u.sum(1),0))
        same=np.abs(o[sl,0]-o[sl,3])<.012; W_[1]=np.where(same,0,W_[1]); o[sl,6]=W_[0]**1.5/(W_[0]**1.5+W_[1]**1.5+1e-12); o[sl,7]=d[:,5]
    return o
out=[]                                     # x px, y px, z, sigma px, rgb, slope of the depth per px (x, y), thickness
def emit(X,Y,Z,sg,c,a=0,b=0,th=.0012): f=lambda v:np.full(len(X),v,'f8') if np.isscalar(v) else v; out.append(np.c_[X,Y,Z,f(sg),c,f(a),f(b),f(th)])
def bil(M,X,Y): return ndi.map_coordinates(M,[np.clip((Y-.5)/2,0,g2-1),np.clip((X-.5)/2,0,g2-1)],order=1)
RIP=.0024
def place(X,Y,col,sg,thick,lab):
    q=depths(X,Y); far=np.clip((q[:,7]-6)/22,0,1); far=far*far*(3-2*far); xi,yi=X.astype(int),Y.astype(int)
    zf,zb,sf=bil(ZF,X,Y),bil(ZB,X,Y),bil(SF,X,Y); f1=q[:,0]>zmid
    wall=lambda f:(np.where(f,zf,zb),np.where(f,bil(GF[0],X,Y),bil(GB[0],X,Y))/2,np.where(f,bil(GF[1],X,Y),bil(GB[1],X,Y))/2)
    f2=np.where(far>0,~f1,q[:,3]>zmid); w1,w2=wall(f1),wall(f2); sh=q[:,6]; second=np.abs(q[:,3]-w2[0])<.12
    # far from any measurement the light divides over the two walls as the measured gas around it does
    s1=1/(1+np.exp(-((np.where(f1,sf,1-sf)-.5)*7+.9*nA[yi,xi]))); share=sh*(1-far)+s1*far
    mix=lambda k:(q[:,k]*(1-far)+w1[k]*far,np.where(second,q[:,3+k]*(1-far)+w2[k]*far,q[:,3+k]*(far<=0)+w2[k]*(far>0)))
    (z1,z2),(a1,a2),(b1,b2)=mix(0),mix(1),mix(2); rel=thick*nB[yi,xi]+RIP*nC[yi,xi]; rx=thick*nBx[yi,xi]+RIP*nCx[yi,xi]; ry=thick*nBy[yi,xi]+RIP*nCy[yi,xi]; a1=a1+rx; a2=a2+rx; b1=b1+ry; b2=b2+ry; th=thick*(1+far)
    share=np.clip((share-.12)/.76,0,1); A_=share>0; B_=share<1
    emit(X[A_],Y[A_],(z1+rel)[A_],sg,(col*share[:,None])[A_],a1[A_],b1[A_],th[A_]); emit(X[B_],Y[B_],(z2+rel)[B_],sg,(col*(1-share)[:,None])[B_],a2[B_],b2[B_],th[B_]); log(lab,len(X),'->',A_.sum(),B_.sum(),'far',(far>.5).mean())
# pulsar wind: the bright arcs around the pulsar lie in the torus plane (Ng & Romani 2004: axis PA 124 deg, 61 deg from the line of sight)
pa=np.radians(124); nw=np.array([np.sin(pa),np.cos(pa)])      # photo direction (x right, y down) of the torus' near side = north-west
def torus(X,Y): dx,dy=(X-PSR[0])/W,(Y-PSR[1])/W; a=dx*nw[0]+dy*nw[1]; b=-dx*nw[1]+dy*nw[0]; z=a*np.tan(np.radians(61)); return z,np.sqrt(z*z+a*a+b*b)
RT=48/ARC/W
# fine
lum=Rf.max(2); thr=.022; yy,xx=np.nonzero(lum>thr); col=Rf[yy,xx]
tz,tr=torus(xx,yy); neutral=(col.min(1)/np.maximum(col.max(1),1e-6)>.55); dn0=T.query(np.c_[xx,yy],k=6,workers=-1)[0][:,5]
wisp=(tr<RT)&neutral&(dn0>4.5)&(tz>-.2); log('fine px',len(xx),'wisp px',wisp.sum())
ta=nw*np.tan(np.radians(61))/W; emit(xx[wisp],yy[wisp],tz[wisp],.7,col[wisp],ta[0],ta[1],.003)
place(xx[~wisp].astype('f8'),yy[~wisp].astype('f8'),col[~wisp],.7,.0014,'fine')
# soft patches
lc=soft.max(2); yc,xc=np.nonzero(lc>.004); X=(xc+.5)*C-.5+rng.uniform(-1,1,len(xc)); Y=(yc+.5)*C-.5+rng.uniform(-1,1,len(xc))
X=np.clip(X,0,W-1); Y=np.clip(Y,0,W-1)
place(X,Y,soft[yc,xc],C*.7,.005,'soft')
# measured filaments the photo's mosaic does not cover (its cut corners): the measured points, in the colours of the nearest filaments
xi,yi=np.clip(XY.round().astype(int),0,W-1).T; inside=(XY>=0).all(1)&(XY<W).all(1); e=np.where(inside,edge[yi,xi],0); ms=e<.95
lit=lum>.12; ce=cv2.resize(blur((Rf*lit[...,None]*edge[...,None]).astype('f4'),30)/(blur((lit*edge).astype('f4'),30)[...,None]+1e-3),(W,W))
yy2,xx2=np.nonzero((edge>.95)&(blur((lit*edge).astype('f4'),30)>.03)); sub=rng.choice(len(xx2),20000); Tc=cKDTree(np.c_[xx2[sub],yy2[sub]]); dd,ii=Tc.query(XY[ms],k=6)
cc=ce[yy2[sub][ii],xx2[sub][ii]].mean(1); fm=np.sqrt(np.clip(fl[ms],0,60)/12)[:,None]
emit(XY[ms,0],XY[ms,1],pz[ms],1.15,cc*fm*.5*(1-e[ms])[:,None]); log('outside points',ms.sum())
A=np.concatenate(out).astype('f4'); log('splats',len(A))
# for the detail trainer (sim/splat_train): the splats, which depth map each belongs to (-1 = leave alone), and the photo as light
lst=np.repeat([-1,0,1,2,3,-1],[len(o) for o in out]); T_=A.copy(); T_[:,7:9]*=W; np.savez('w/train.npz',A=T_,lst=lst.astype('i1'),W=W,off=0.,cap=3.5)
cv2.imwrite('w/target.png',np.round((1-np.exp(-L))[...,::-1]*255).astype('u1')); cv2.imwrite('w/target_mask.png',((edge>.97)*255).astype('u1'))
np.savez('w/glow.npz',G=G[::2,::2],S1=S1,S2=S2,rad=np.array(rad),L=L[::2,::2],edge=edge[::2,::2])

o=(im[...,::-1]*255).astype('u1').copy()
for q in S1: cv2.circle(o,(int(q[0]),int(q[1])),7,(0,255,0) if q[2]<2 else (0,0,255),1)
cv2.imwrite('w/stars.jpg',np.hstack([o[300:1200,500:1500],(clean[300:1200,500:1500,::-1]*255).astype('u1')]))
