import numpy as np, cv2, json
from astropy.io import fits
R='m1_paper/'
P=fits.open(R+'3dmap_XYZflux.fits')[0].data.astype('f8'); S=.0031056
im=np.nan_to_num(fits.open(R+'m1.deep_frame.fits')[0].data.astype('f8'))
c=(1039.008,1076.989)
D=im[int(c[1])-600:int(c[1])+600,int(c[0])-600:int(c[0])+600][::-1]          # north up; centre at (600.0,599.x)
H=np.zeros((1200,1200),'f4'); ix=(P[:,0]/S+600).round().astype(int); iy=(599-P[:,1]/S).round().astype(int)
ok=(ix>=0)&(ix<1200)&(iy>=0)&(iy<1200); np.add.at(H,(iy[ok],ix[ok]),np.minimum(P[ok,3],60))
hs=cv2.imread('img/hst.jpg').astype('f4'); k=3864/4; h1=cv2.resize(hs,(1932,1932),interpolation=cv2.INTER_AREA)   # half size
g=h1.max(2)
def hp(a,s,t): b=cv2.GaussianBlur(a,(0,0),s)-cv2.GaussianBlur(a,(0,0),t); return b/ (np.sqrt(cv2.GaussianBlur(b*b,(0,0),4*t))+np.percentile(np.abs(b),60)+1e-6)
u8=lambda a:np.clip(a*50+128,0,255).astype('u1')
d8=u8(hp(np.arcsinh(np.clip(D-np.median(im),0,None).astype('f4')/2000),1,8)); g8=u8(hp(g,2.0,14))
sf=cv2.SIFT_create(12000); k1,e1=sf.detectAndCompute(d8,None); k2,e2=sf.detectAndCompute(g8,None)
m=[a for a,b in cv2.BFMatcher().knnMatch(e1,e2,k=2) if a.distance<.8*b.distance]
p=np.float32([k1[a.queryIdx].pt for a in m]); q=np.float32([k2[a.trainIdx].pt for a in m])
M,inl=cv2.estimateAffine2D(p,q,ransacReprojThreshold=4); print(len(m),inl.sum(),M,'scale',np.sqrt(abs(np.linalg.det(M[:,:2]))))
# refine on points image vs HST filaments
tpl=cv2.GaussianBlur(np.sqrt(H),(0,0),1.0)
T=hp(tpl,1.0,10).astype('f4'); G=hp(g,2.0,18).astype('f4')
Minv=M.astype('f4')
for s in (2.5,1.2,.6):
    cc,Minv=cv2.findTransformECC(cv2.GaussianBlur(T,(0,0),s),cv2.GaussianBlur(G,(0,0),s*1.7),Minv,cv2.MOTION_AFFINE,(3,200,1e-6),None,1); print(s,cc,Minv.tolist())
np.save('w/M.npy',Minv)
W=cv2.warpAffine(tpl,Minv,(1932,1932)); W=np.clip(W/np.percentile(W,99.5),0,1)
o=np.zeros((1932,1932,3),'u1'); o[...,1]=np.clip(g*1.3,0,255); o[...,2]=W*255; cv2.imwrite('w/reg1.jpg',o[300:1700,100:1800])
