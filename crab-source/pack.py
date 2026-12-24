"""Put a trained result into the viewer's format. usage: pack.py TRAIN_NPZ TRAINED_NPZ SCENE_DIR [STRENGTH] (rewrites splats.png and meta.json there)
STRENGTH 0..1 blends from the untrained splats (0) to the trained ones (1); the front view is the same at every strength"""
import sys, json, numpy as np, cv2
z=np.load(sys.argv[1]); t=np.load(sys.argv[2]); O=sys.argv[3]; A=z["A"].copy(); W=int(z["W"]); off=float(z["off"]); assert int(t["n"])==len(A)
k_=float(sys.argv[4]) if len(sys.argv)>4 else 1.; mix=lambda a,b: a+k_*(b.astype("f4")-a)
A[:,2]+=k_*t["dz"]/1e5; A[:,7]=mix(A[:,7],t["sx"]); A[:,8]=mix(A[:,8],t["sy"]); A[:,9]=mix(A[:,9],t["th"]); A[:,4:7]*=mix(1.,t["gain"])[:,None]; A=A[A[:,4:7].max(1)>.004]; m=len(A)
E16=lambda v,a,b:np.clip(np.round((v-a)/(b-a)*65535),0,65535).astype("u2"); lo,hi=.002,6.
lg=lambda c:np.where(c<lo*.7,0,np.clip(np.round(np.log(np.maximum(c,1e-9)/lo)/np.log(hi/lo)*254)+1,1,255)).astype("u1")
sl=lambda v:np.round(127.5+127*np.sign(v)*np.sqrt(np.clip(np.abs(v)/8,0,1)))
xx,yy,zz=E16((A[:,0]+off)/W,-.3,1.3),E16((A[:,1]+off)/W,-.3,1.3),E16(A[:,2],-.7,.7)
pl=[xx>>8,xx&255,yy>>8,yy&255,zz>>8,zz&255,lg(A[:,4]),lg(A[:,5]),lg(A[:,6]),np.round(np.clip(A[:,3],0,8)*31.8),sl(A[:,7]),sl(A[:,8]),np.round(np.clip(A[:,9]*W/12,0,1)**.5*255)]
WP=3072; hp=int(np.ceil(m/3/WP)); img=np.zeros((hp*len(pl),WP,3),"u1")
for k,b in enumerate(pl): q=np.zeros(hp*WP*3,"u1"); q[:m]=b; img[k*hp:(k+1)*hp]=q.reshape(3,hp,WP).transpose(1,2,0)
cv2.imwrite(O+"/splats.png",img[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,9]); M=json.load(open(O+"/meta.json")); M.update(n=m,hp=hp); json.dump(M,open(O+"/meta.json","w")); print("splats",m,"step",int(t["step"]))
