import numpy as np, time
from hodge_zoning import *
rng=np.random.default_rng(0)
holes=[(6,9,7,12),(18,22,5,8),(14,17,20,25)]
K=build_complex(30,holes)
print("V,E,F",K.V,K.E,K.F)
t=time.time(); b1=betti1(K.d1,K.d2); print("beta1",b1,time.time()-t)
f,H=make_flow(K,rng)
g,c,h,phi=hodge(K.d1,K.d2,f)
print("energies",g@g,c@c,h@h, "sum",g@g+c@c+h@h,"f",f@f)
lab=voronoi_zoning(K,40,rng); Q=quotient(K,lab)
print("m",Q.m,"EZ",Q.EZ,"contractible",zones_contractible(K,lab))
print("b1Z",betti1(Q.d1,Q.d2))
