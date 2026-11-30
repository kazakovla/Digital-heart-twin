"""Вспомогательные функции проверки объёма полостей (см. fem_core.cavity_volume_capped)."""
import numpy as np
from collections import defaultdict
def boundary_loops(faces):
    """Замкнутые контуры свободных рёбер (отверстия поверхности), с ориентацией граней."""
    cnt=defaultdict(int); directed={}
    for f in faces:
        for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])):
            k=(min(a,b),max(a,b)); cnt[k]+=1; directed[k]=(a,b)
    nxt={}
    for k,c in cnt.items():
        if c==1: a,b=directed[k]; nxt[a]=b
    loops=[]; seen=set()
    for s in list(nxt):
        if s in seen: continue
        loop=[s]; seen.add(s); v=nxt[s]
        while v!=s and v in nxt and v not in seen:
            loop.append(v); seen.add(v); v=nxt[v]
        loops.append(loop)
    return loops
def closed_volume(X, faces, loops=None):
    """Объём полости: эндокард + «крышки» (веер к центру каждого отверстия), теорема о дивергенции."""
    loops=boundary_loops(faces) if loops is None else loops
    tri=[X[faces[:,0]],X[faces[:,1]],X[faces[:,2]]]
    V=np.einsum('ij,ij->i',tri[0],np.cross(tri[1],tri[2])).sum()
    for L in loops:
        if len(L)<3: continue
        c=X[L].mean(0); a=X[L]; b=X[np.roll(L,-1)]
        V+=np.einsum('ij,ij->i',b,np.cross(a,np.broadcast_to(c,a.shape))).sum()  # грань (b,a,c): обратный обход
    return abs(V)/6.0
