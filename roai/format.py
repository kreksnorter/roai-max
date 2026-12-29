"""RME1: portable little-endian weights, signed symmetric int4 blocks of 64."""
import struct
import numpy as np
GROUP=64
def fnv(data):
    h=2166136261
    for b in data: h=((h^b)*16777619)&0xffffffff
    return h

def order(c):
    yield "emb.weight",(c.vocab,c.dim)
    yield "pos.weight",(c.context,c.dim)
    for i in range(c.layers):
        pre=f"blocks.{i}."
        yield pre+"n1.weight",(c.dim,)
        for k in ("q","k","v","o"): yield pre+k+".weight",(c.dim,c.dim)
        yield pre+"n2.weight",(c.dim,)
        yield pre+"up.weight",(c.hidden,c.dim)
        yield pre+"down.weight",(c.dim,c.hidden)
    yield "norm.weight",(c.dim,)

def quantize(a):
    a=np.asarray(a,dtype=np.float32)
    if not np.isfinite(a).all(): raise ValueError("Nonfinite weight")
    if a.ndim==1: return a.astype("<f4").tobytes(),a
    if a.shape[-1]%GROUP: raise ValueError("Unaligned matrix")
    blocks=a.reshape(-1,GROUP)
    scale=np.max(np.abs(blocks),axis=1)/7
    scale=np.where(scale==0,1,scale).astype("<f4")
    q=np.clip(np.rint(blocks/scale[:,None]),-7,7).astype(np.int8)
    nib=(q.astype(np.int16)&15).astype(np.uint8)
    packed=nib[:,::2]|(nib[:,1::2]<<4)
    raw=np.concatenate([scale.view(np.uint8).reshape(-1,4),packed],axis=1)
    return raw.tobytes(),(q.astype(np.float32)*scale[:,None]).reshape(a.shape)

def write_model(path,c,weights,token_bytes,reference=False):
    c.validate(); dequant={}
    with open(path,"wb") as f:
        f.write(struct.pack("<4s6I",b"RME1",c.vocab,c.dim,c.layers,c.heads,c.context,fnv(token_bytes)))
        for name,shape in order(c):
            a=np.asarray(weights[name],dtype=np.float32)
            if a.shape!=shape: raise ValueError(f"Shape mismatch {name}: {a.shape} vs {shape}")
            blob,dq=quantize(a); f.write(blob)
            if reference: dequant[name]=dq
    return dequant

def split_model(path,mib=8):
    """Replace a complete model with a manifest plus sequential transfer chunks."""
    from pathlib import Path
    path=Path(path);size=path.stat().st_size
    chunk=int(mib*2**20)
    if not 1024<=chunk<=16*2**20 or not 28<=size<=200000000:
        raise ValueError("Chunk/model size out of range")
    n=(size+chunk-1)//chunk
    if n>256: raise ValueError("Too many chunks")
    with path.open("rb") as f:
        for i in range(n):
            piece=path.with_name(f"{path.stem}.{i:02d}.tns")
            piece.write_bytes(f.read(chunk))
    path.write_bytes(struct.pack("<4sIII",b"RMS1",size,chunk,n))
    return n
