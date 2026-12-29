"""No PyTorch required: test tokenizer, INT4 streams, incremental attention,
CLI history, numeric math, and corrupt-file handling against NumPy."""
import json, os, subprocess, tempfile
from pathlib import Path
import numpy as np
from roai.config import CONFIGS,Config
from roai.tokenizer import learn,Tokenizer,BOS,USER,ASSISTANT
from roai.prepare import seed
from roai.format import write_model,order,split_model

ROOT=Path(__file__).resolve().parents[1]
EXE=ROOT/"build"/("roai.exe" if os.name=="nt" else "roai")
def run(d,*args,input=None,check=True):
    return subprocess.run([str(EXE),"--dir",str(d),*map(str,args)],input=input,capture_output=True,check=check)

def rms(x,w): return x/np.sqrt(np.mean(x*x)+1e-5)*w
def quant_cache(x):
    s=np.max(np.abs(x),axis=-1,keepdims=True)/127
    s=np.where(s==0,1,s)
    q=np.sign(x)*np.floor(np.abs(x/s)+.5)
    return np.clip(q,-127,127)*s
def reference(c,w,ids,kv_quant=True):
    x=w["emb.weight"][ids]+w["pos.weight"][:len(ids)]
    for i in range(c.layers):
        p=f"blocks.{i}."; z=rms_rows(x,w[p+"n1.weight"])
        def heads(name):return (z@w[p+name+".weight"].T).reshape(len(ids),c.heads,-1).transpose(1,0,2)
        q,k,v=heads("q"),heads("k"),heads("v")
        if kv_quant: k,v=quant_cache(k),quant_cache(v)
        score=(q@k.transpose(0,2,1))/np.sqrt(c.dim/c.heads)
        score=np.where(np.triu(np.ones((len(ids),len(ids)),dtype=bool),1),-np.inf,score)
        a=np.exp(score-np.max(score,axis=-1,keepdims=True));a/=a.sum(axis=-1,keepdims=True)
        z=(a@v).transpose(1,0,2).reshape(len(ids),c.dim)
        x=x+z@w[p+"o.weight"].T
        z=rms_rows(x,w[p+"n2.weight"])
        x=x+np.maximum(z@w[p+"up.weight"].T,0)@w[p+"down.weight"].T
    return rms(x[-1],w["norm.weight"])@w["emb.weight"].T
def rms_rows(x,w):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)*w

def parity(d,c,tok,weights):
    tp=d/"roai_tokenizer.tns";tok.export(tp)
    w=write_model(d/"roai_model.tns",c,weights,tp.read_bytes(),True)
    for s in ["hello programming","Türkçe: çözüm, şeker ıİğÜ", "unknown 🦆 test\t\n  x", "aaa bbb"]:
        ids=tok.encode(s)
        assert tok.decode(ids)==s
        native=list(map(int,run(d,"--encode",s).stdout.split()))
        assert native==ids,(s,native,ids)
    print("BPE parity and UTF-8 roundtrip passed")
    ids=[BOS,USER]+tok.encode("hi")+[ASSISTANT]+tok.encode("Hello")
    maxerr=0
    for n in (1,3,len(ids)):
        actual=np.fromstring(run(d,"--logits",*ids[:n]).stdout.decode(),sep=" ")
        expected=reference(c,w,ids[:n])
        maxerr=max(maxerr,float(np.max(np.abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,rtol=2e-3,atol=2e-3)
    print(f"INT4 / INT8-KV logits parity passed; maximum absolute error {maxerr:.8f}")
    out=run(d,input=b":calc sqrt(3492)\n:calc -2^2\n:calc 2^3^2\n:calc 1/0\n:roio status\n:limit 3\n:temp 0\nhi\n:quit\n").stdout
    assert b"59.093" in out and b"Numeric result: -4" in out and b"Numeric result: 512" in out
    assert b"Invalid numeric expression" in out and b"not connected" in out and b"tokens," in out
    assert (d/"roai_history.tns").exists()
    out=run(d,input=b":history\n:stats\n:clear\n:quit\n").stdout
    assert b"You: hi" in out and b"History cleared" in out
    print("CLI generation, math, RoIO stub and history persistence passed")
    # Corrupt model length and tokenizer hash detection.
    mp=d/"roai_model.tns"; original=mp.read_bytes()
    mp.write_bytes(original[:-1]);assert run(d,check=False,input=b"").returncode!=0
    mp.write_bytes(original[:24]+b'\0'*4+original[28:]);assert run(d,check=False,input=b"").returncode!=0
    mp.write_bytes(original)
    print("Truncation and model/tokenizer mismatch rejected")
    n=split_model(mp,0.004)
    actual=np.fromstring(run(d,"--logits",*ids).stdout.decode(),sep=" ")
    np.testing.assert_allclose(actual,reference(c,w,ids),rtol=2e-3,atol=2e-3)
    (d/f"roai_model.{n-1:02d}.tns").unlink()
    assert run(d,check=False,input=b"").returncode!=0
    print("Split-file streaming parity and missing-part rejection passed")

def main():
    c=CONFIGS["smoke"];texts=[v for r in seed() for v in r.values()]
    tok=learn(texts,c.vocab);rng=np.random.default_rng(42)
    weights={name:(np.ones(shape,np.float32) if len(shape)==1 else rng.normal(0,.04,shape).astype(np.float32)) for name,shape in order(c)}
    with tempfile.TemporaryDirectory() as path:
        parity(Path(path),c,tok,weights)
    print("All portable tests passed (random fixture; not trained).")
if __name__=="__main__":main()
