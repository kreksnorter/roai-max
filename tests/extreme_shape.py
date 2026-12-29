"""Check full-size file layout and one streaming pass without PyTorch.
The synthetic model has zero weights (except RMS scales), so logits must be zero."""
import tempfile,struct,os,signal,subprocess,re,time
from pathlib import Path
import numpy as np
from roai.config import CONFIGS
from roai.tokenizer import Tokenizer,BASE,BOS
from roai.format import order,fnv
from .smoke import run,EXE
if __name__=="__main__":
    c=CONFIGS["extreme"]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        ids=[BASE+i for i in range(256) if i not in (9,10,11,12,13,32)]
        merges=[(a,b) for a in ids for b in ids][:c.vocab-261]
        tok=Tokenizer(merges);path=d/"roai_tokenizer.tns";tok.export(path)
        with (d/"roai_model.tns").open("wb") as f:
            f.write(struct.pack("<4s6I",b"RME1",c.vocab,c.dim,c.layers,c.heads,c.context,fnv(path.read_bytes())))
            block=struct.pack("<f",1)+bytes(32)
            for name,s in order(c):
                if len(s)==1:f.write(struct.pack("<f",1)*s[0])
                else:
                    n=s[0]*s[1]//64
                    while n:
                        k=min(n,4096);f.write(block*k);n-=k
        a=np.fromstring(run(d,"--logits",BOS).stdout.decode(),sep=" ")
        assert len(a)==28000 and np.all(a==0)
        print(f"Extreme 28K-vocabulary, 96,912,000-parameter streaming pass: {(d/'roai_model.tns').stat().st_size:,} bytes")
        prompt=[BOS,3,110,111,4]
        def trial(flag):
            start=time.perf_counter();p=run(d,flag,*prompt);t=time.perf_counter()-start
            a=np.fromstring(p.stdout.decode(),sep=" ")
            assert len(a)==28000 and np.all(a==0)
            read=int(re.search(rb"disk_bytes=(\d+)",p.stderr).group(1))
            return read,t
        seq,ts=trial("--fast-seq-logits")
        batch,tb=trial("--fast-logits")
        assert batch<seq/3
        print(f"Five-token full-size prompt: sequential {seq:,} read bytes, batched {batch:,}; {seq/batch:.2f}x less IO.")
        print(f"Desktop only: sequential {ts:.3f}s, batched {tb:.3f}s (not an Nspire benchmark).")
        print(run(d,input=b"/stats\n/quit\n").stdout.decode())
        if os.name!="nt":
            # A long prefill gives SIGINT a deterministic opportunity to interrupt.
            p=subprocess.Popen([str(EXE),"--dir",str(d)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            try:
                p.stdin.write(b"hello "*40+b"\n");p.stdin.flush()
                while True:
                    line=p.stdout.readline()
                    if not line:raise RuntimeError("Process exited before prefill")
                    if b"Prompt " in line:break
                p.send_signal(signal.SIGINT)
                output,err=p.communicate(b":quit\n",timeout=15)
                assert p.returncode==0 and b"interrupted" in output and b"previous context retained" in output,(output,err)
                print("Host SIGINT interrupted a full-size prefill cleanly")
            finally:
                if p.poll() is None:p.kill();p.wait()
