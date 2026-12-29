import argparse, json, math, random, time
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from .config import CONFIGS,Config
from .model import Model
from .tokenizer import Tokenizer,PAD,BOS,EOS,USER,ASSISTANT

def device(name):
    if name=="directml":
        import torch_directml
        d=torch_directml.device()
        # Exercise basic operator and backward before allocating model.
        x=torch.ones(2,device=d,requires_grad=True); (x*x).sum().backward()
        return d
    if name=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def records(path,tok,c,mode,seq_len=None):
    result=[]; skipped=0
    length=seq_len or c.context
    with open(path,encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if "text" in r and mode!="chat":
                tokens=[BOS]+tok.encode(r["text"])+[EOS]
                for i in range(0,len(tokens)-1,length):
                    s=tokens[i:i+length+1]
                    result.append((s[:-1],s[1:]))
            if "user" in r and mode!="text":
                u=tok.encode(r["user"]); a=tok.encode(r["assistant"])
                s=[BOS,USER]+u+[ASSISTANT]+a+[EOS]
                if len(s)>length+1: skipped+=1; continue
                # Only predict assistant completion and EOS, not user text.
                start=2+len(u)
                y=s[1:]; y[:start]=[-100]*start
                result.append((s[:-1],y))
    if skipped: print(f"{path}: {skipped} chats skipped (longer than {length} tokens)",flush=True)
    if not result: raise ValueError(f"No usable records in {path} for mode {mode}")
    return result

def batch(rows,dev):
    n=max(len(x) for x,y in rows)
    x=torch.tensor([x+[PAD]*(n-len(x)) for x,y in rows],dtype=torch.long)
    y=torch.tensor([y+[-100]*(n-len(y)) for x,y in rows],dtype=torch.long)
    return x.to(dev),y.to(dev)

def loss_fn(model,x,y):
    logits=model(x)
    return F.cross_entropy(logits.reshape(-1,model.c.vocab),y.reshape(-1),ignore_index=-100,reduction="sum")

@torch.no_grad()
def evaluate(model,rows,dev,bs=1,limit=0):
    model.eval(); total=0.; count=0
    rows=rows[:limit] if limit else rows
    for i in range(0,len(rows),bs):
        part=rows[i:i+bs]; x,y=batch(part,dev)
        n=sum(t!=-100 for _,ys in part for t in ys)
        total+=float(loss_fn(model,x,y).cpu()); count+=n
    model.train(); return total/max(count,1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--preset",choices=CONFIGS,default="smoke")
    p.add_argument("--device",choices=["auto","cpu","cuda","directml"],default="auto")
    p.add_argument("--work",default="work"); p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch",type=int,default=1); p.add_argument("--accum",type=int,default=4)
    p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--eval-every",type=int,default=50)
    p.add_argument("--val-limit",type=int,default=100); p.add_argument("--mode",choices=["all","chat","text"],default="all")
    p.add_argument("--seq-len",type=int,default=0,help="Optional shorter training context for memory testing")
    p.add_argument("--resume"); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.steps,a.batch,a.accum,a.eval_every)<1: p.error("positive steps, batch, accum and eval interval required")
    torch.manual_seed(a.seed); rng=random.Random(a.seed)
    work=Path(a.work); tok=Tokenizer.load(work/"tokenizer.json"); c=CONFIGS[a.preset].validate()
    if tok.vocab!=c.vocab: raise ValueError("Tokenizer/preset vocabulary mismatch")
    if a.seq_len and not 8<=a.seq_len<=c.context: p.error("seq-len must fit preset context")
    train=records(work/"train.jsonl",tok,c,a.mode,a.seq_len); val=records(work/"val.jsonl",tok,c,a.mode,a.seq_len)
    d=device(a.device); model=Model(c).to(d)
    if a.resume:
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        if ck["config"]!=asdict(c) or ck["merges"]!=tok.merges: raise ValueError("Checkpoint config/tokenizer mismatch")
        model.load_state_dict(ck["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,foreach=False)
    print(f"Device {d}; parameters {sum(p.numel() for p in model.parameters()):,}; train records {len(train)}; validation {len(val)}",flush=True)
    start=time.time(); best=float("inf")
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True); sumloss=0.
        parts=[rng.choices(train,k=a.batch) for _ in range(a.accum)]
        n=sum(t!=-100 for part in parts for _,ys in part for t in ys)
        for part in parts:
            x,y=batch(part,d); l=loss_fn(model,x,y); (l/n).backward(); sumloss+=float(l.detach().cpu())
        if a.device!="directml": torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=False)
        opt.step()
        if step==1 or step%10==0: print(f"step {step}/{a.steps} loss {sumloss/n:.4f} elapsed {time.time()-start:.1f}s",flush=True)
        if step%a.eval_every==0 or step==a.steps:
            v=evaluate(model,val,d,a.batch,a.val_limit)
            print(f"validation loss {v:.4f}, perplexity {math.exp(min(v,30)):.2f}",flush=True)
            ck={"config":asdict(c),"merges":tok.merges,"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"step":step}
            tmp=work/"last.tmp"; torch.save(ck,tmp); tmp.replace(work/"last.pt")
            if v<best:
                best=v; tmp=work/"best.tmp"; torch.save(ck,tmp); tmp.replace(work/"best.pt")
if __name__=="__main__": main()
