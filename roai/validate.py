import argparse, math, torch
from pathlib import Path
from .config import Config
from .tokenizer import Tokenizer
from .model import Model
from .train import device,records,evaluate
from .format import quantize
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="work/best.pt")
    p.add_argument("--val",default="work/val.jsonl"); p.add_argument("--device",default="cpu")
    p.add_argument("--mode",choices=["all","chat","text"],default="all"); p.add_argument("--int4",action="store_true",help="Evaluate dequantized INT4 weights (not native INT8 KV)"); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True); c=Config(**ck["config"]); t=Tokenizer(ck["merges"])
    d=device(a.device); m=Model(c)
    weights=ck["model"]
    if a.int4:
        weights={k:torch.from_numpy(quantize(v.float().numpy())[1]) for k,v in weights.items()}
    m.load_state_dict(weights); m.to(d)
    v=evaluate(m,records(a.val,t,c,a.mode),d)
    print(f"held-out token NLL {v:.5f}; perplexity {math.exp(min(v,30)):.3f}")
