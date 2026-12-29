import argparse
from pathlib import Path
import torch
from .config import Config
from .tokenizer import Tokenizer
from .format import write_model,split_model
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="work/best.pt"); p.add_argument("--out",default="deploy"); p.add_argument("--split-mib",type=float,default=0,help="Split model into transfer-friendly .tns chunks"); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True); c=Config(**ck["config"]); tok=Tokenizer(ck["merges"])
    if tok.vocab!=c.vocab: raise ValueError("Tokenizer does not match config")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    tok.export(out/"roai_tokenizer.tns")
    weights={k:v.detach().float().cpu().numpy() for k,v in ck["model"].items()}
    path=out/"roai_model.tns"
    write_model(path,c,weights,(out/"roai_tokenizer.tns").read_bytes())
    print(f"{c.params:,} parameters; {path.stat().st_size/2**20:.2f} MiB on disk")
    if a.split_mib: print(f"Split into {split_model(path,a.split_mib)} parts + manifest")
