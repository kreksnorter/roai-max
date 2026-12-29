"""Generate intentionally untrained test files for transfer to an Nspire."""
import argparse
from pathlib import Path
import numpy as np
from roai.config import CONFIGS
from roai.tokenizer import learn
from roai.prepare import seed
from roai.format import order,write_model
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="smoke_fixture");a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    c=CONFIGS["smoke"];tok=learn((v for r in seed() for v in r.values()),c.vocab)
    rng=np.random.default_rng(42)
    w={n:(np.ones(s,np.float32) if len(s)==1 else rng.normal(0,.04,s).astype(np.float32)) for n,s in order(c)}
    tp=out/"roai_tokenizer.tns";tok.export(tp)
    write_model(out/"roai_model.tns",c,w,tp.read_bytes())
    print("UNTRAINED test fixture created, not a chatbot.")
