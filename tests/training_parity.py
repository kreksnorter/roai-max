"""Run after a PyTorch-trained checkpoint to compare its quantized model to C."""
import argparse,tempfile
from pathlib import Path
import torch
from roai.config import Config
from roai.tokenizer import Tokenizer
from .smoke import parity,reference
from roai.model import Model
import numpy as np
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True);c=Config(**ck["config"])
    weights={k:v.detach().float().numpy() for k,v in ck["model"].items()}
    model=Model(c);model.load_state_dict(ck["model"]);model.eval()
    ids=[1,3,110,4,120]
    with torch.no_grad(): actual=model(torch.tensor([ids]))[0,-1].numpy()
    np.testing.assert_allclose(actual,reference(c,weights,ids,kv_quant=False),atol=2e-4,rtol=2e-4)
    print("PyTorch full-precision forward parity passed")
    with tempfile.TemporaryDirectory() as d:
        parity(Path(d),c,Tokenizer(ck["merges"]),weights)
