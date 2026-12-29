"""Prepare local JSONL or UTF-8 text. No network downloads."""
import argparse, json, random
from pathlib import Path

SEED = [
("hi","Hello! What would you like to explore?"),
("helo","Hi! How can I help?"),
("wyd","I'm ready to answer a question or work on a project."),
("what is ram","RAM is the temporary working memory used by a computer."),
("what is a cpu","A CPU executes instructions and performs calculations."),
("what is an arduino","An Arduino is a programmable microcontroller board."),
("what is a transformer","A transformer uses attention to model relationships between tokens."),
("what is a token","A token is a piece of text used as an input or output by a language model."),
("what is usb","USB is a standard for connecting devices and exchanging data."),
("how does an lcd work","An LCD controls light passing through liquid crystal cells to show an image."),
("what is a resistor","A resistor opposes current flow in a circuit."),
("what is a pixel","A pixel is a small element of a digital image."),
("can you move","Movement hardware is not connected. I can only generate text."),
("are you conscious","No. I am a small language model that generates text."),
("selam","Merhaba! Nasıl yardımcı olabilirim?"),
("nasılsın","Merhaba! Sorularını yanıtlamaya hazırım."),
("nasilsin","Merhaba! Sorularını yanıtlamaya hazırım."),
("tesekkurler","Rica ederim!"),
("islemci nedir","İşlemci komutları çalıştıran donanımdır."),
("ram nedir","RAM, bilgisayarın geçici çalışma belleğidir."),
("işlemci nedir","İşlemci komutları çalıştıran ve hesaplama yapan donanımdır."),
("arduino nedir","Arduino, programlanabilir bir mikrodenetleyici platformudur."),
("piksel nedir","Piksel, dijital görüntünün küçük bir parçasıdır."),
("teşekkürler","Rica ederim!"),
("görüşürüz","Görüşmek üzere!"),
("robot hareket ediyor mu","Hayır. Hareket donanımı bağlı değil."),
("what is 2 plus 2","2 + 2 = 4."),
("explain binary","Binary is a base-two number system with digits zero and one."),
("ikilik sistem nedir","İkilik sistem sıfır ve bir rakamlarını kullanır."),
]
def seed():
    for u,a in SEED: yield {"user":u,"assistant":a}
    # Small deterministic arithmetic examples, intended only for pipeline testing.
    for i in range(1,36):
        for j in (2,3,5,7,11):
            yield {"user":f"What is {i} + {j}?","assistant":f"{i} + {j} = {i+j}."}
            yield {"user":f"{i} kere {j} kaç eder?","assistant":f"{i} × {j} = {i*j}."}
    for x in range(1,60):
        yield {"text":f"Example number {x}: its square is {x*x}. Sayı {x}, karesi {x*x}."}

def read(path):
    p=Path(path)
    if p.suffix.lower()==".jsonl":
        for n,line in enumerate(p.read_text(encoding="utf-8").splitlines(),1):
            if not line.strip(): continue
            r=json.loads(line)
            if isinstance(r.get("text"),str) and r["text"].strip(): yield {"text":r["text"]}
            elif all(isinstance(r.get(k),str) and r[k].strip() for k in ("user","assistant")):
                yield {k:r[k] for k in ("user","assistant")}
            else: raise ValueError(f"{p}:{n}: need text or user + assistant")
    else:
        # Paragraph records; retain newlines within paragraphs.
        for para in p.read_text(encoding="utf-8").split("\n\n"):
            if para.strip(): yield {"text":para.strip()}

def main():
    p=argparse.ArgumentParser(); p.add_argument("files",nargs="*")
    p.add_argument("--seed-data",action="store_true"); p.add_argument("--out",default="work")
    a=p.parse_args()
    rows=list(seed()) if a.seed_data else []
    for f in a.files: rows.extend(read(f))
    unique={json.dumps(r,ensure_ascii=False,sort_keys=True):r for r in rows}
    if len(unique)<20: p.error("At least 20 distinct records required; use --seed-data for smoke only.")
    rows=list(unique.values()); random.Random(42).shuffle(rows)
    # Keep identical prompts together, preventing direct duplicate-prompt leakage.
    groups={}
    for r in rows:
        key=r.get("user",r.get("text","")).strip().casefold()
        groups.setdefault(key,[]).append(r)
    keys=list(groups); random.Random(43).shuffle(keys)
    n=max(1,len(keys)//10); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for name,ks in [("val",keys[:n]),("train",keys[n:])]:
        subset=[r for k in ks for r in groups[k]]
        with (out/(name+".jsonl")).open("w",encoding="utf-8") as f:
            for r in subset: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(name,len(subset))
if __name__=="__main__": main()
