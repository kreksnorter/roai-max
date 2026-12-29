"""Byte BPE, with five reserved tokens. Merges never cross ASCII whitespace.
The same merge ordering is used in native C."""
import argparse, collections, heapq, json, re, struct
from pathlib import Path

PAD,BOS,EOS,USER,ASSISTANT = range(5)
BASE = 5
SPLIT = re.compile(rb"[^\x09-\x0d\x20]+|[\x09-\x0d\x20]")

class Tokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.pieces = [b""]*BASE + [bytes([i]) for i in range(256)]
        self.ranks = {}
        for pair in self.merges:
            a,b = pair
            if not (0 <= a < len(self.pieces) and 0 <= b < len(self.pieces)) or min(a,b)<BASE or pair in self.ranks:
                raise ValueError("Invalid BPE pair")
            self.ranks[pair] = len(self.pieces)
            self.pieces.append(self.pieces[a]+self.pieces[b])
    @property
    def vocab(self): return len(self.pieces)
    def encode(self, text):
        out=[]
        for word in SPLIT.findall(text.encode("utf-8")):
            s=[b+BASE for b in word]
            while len(s)>1:
                candidates=[(self.ranks.get((a,b), 2**30),i) for i,(a,b) in enumerate(zip(s,s[1:]))]
                rank,i=min(candidates)
                if rank==2**30: break
                s[i:i+2]=[rank]
            out.extend(s)
        return out
    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8","replace")
    def save(self, path):
        Path(path).write_text(json.dumps({"merges":self.merges}),encoding="utf-8")
    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["merges"])
    def export(self,path):
        with open(path,"wb") as f:
            f.write(struct.pack("<4sII",b"RTK1",self.vocab,len(self.merges)))
            for p in self.pieces:
                f.write(struct.pack("<I",len(p))); f.write(p)
            for a,b in self.merges: f.write(struct.pack("<II",a,b))

def learn(texts, size):
    freq=collections.Counter()
    for text in texts:
        freq.update(w for w in SPLIT.findall(text.encode("utf-8")) if len(w)>1)
    seq=[tuple(b+BASE for b in w) for w in freq]
    weight=list(freq.values())
    counts=collections.Counter()
    members=collections.defaultdict(set)
    def pairs(s): return collections.Counter(zip(s,s[1:]))
    for i,s in enumerate(seq):
        for p,n in pairs(s).items():
            counts[p]+=n*weight[i]; members[p].add(i)
    heap=[(-n,p) for p,n in counts.items()]; heapq.heapify(heap)
    merges=[]
    while BASE+256+len(merges)<size and heap:
        neg,p=heapq.heappop(heap)
        if -neg!=counts[p] or not counts[p]: continue
        new=BASE+256+len(merges); merges.append(p)
        changed=set()
        for i in list(members[p]):
            old=seq[i]; nxt=[]; j=0
            while j<len(old):
                if j+1<len(old) and (old[j],old[j+1])==p:
                    nxt.append(new); j+=2
                else: nxt.append(old[j]); j+=1
            before,after=pairs(old),pairs(nxt)
            for q in before.keys()|after.keys():
                counts[q]+=(after[q]-before[q])*weight[i]
                if after[q]: members[q].add(i)
                else: members[q].discard(i)
                changed.add(q)
            seq[i]=tuple(nxt)
        for q in changed:
            if counts[q]: heapq.heappush(heap,(-counts[q],q))
        if len(merges)%1000==0: print("BPE merges:",len(merges),flush=True)
    tok=Tokenizer(merges)
    if tok.vocab!=size:
        raise ValueError(f"Corpus supports only {tok.vocab} tokens; add more diverse text or use a smaller preset.")
    return tok

def texts(path):
    with open(path,encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if "text" in r: yield r["text"]
            else:
                yield r["user"]
                yield r["assistant"]

if __name__=="__main__":
    from .config import CONFIGS
    p=argparse.ArgumentParser(); p.add_argument("--preset",choices=CONFIGS,default="smoke")
    p.add_argument("--train",default="work/train.jsonl"); p.add_argument("--out",default="work/tokenizer.json")
    a=p.parse_args(); t=learn(texts(a.train),CONFIGS[a.preset].vocab)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True); t.save(a.out); print("Vocabulary:",t.vocab)
