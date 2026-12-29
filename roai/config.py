from dataclasses import dataclass, asdict
import json

@dataclass(frozen=True)
class Config:
    vocab: int
    dim: int
    layers: int
    heads: int
    context: int
    @property
    def hidden(self): return self.dim * 4
    @property
    def params(self):
        d = self.dim
        return self.vocab*d + self.context*d + self.layers*(12*d*d+2*d)+d
    def validate(self):
        if not (261 <= self.vocab <= 65535 and 64 <= self.dim <= 1024 and self.dim % 64 == 0
                and 1 <= self.layers <= 24 and 1 <= self.heads <= 16 and self.dim % self.heads == 0
                and 8 <= self.context <= 512):
            raise ValueError("Unsupported model dimensions")
        return self
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f: json.dump(asdict(self), f, indent=2)

CONFIGS = {
    "smoke": Config(320, 64, 2, 4, 64),
    "lite": Config(4096, 256, 6, 4, 256),
    "extreme": Config(28000, 640, 16, 8, 512),
}
