"""Model search and rule validation."""
import os
from pathlib import Path
from common.core import embed, planner, preview, IDS

class TwoThreadE5(embed.CapabilitySearch):
    """Keep the original encoder, pooling and ranking, explicitly set CPU thread budgets."""
    def _load(self):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        directory = Path(os.environ["LOCALAPPDATA"])/"DriveScript/models/multilingual-e5-small"/embed.REVISION
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/"model.onnx"), opt, providers=["CPUExecutionProvider"])
        texts = ["passage: " + " · ".join(dict.fromkeys([x["name"],x["description"],*x.get("goals",[])]))
                 for x in self.entries]
        self.vectors = np.concatenate([self._encode(texts[i:i+8]) for i in range(0,len(texts),8)])


def rule_preview(v, text, snap, find):
    out=planner.interpret(text,snap,find,scope="tasks")
    return preview(v,out["decision"],IDS)
