"""Local multilingual E5 retrieval over the active DriveScript catalog."""
import os
from pathlib import Path
from threading import Lock

MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class CapabilitySearch:
    def __init__(self, capabilities):
        self.entries = [entry for entry in capabilities if entry["implemented"]]
        self.lock = Lock()
        self.vectors = None

    def _load(self):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(os.environ["LOCALAPPDATA"]) / "DriveScript/models/multilingual-e5-small" / REVISION
        self.np = np
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        passages = []
        for entry in self.entries:
            fields = [entry["name"], entry["description"], *entry.get("goals", [])]
            passages.append("passage: " + " · ".join(dict.fromkeys(fields)))
        self.vectors = np.concatenate([self._encode(passages[i:i + 8])
                                       for i in range(0, len(passages), 8)])

    def _encode(self, texts):
        np = self.np
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {"input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                  "attention_mask": mask,
                  "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64)}
        hidden = self.session.run(None, {i.name: inputs[i.name] for i in self.session.get_inputs()})[0]
        mean = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)

    def search(self, text, top_k=5, candidate_ids=None):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000:
            raise ValueError("1~2000자의 명령을 입력해 주세요.")
        indices = [i for i, entry in enumerate(self.entries)
                   if candidate_ids is None or entry["id"] in candidate_ids]
        if type(top_k) is not int or not 1 <= top_k <= len(indices):
            raise ValueError(f"top_k는 1~{len(indices)}의 정수여야 합니다.")
        with self.lock:
            if self.vectors is None:
                self._load()
            scores = self.vectors @ self._encode(["query: " + text.strip()])[0]
        matches = []
        for index in sorted(indices, key=lambda i: -scores[i])[:top_k]:
            entry = self.entries[index]
            matches.append({"id": entry["id"], "name": entry["name"], "score": float(scores[index])})
        return {"model": MODEL_ID, "revision": REVISION, "candidates": matches}
