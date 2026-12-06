"""Cross-encoder re-ranking of the top-N candidates of a run.

The cross-encoder reads each (query, passage) pair together, so it is more accurate than
embedding similarity but too slow for the whole corpus. Only the top_n candidates per query
are scored; the reordered list is returned as a run.
"""
from __future__ import annotations


def rerank_run(run, queries, doc_text, model_name="BAAI/bge-reranker-base", top_n=50,
               batch_size=64):
    """Re-score the top_n documents of each query with a cross-encoder.

    run:      {query_id: {doc_id: score}} from the first stage
    queries:  {query_id: text}
    doc_text: {doc_id: text}
    Returns {query_id: {doc_id: rerank_score}} for the top_n candidates only.
    """
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(model_name, device=device)

    keys, pairs = [], []
    for qid, cands in run.items():
        top = sorted(cands.items(), key=lambda kv: -kv[1])[:top_n]
        for doc, _ in top:
            keys.append((qid, doc))
            pairs.append((queries[qid], doc_text[doc]))

    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=True)

    out: dict[str, dict[str, float]] = {}
    for (qid, doc), s in zip(keys, scores):
        out.setdefault(qid, {})[doc] = float(s)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


class Qwen3Reranker:
    """Model-card usage of Qwen/Qwen3-Reranker-*: relevance = P("yes") from the last-token logits.

    Used by scripts/run_financebench_rerank.py and scripts/run_financebench_requery.py.
    """
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name, max_length, batch_size, instruction, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(self.device).eval()
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.max_length, self.bs, self.instruction = max_length, batch_size, instruction

    def score(self, query, passages):
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(passages), self.bs):
                texts = [f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {p}"
                         for p in passages[s:s + self.bs]]
                enc = self.tok(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                               max_length=self.max_length - len(self.pre) - len(self.suf))
                enc["input_ids"] = [self.pre + ids + self.suf for ids in enc["input_ids"]]
                enc = self.tok.pad(enc, padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out += torch.softmax(two, dim=1)[:, 1].cpu().tolist()
        return out
