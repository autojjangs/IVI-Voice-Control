"""Retrieve the same candidate set for M4 and M5."""
import unicodedata
from common.core import planner

def retrieve(text, find, k):
    parts=planner.clauses(unicodedata.normalize("NFKC",text).strip()) or [text]
    allowed={item["id"] for q in parts for item in find(q)["candidates"][:k]}
    return parts,allowed
