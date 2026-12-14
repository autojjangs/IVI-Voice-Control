"""Routing uses only the request, model scores and the rule preview."""
import re
from common.core import planner

def high_risk(text, parts):
    reasons = []
    if len(parts)>1:
        reasons.append("multiple_clauses")
    if re.search(r"말고|하지\s*마|지\s*말|지\s*마|말아|빼고|제외|남겨|유지|그대로|건드리지|안\s*되|않", text):
        reasons.append("negation_or_preservation")
    if len(planner.PHONE.findall(text))>1:
        reasons.append("multiple_devices")
    return reasons


def triggers(text,parts,ranking,options):
    reasons=high_risk(text,parts)
    for hits in ranking.values():
        if options.min_gap is not None and hits[0]["score"]-hits[1]["score"]<options.min_gap:
            reasons.append("low_margin")
        if options.min_score is not None and hits[0]["score"]<options.min_score:
            reasons.append("low_score")
    return sorted(set(reasons))
