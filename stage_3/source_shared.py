"""Shared-path evaluator for the recovered source, not a general optimizer."""
import numpy as np
from stage_2.baseline import points64
from .snowflake import count, manual_fold
from .source_field import triangle, seed_star

def evaluate(points, depth):
    count(depth)
    q=points64(points).copy()
    result=seed_star(q)
    scale=1.
    for _ in range(depth):
        q=3*manual_fold(q)-[0,2]
        scale/=3
        np.minimum(result,scale*triangle(q*[1,-1]),out=result)
    return result
