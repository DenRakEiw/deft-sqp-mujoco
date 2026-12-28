"""The same pattern search + annealing as raw_search.sa, but every round starts from the exactly desaturated tape: the only difference is the desaturation."""
from .raw_search import search
def sa(P, a0, budget, seed=0, **k): return search(P, a0, budget, seed, True, **k)
