# API
decode(text) parses JSON trees with depth at most nine. Leaves are x, y or finite bounded numbers. Binary operators are +, -, *, /. Unary operators are sin, cos, exp, log, square and cube. No Python evaluation. evaluate(tree,x,y) clips operands, limits exponential arguments to ±12, uses log of protected magnitude and maps near-zero divisor results to zero.

simplify(tree) uses SymPy with a 40-node cap. complexity counts tree nodes. search(x,z,y=None,method='gp',budget=100,guide=None,seed=42) accepts up to 10,000 samples. Guided search needs a trained Guide from train(). It selects finite productions and does not autoregressively generate arbitrary formulas. Budget is capped at 5,000 candidates. The search is stochastic with fixed default seeds.
