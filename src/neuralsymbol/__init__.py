"""Numeric symbolic regression over restricted prefix trees."""

import json
import math
import random
import time

import numpy as np
import sympy as sp
import torch
from torch import nn

UNARY = ("sin", "cos", "exp", "log", "square", "cube")
BINARY = ("+", "-", "*", "/")
BASES = (
    "x",
    ("square", "x"),
    ("cube", "x"),
    ("sin", "x"),
    ("cos", "x"),
    ("exp", "x"),
    ("/", "x", ("+", 1, ("square", "x"))),
    ("sin", ("square", "x")),
    ("*", "x", "y"),
    ("+", "x", "y"),
)


def validate(tree, depth=0):
    if depth > 9:
        raise ValueError("Depth limit")
    if isinstance(tree, (int, float)) and math.isfinite(tree) and abs(tree) <= 1e6:
        return
    if isinstance(tree, str) and tree in ("x", "y"):
        return
    if (
        not isinstance(tree, (list, tuple))
        or not tree
        or not (
            (tree[0] in UNARY and len(tree) == 2)
            or (tree[0] in BINARY and len(tree) == 3)
        )
    ):
        raise ValueError("Invalid expression")
    for child in tree[1:]:
        validate(child, depth + 1)


def decode(text: str):
    if len(text) > 4096:
        raise ValueError()
    tree = json.loads(text)
    validate(tree)
    return tree


def complexity(tree):
    return (
        1 + sum(complexity(t) for t in tree[1:])
        if isinstance(tree, (list, tuple))
        else 1
    )


def evaluate(tree, x, y=None):
    validate(tree)
    x = np.asarray(x, dtype=float)
    env = {"x": x, "y": np.zeros_like(x) if y is None else np.asarray(y, dtype=float)}
    if not all(np.isfinite(a).all() for a in env.values()):
        raise ValueError("Nonfinite variable")

    def visit(t):
        if isinstance(t, str):
            return env[t]
        if isinstance(t, (float, int)):
            return np.full_like(x, t)
        op = t[0]
        a = np.clip(visit(t[1]), -1e6, 1e6)
        if op in UNARY:
            return {
                "sin": np.sin,
                "cos": np.cos,
                "square": np.square,
                "cube": lambda u: u**3,
                "exp": lambda u: np.exp(u.clip(-12, 12)),
                "log": lambda u: np.log(np.maximum(abs(u), 1e-8)),
            }[op](a)
        b = np.clip(visit(t[2]), -1e6, 1e6)
        return {
            "+": np.add,
            "-": np.subtract,
            "*": np.multiply,
            "/": lambda u, v: np.divide(
                u, v, out=np.zeros_like(u), where=abs(v) > 1e-8
            ),
        }[op](a, b)

    return visit(tree)


def symbolic(tree):
    validate(tree)

    def visit(t):
        if isinstance(t, str):
            return sp.Symbol(t, real=True)
        if isinstance(t, (int, float)):
            return sp.Rational(str(t))
        a = visit(t[1])
        if len(t) == 2:
            return {
                "sin": sp.sin,
                "cos": sp.cos,
                "exp": sp.exp,
                "log": lambda u: sp.log(sp.Abs(u)),
                "square": lambda u: u**2,
                "cube": lambda u: u**3,
            }[t[0]](a)
        b = visit(t[2])
        return {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "/": lambda: a / b,
        }[t[0]]()

    return visit(tree)


def simplify(tree):
    if complexity(tree) > 40:
        raise ValueError("Simplification budget")
    return sp.simplify(symbolic(tree))


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(3, 32, batch_first=True)
        self.head = nn.Linear(32, len(BASES))

    def forward(self, data):
        return self.head(self.rnn(data)[0][:, -1])

    def propose(self, x, y, z):
        with torch.no_grad():
            scores = self(
                torch.tensor(np.stack([x, y, z], 1), dtype=torch.float32)[None]
            )[0]
        return [BASES[i] for i in scores.argsort(descending=True).tolist()]


def train(epochs=65):
    if not 1 <= epochs <= 250:
        raise ValueError()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    x = np.linspace(-1.5, 1.5, 32)
    examples = []
    for i in range(600):
        y = rng.uniform(-1, 1, len(x))
        z = evaluate(BASES[i % len(BASES)], x, y) * rng.uniform(0.5, 2.5) + rng.uniform(
            -1, 1
        )
        examples.append(np.stack([x, y, z], 1))
    data = torch.tensor(np.stack(examples), dtype=torch.float32)
    labels = torch.arange(len(data)) % len(BASES)
    model = Guide()
    opt = torch.optim.Adam(model.parameters(), 0.012)
    for _ in range(epochs):
        for idx in torch.randperm(500).split(64):
            loss = nn.functional.cross_entropy(model(data[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = (model(data[500:]).argmax(1) == labels[500:]).float().mean().item()
    return model.eval(), acc


def search(x, z, y=None, method="gp", budget=100, guide=None, seed=42):
    if not 4 <= budget <= 5000 or method not in ["gp", "random", "guided"]:
        raise ValueError()
    x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
    y = np.zeros_like(x) if y is None else np.asarray(y, dtype=float)
    if (
        x.shape != y.shape
        or x.shape != z.shape
        or x.ndim != 1
        or not 3 <= len(x) <= 10000
        or not np.isfinite(z).all()
    ):
        raise ValueError()
    start = time.perf_counter()
    rng = random.Random(seed)

    def random_tree(depth):
        if depth == 0 or rng.random() < 0.28:
            return rng.choice(["x", "x", "y", 1, 2])
        if rng.random() < 0.55:
            return (rng.choice(UNARY), random_tree(depth - 1))
        return (rng.choice(BINARY), random_tree(depth - 1), random_tree(depth - 1))

    def paths(t):
        yield ()
        if isinstance(t, tuple):
            for i in range(1, len(t)):
                for p in paths(t[i]):
                    yield (i, *p)

    def cross(a, b):
        point = rng.choice(list(paths(a)))
        for k in rng.choice(list(paths(b))):
            b = b[k]

        def replace(t, path):
            if not path:
                return b
            r = list(t)
            r[path[0]] = replace(t[path[0]], path[1:])
            return tuple(r)

        return replace(a, point)

    pool = []
    records = []
    seen = set()
    proposals = guide.propose(x, y, z)[:4] if method == "guided" else []
    for i in range(budget):
        if i < len(proposals):
            tree = proposals[i]
        elif method == "random" or i < 16 or rng.random() < 0.18:
            tree = random_tree(3)
        else:

            def tournament(pool=pool):
                return min(rng.sample(pool, 3), key=lambda pair: pair[0])[1]

            tree = cross(
                tournament(), tournament() if rng.random() < 0.6 else random_tree(2)
            )
            try:
                validate(tree, 2)
            except ValueError:
                tree = random_tree(2)
        seen.add(str(tree))
        f = evaluate(tree, x, y).clip(-1e6, 1e6)
        a, b = np.linalg.lstsq(np.stack([f, np.ones_like(f)], 1), z, rcond=None)[
            0
        ].clip(-1e6, 1e6)

        def clean(v):
            return int(round(v)) if abs(v - round(v)) < 1e-10 else float(v)

        expr = ("+", ("*", clean(a), tree), clean(b))
        error = evaluate(expr, x, y) - z
        mse = float(np.mean(error**2))
        size = complexity(expr)
        pool.append((mse + size * 1e-7, tree))
        pool = sorted(pool, key=lambda p: p[0])[:24]
        records.append(
            dict(
                tree=expr,
                complexity=size,
                mse=mse,
                mae=float(abs(error).mean()),
                rmse=math.sqrt(mse),
                r2=1 - mse / max(1e-15, float(z.var())),
            )
        )
    frontier = []
    for row in sorted(records, key=lambda r: (r["complexity"], r["mse"])):
        if not frontier or row["mse"] < frontier[-1]["mse"]:
            frontier.append(row)
    return dict(
        best=min(frontier, key=lambda r: r["mse"] + r["complexity"] * 1e-7),
        pareto=frontier,
        distinct=len(seen),
        evaluations=budget,
        seconds=time.perf_counter() - start,
    )
