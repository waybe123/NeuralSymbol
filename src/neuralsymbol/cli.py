import argparse
import json
from pathlib import Path

import numpy as np
import psutil
import torch

from . import BASES, Guide, decode, evaluate, search, simplify, train


def benchmark(root):
    model, acc = train()
    torch.save(model.state_dict(), root / "guide.pt")
    rng = np.random.default_rng(7)
    rows = []
    for base in [*BASES, ("cos", ("cube", "x"))]:
        truth = ("+", ("*", 2, base), 1)
        x = np.linspace(-1.5, 1.5, 32)
        y = rng.uniform(-1, 1, 32)
        for noise in [0, 0.03]:
            z = evaluate(truth, x, y) + rng.normal(0, noise, len(x))
            for method in ["random", "gp", "guided"]:
                r = search(x, z, y, method, 80, model)
                tree = r["best"]["tree"]
                for name, grid in [
                    ("interpolation", np.linspace(-1.4, 1.4, 41)),
                    ("extrapolation", np.linspace(1.6, 2.2, 41)),
                ]:
                    other = np.sin(grid)
                    r[name] = float(
                        np.mean(
                            (evaluate(tree, grid, other) - evaluate(truth, grid, other))
                            ** 2
                        )
                        ** 0.5
                    )
                r["formal_match"] = bool(
                    r["best"]["rmse"] < 1e-8 and simplify(("-", tree, truth)) == 0
                )
                rows.append(dict(method=method, noise=noise, target=truth, **r))
    report = dict(
        validation=acc,
        rows=rows,
        peak_ram=getattr(psutil.Process().memory_info(), "peak_wset", None),
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices="generate search train discover simplify evaluate benchmark".split(),
    )
    p.add_argument("--tree", default='["+",["*",2,["sin","x"]],1]')
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--file", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    tree = decode(a.tree)
    if a.action == "benchmark":
        return benchmark(a.out)
    if a.action == "simplify":
        return print(simplify(tree))
    if a.action == "train":
        net, acc = train()
        torch.save(net.state_dict(), a.out / "guide.pt")
        print(acc)
        return
    x = np.linspace(-1.5, 1.5, 32)
    y = np.cos(x)
    z = evaluate(tree, x, y)
    if a.file:
        x, y, z = np.loadtxt(a.file, delimiter=",").T
    if a.action == "generate":
        np.savetxt(a.out / "data.csv", np.stack([x, y, z], 1), delimiter=",")
    elif a.action == "evaluate":
        print(float(np.mean((evaluate(tree, x, y) - z) ** 2)))
    else:
        net = None
        if a.action == "discover":
            net = Guide()
            net.load_state_dict(torch.load(a.out / "guide.pt", weights_only=True))
        print(json.dumps(search(x, z, y, "guided" if net else "gp", a.budget, net)))


if __name__ == "__main__":
    main()
