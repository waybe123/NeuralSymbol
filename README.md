# NeuralSymbol

Search bounded arithmetic expression trees with random sampling, genetic programming or a recurrent grammar guide.

## Install

Tested locally on Windows 11 and Python 3.12.9.

```sh
python -m pip install https://github.com/waybe123/NeuralSymbol/releases/download/v1.0.0/neuralsymbol-1.0.0-py3-none-any.whl
neuralsymbol --help
neuralsymbol benchmark
```

## Usage

```python
import numpy as np
from neuralsymbol import search, simplify
x = np.linspace(-1,1,32)
result = search(x, 2*x+1, budget=80)
print(simplify(result["best"]["tree"]))
```

Run `neuralsymbol generate`, then `neuralsymbol search --file results/data.csv`. Use `neuralsymbol train` before `neuralsymbol discover`. The simplify and evaluate commands take a JSON prefix tree through --tree. CSV columns are x,y,target with no header. Download guide.pt into results to use the released guide.

## Controlled comparison

A 32-unit GRU learned a finite grammar of ten basis productions from 500 synthetic expression-data pairs. Its validation accuracy on 100 new draws was 99%. The top four production choices seed the same genetic search. Mutation inserts random subtrees, crossover exchanges subtrees and a three-way tournament selects parents. A least-squares fit optimizes the outer scale and intercept. Population 24, 80 evaluations, seed 42.

| Strategy | Formal matches / 11 clean | Mean search time |
|---|---:|---:|
| Random | 5 | 13.23 ms |
| Genetic | 4 | 14.13 ms |
| Guided | 10 | 17.82 ms |

Ten test families were represented during training. Only cos(x³) was held out as a family. These results cannot establish broad symbolic discovery. Each task is repeated with Gaussian noise of standard deviation .03. The JSON report includes fit, interpolation, extrapolation, candidate counts, diversity, Pareto front and complexity.

A formal match requires a small residual and a zero SymPy difference under ordinary mathematical semantics. Protected numeric clipping and zero division differ at boundaries. A close fit alone is insufficient evidence of equivalence.

[API reference](docs/API.md) · [Runnable example](examples/demo.py) · [Benchmark report](results/report.json)

Run pytest and Ruff in a source checkout with development tools installed. MIT code. Dependencies retain their upstream licenses.

