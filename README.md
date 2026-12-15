# Safe Bayesian optimization setpoint advisor

Python package: `bo_engine`.

This is is . It uses **safe Bayesian optimization** and proposes one setting at a time. It has been tested on synthetic plants only. 

- It optimizes one objective under any number of constraints. **Hard** constraints are kept safe through a safe set and a log barrier. **Soft** constraints are handled through their probability of feasibility.
- After every trial it recommends the best setting tried so far and reports four stop signals.
- Everything specific to a plant is in a configuration file. The code assumes no particular plant.

This repository holds the method, a simulation loop (`run_bo`) that runs it against a simulator, and the experiments that compare it with other methods.

> [!NOTE]
> The current design is only a research core. Several parts of the code need to be refactored to build the actual working advisor. The main aim of this version is to test whether the method works in practice, through simulations on synthetic problems.

## Install

To reproduce the results, start from tag `experiments-v1`. From the repository root:

```bash
git checkout experiments-v1
conda env create -f environment.yml
conda activate bo
pip install -e ".[dev]"
```

There are two environment files, and both create an environment named `bo`:

- `environment.yml` works on any platform.
- `environment.lock.yml` pins the exact environment behind the published results (macOS on Apple silicon only). Use it instead of `environment.yml` to reproduce the numbers exactly.

## Run the tests

```bash
pytest                            # the advisor: 258 tests
pytest experiments/common/tests   # the shared experiment code: 77 tests
```

## Reproduce the results

```bash
python experiments/benchmark/run.py       # 240 runs, about 5 minutes
python experiments/benchmark/analyse.py   # summary tables and figures
python experiments/portability/run.py     # 5 runs on a second plant, about 20 seconds
python experiments/example_run/run.py     # one example session, about 5 seconds
```

The committed results were produced from the development version of this code (the commit recorded in `runs.csv`). Re-running at tag `experiments-v1` reproduces them exactly, apart from the commit, dirty and wall-time values. [experiments/README.md](experiments/README.md) describes the plants, the methods compared, the measures and how to read the results.

## Use the advisor on a simulator

Run this from the repository root:

```python
import sys
sys.path.insert(0, "tests")  # the toy simulator is in the tests folder

from bo_engine import load_config, run_bo
from toy_problems import ToySimulator

config = load_config("config/example_toy.yaml")
log = run_bo(config, ToySimulator(config, noise_seed=1), seed=0)

print(log.stop_reason, len(log.trials), log.first_fired)
print(log.after_trial[-1]["recommendation"]["setting"])
```

A simulator is any callable that takes a setting (a dict of setpoint values, in real units) and returns a dict of outputs, with `None` for a missing reading.

`run_bo(config, simulator, seed, max_trials=None, log_path=None, stop_on=())` returns a `TrialLog` with:

- every trial, what was proposed and why;
- after every trial, the recommendation, the stop signals, the model hyperparameters and the fit diagnostics;
- any warnings, and the first trial at which each stop signal fired.

By default a run uses its full budget. `stop_on` ends it early on any of `target_reached`, `little_left_to_gain` and `stagnation`. `log_path` also writes the log as a JSON file. The same seed gives the same log.

## Repository layout

| Path | Contents |
|---|---|
| `src/bo_engine/` | The advisor: configuration, models, safety, proposals, recommendation, stop signals and `run_bo` |
| `tests/` | Its tests; `tests/toy_problems.py` is a fictional toy simulator |
| `config/example_toy.yaml` | Example configuration with generic values |
| `experiments/benchmark/` | Comparison of four methods on three variants of a synthetic plant |
| `experiments/portability/` | The advisor on a second synthetic plant with a different structure |
| `experiments/example_run/` | One example session, shown trial by trial |
| `experiments/common/` | Shared experiment code: plants, baselines, measures, figures and configurations, with tests |

## Sources for the method

The equations the advisor uses come from the sources below. The thesis this repository accompanies (Rabenasolo, 2026) explains them in Chapters 2 and 3 and records every design choice in its Appendix 2. Each item names the module that implements it.

**1. Gaussian process posterior** (`models/gp.py`, computed by BoTorch and GPyTorch). With training inputs $X$, readings $y$, a constant prior mean $m$, kernel matrix $K$ and noise variance $\sigma^2$:

$$\mu_n(x) = m + k_n(x)^\top (K + \sigma^2 I)^{-1} (y - m), \qquad \sigma_n^2(x) = k(x, x) - k_n(x)^\top (K + \sigma^2 I)^{-1} k_n(x)$$

Sources: Rasmussen and Williams (2006, Chapter 2); Frazier (2018).

**2. Kernel and hyperparameters** (`models/gp.py`, `models/fitting.py`). A Matérn 5/2 kernel with one length scale per setpoint (automatic relevance determination). Hyperparameters are fitted by maximizing the log marginal likelihood plus the log-normal length-scale prior. Sources: Rasmussen and Williams (2006, Chapters 4 and 5).

**3. Leave-one-out check of the fit** (`models/diagnostics.py`). With $\alpha = (K + \sigma^2 I)^{-1}(y - m)$:

$$y_i - \mu_{-i} = \frac{\alpha_i}{[(K + \sigma^2 I)^{-1}]_{ii}}, \qquad \sigma_{-i}^2 = \frac{1}{[(K + \sigma^2 I)^{-1}]_{ii}}$$

Source: Rasmussen and Williams (2006, Equation 5.12).

**4. Expected improvement** (BoTorch, used by `acquisition.py`). For a maximization problem with incumbent $f^*$ and $z = (\mu(x) - f^*)/\sigma(x)$:

$$\mathrm{EI}(x) = (\mu(x) - f^*)\,\Phi(z) + \sigma(x)\,\varphi(z)$$

Sources: Jones et al. (1998); Frazier (2018); Garnett (2023).

**5. Constrained expected improvement for the soft constraints** (`acquisition.py`). The improvement is weighted by the probability that every soft constraint is met:

$$\mathrm{CEI}(x) = \mathrm{EI}(x) \prod_{q} \Pr\big(c_q(x) \le 0\big)$$

Sources: Gardner et al. (2014); Letham et al. (2019).

**6. Log form of EI and CEI** (`acquisition.py`, BoTorch's `LogExpectedImprovement` and `LogConstrainedExpectedImprovement`). The acquisition is computed as a logarithm so that it stays numerically stable where the improvement is close to zero. Sources: Ament et al. (2023); Balandat et al. (2020).

**7. Cautious margin and safe set for the hard constraints** (`safety.py`). For a hard constraint $c$ with an upper limit:

$$m_c^\beta(x) = \mathrm{limit}_c - \big(\mu_c(x) + \sqrt{\beta}\,\sigma_c(x)\big)$$

A setting is in the safe set when $m_c^\beta(x) \ge 0$ for every hard constraint. Sources: Krishnamoorthy and Doyle (2022, 2023). The safe set built from a confidence bound follows Sui et al. (2015) and Berkenkamp et al. (2023).

**8. Exploit score: log CEI plus a log barrier** (`acquisition.py`):

$$\mathrm{score}(x) = \log \mathrm{CEI}(x) + \tau \sum_{c\ \text{hard}} \ln m_c^\beta(x)$$

Sources: the interior-point (log-barrier) method of Krishnamoorthy and Doyle (2022, 2023). The finite penalty that replaces the logarithm outside the safe set is a numerical safeguard of this implementation.

**9. Exploration step that grows the safe set** (`exploration.py`). With probability $\epsilon$, the advisor proposes the eligible safe candidate with the highest score $\sum_{c} \big(\ln m_c^\beta(x) - \ln m_c^0(x)\big)^2$, where $m_c^0$ is the margin of the mean prediction. The step is adapted from Krishnamoorthy and Doyle (2023, Algorithm step 13).

**10. Safe initial point and initial design** (`initial_design.py`). Trial 1 is the known safe setting $u_0$ (Krishnamoorthy and Doyle, 2023). The following trials are a Latin hypercube in the initial box set by the engineer (McKay et al., 1979; Frazier, 2018). Setting the search and initial boxes from the engineer's knowledge follows the idea of using expert knowledge as prior information (Mikkola et al., 2024).

**11. Prior mean of a hard-constraint GP at the limit** (`models/gp.py`, `build_hard_gp`). Far from the data, the prediction falls back to the limit, so unexplored settings are not assumed to be safe. This is a design choice of this work, argued in Subsection 3.2.3 of the thesis. It departs from the usual zero or constant prior mean (Rasmussen and Williams, 2006, p. 27).

### References

Ament, S., Daulton, S., Eriksson, D., Balandat, M., & Bakshy, E. (2023). Unexpected improvements to expected improvement for Bayesian optimization. In *Advances in Neural Information Processing Systems* (Vol. 36). Curran Associates.

Balandat, M., Karrer, B., Jiang, D. R., Daulton, S., Letham, B., Wilson, A. G., & Bakshy, E. (2020). BoTorch: A framework for efficient Monte-Carlo Bayesian optimization. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 21524–21538). Curran Associates.

Berkenkamp, F., Krause, A., & Schoellig, A. P. (2023). Bayesian optimization with safety constraints: Safe and automatic parameter tuning in robotics. *Machine Learning, 112*(10), 3713–3747. https://doi.org/10.1007/s10994-021-06019-1

Frazier, P. I. (2018). *A tutorial on Bayesian optimization* (arXiv:1807.02811). arXiv. https://doi.org/10.48550/arXiv.1807.02811

Gardner, J. R., Kusner, M. J., Xu, Z., Weinberger, K. Q., & Cunningham, J. P. (2014). Bayesian optimization with inequality constraints. In *Proceedings of the 31st International Conference on Machine Learning* (Vol. 32, No. 2, pp. 937–945). PMLR. https://proceedings.mlr.press/v32/gardner14.html

Garnett, R. (2023). *Bayesian optimization*. Cambridge University Press. https://doi.org/10.1017/9781108348973

Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization, 13*(4), 455–492. https://doi.org/10.1023/A:1008306431147

Krishnamoorthy, D., & Doyle, F. J., III. (2022). Safe Bayesian optimization using interior-point methods—Applied to personalized insulin dose guidance. *IEEE Control Systems Letters, 6*, 2834–2839. https://doi.org/10.1109/LCSYS.2022.3179330

Krishnamoorthy, D., & Doyle, F. J., III. (2023). Model-free real-time optimization of process systems using safe Bayesian optimization. *AIChE Journal, 69*(4), Article e17993. https://doi.org/10.1002/aic.17993

Letham, B., Karrer, B., Ottoni, G., & Bakshy, E. (2019). Constrained Bayesian optimization with noisy experiments. *Bayesian Analysis, 14*(2), 495–519. https://doi.org/10.1214/18-BA1110

McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. *Technometrics, 21*(2), 239–245. https://doi.org/10.1080/00401706.1979.10489755

Mikkola, P., Martin, O. A., Chandramouli, S., Hartmann, M., Abril Pla, O., Thomas, O., Pesonen, H., Corander, J., Vehtari, A., Kaski, S., Bürkner, P.-C., & Klami, A. (2024). Prior knowledge elicitation: The past, present, and future. *Bayesian Analysis, 19*(4), 1129–1161. https://doi.org/10.1214/23-BA1381

Rabenasolo, N. (2026). *Safe Bayesian optimization of setpoints in biogas upgrading plants* [Bachelor's thesis, Jamk University of Applied Sciences].

Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian processes for machine learning*. MIT Press.

Sui, Y., Gotovos, A., Burdick, J. W., & Krause, A. (2015). Safe exploration for optimization with Gaussian processes. In *Proceedings of the 32nd International Conference on Machine Learning* (Vol. 37, pp. 997–1005). PMLR. https://proceedings.mlr.press/v37/sui15.html

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for the full text.
