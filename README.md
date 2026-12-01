# ft_linear_regression

An introduction to machine learning, part of the 42 curriculum.

This project implements a simple linear regression with a single feature, the mileage
of a car, to predict its price. The model is trained from scratch with batch gradient
descent. No library is used to perform the fit itself (no `numpy.polyfit` or similar).

![Dashboard after training](docs/screenshots/dashboard.png)

## Table of contents

- [Overview](#overview)
- [Mathematical background](#mathematical-background)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Bonus features](#bonus-features)
- [Results](#results)
- [License](#license)

## Overview

The project is made of two mandatory programs and a bonus interface:

| Program   | Role                                                                                   |
| --------- | -------------------------------------------------------------------------------------- |
| `train`   | Reads the dataset, runs gradient descent and saves `theta0` and `theta1` to disk.      |
| `predict` | Prompts for a mileage and returns the estimated price using the saved parameters.      |
| `gui`     | Web dashboard to visualize the data, the regression line, the cost and the precision.  |

Before any training, `theta0` and `theta1` are both set to `0`, so the prediction
program returns `0` until a model has been trained.

## Mathematical background

### Hypothesis

The price is estimated with a linear function of the mileage:

```
estimatePrice(mileage) = theta0 + (theta1 * mileage)
```

### Training

At each iteration, the two parameters are updated **simultaneously** using the formulas
from the subject, where `m` is the number of samples in the dataset:

```
tmpTheta0 = learningRate * (1/m) * sum(estimatePrice(mileage[i]) - price[i])
tmpTheta1 = learningRate * (1/m) * sum((estimatePrice(mileage[i]) - price[i]) * mileage[i])

theta0 = theta0 - tmpTheta0
theta1 = theta1 - tmpTheta1
```

Both temporary values are computed from the same errors before either parameter is
modified, which guarantees the simultaneous update required by the subject.

### Feature scaling

Mileages are in the order of `10^5` while prices are in the order of `10^3`. Running
gradient descent on raw values would require a tiny learning rate and a very large
number of iterations. Mileages are therefore normalized with min-max scaling before
training:

```
x = (mileage - min) / (max - min)
```

Once training is complete, the parameters are converted back to the original scale so
that the saved model applies directly to raw mileages:

```
theta0 = theta0' - theta1' * min / (max - min)
theta1 = theta1' / (max - min)
```

The prediction program therefore uses the hypothesis exactly as specified, with no
knowledge of the normalization.

### Cost function

The mean squared error is tracked during training to monitor convergence:

```
J(theta) = (1 / 2m) * sum((estimatePrice(mileage[i]) - price[i])^2)
```

## Requirements

- Python 3.14 or later
- [uv](https://docs.astral.sh/uv/) for dependency management
- GNU Make (optional, for the shortcuts below)

## Installation

```sh
git clone <repository-url> ft_linear_regression
cd ft_linear_regression
make install
```

`make install` runs `uv sync`, which creates a virtual environment in `.venv`, installs
the dependencies declared in `pyproject.toml` and the project itself. The programs
are then available as subcommands of a single `ft_linear_regression` executable:

```sh
uv run ft_linear_regression <train|predict|evaluate|gui> [options]
# equivalent to
uv run python -m ft_linear_regression <train|predict|evaluate|gui> [options]
```

Every subcommand accepts `-h` to list its options, plus these common ones:

| Option          | Description                                         |
| --------------- | --------------------------------------------------- |
| `--config PATH` | Configuration file (default `config/default.yaml`)  |
| `-v, --verbose` | Show debug logs (config loading, cost every 10% of training) |
| `-q, --quiet`   | Only show warnings and errors                       |

Logs go to stderr as `HH:MM:SS LEVEL module message`, colored when stderr is a
terminal (set `NO_COLOR=1` to disable, `FORCE_COLOR=1` to force). Results such as the
estimated price go to stdout. Invalid arguments, missing or malformed files and invalid
configuration are reported with a one-line error and a non-zero exit status; add `-v`
to also get the traceback.

## Usage

### Make targets

| Target         | Description                                              |
| -------------- | -------------------------------------------------------- |
| `make install` | Install the dependencies (default target).               |
| `make train`   | Train the model with the default configuration.         |
| `make predict` | Run the interactive prediction program.                  |
| `make evaluate`| Compute the precision of the trained model.              |
| `make gui`     | Start the web dashboard on `http://127.0.0.1:8050`.      |
| `make clean`   | Remove `__pycache__` directories.                        |
| `make fclean`  | Same as `clean`, and remove the trained model and venv.  |
| `make re`      | Full rebuild (`fclean` then `install`).                  |

### Training

```sh
uv run ft_linear_regression train [options]
```

| Option                  | Description                                  | Default                 |
| ----------------------- | -------------------------------------------- | ----------------------- |
| `--data PATH`           | Dataset CSV with `km,price` columns          | from config             |
| `--dest PATH`           | Output model file                            | from config             |
| `--learning-rate FLOAT` | Gradient descent learning rate, `> 0`        | from config             |
| `--iterations INT`      | Number of gradient descent iterations, `>= 1`| from config             |

Example:

```sh
$ make train
theta0 = 8499.599649933163
theta1 = -0.02144896359170181
cost   = 222822.62
saved to data/model.json
```

If gradient descent diverges (learning rate too high), training stops with an error
and the previous model file is left untouched.

The model is stored as JSON. Only `theta0` and `theta1` are used to predict; the
`metadata` block records how the model was trained:

```json
{
  "theta0": 8499.599649933163,
  "theta1": -0.02144896359170181,
  "metadata": {
    "learning_rate": 0.1,
    "iterations": 10000,
    "final_cost": 222822.62253563676,
    "dataset_path": "data/data.csv",
    "samples": 24,
    "mileage_min": 22899.0,
    "mileage_max": 240000.0,
    "trained_at": "2026-11-26T17:37:02+00:00"
  }
}
```

A file containing only `theta0` and `theta1` is also accepted.

### Prediction

```sh
uv run ft_linear_regression predict [options]
```

| Option          | Description                                        | Default               |
| --------------- | -------------------------------------------------- | --------------------- |
| `--model PATH`  | Model file to load                                 | from config           |
| `--mileage KM`  | Mileage to evaluate, skips the interactive prompt  | prompt                |

Without `--mileage`, the program prompts for a value. Invalid input (non-numeric,
negative, infinite or NaN) is rejected and the prompt is shown again. The same values
are rejected by `--mileage`.

```sh
$ make predict
Enter a mileage (km): 100000
Estimated price: 6354.70
```

If no model file exists, both parameters default to `0` as required by the subject,
and a warning is logged.

When the model carries metadata, a warning is also printed if the mileage lies outside
the range seen during training (the estimate is an extrapolation), or if the estimated
price is negative:

```sh
$ uv run ft_linear_regression predict --mileage 500000
Estimated price: -2224.88
22:07:16 WARN  predict  500000 km is outside the training range [22899, 240000] km, the estimate is an extrapolation
22:07:16 WARN  predict  negative price: the linear model is not meaningful at this mileage
```

### Evaluation

```sh
uv run ft_linear_regression evaluate [options]
```

| Option         | Description                       | Default     |
| -------------- | --------------------------------- | ----------- |
| `--data PATH`  | Dataset CSV to evaluate against   | from config |
| `--model PATH` | Model file to load                | from config |

Loads the saved model and prints its precision on the dataset (see
[Precision](#precision) for the meaning of each metric):

```sh
$ make evaluate
theta0 : 8499.599650
theta1 : -0.021449
cost   : 222822.62
R²     : 0.7330
RMSE   : 667.57
MAE    : 557.84
```

Without a model file, the untrained model (`0`, `0`) is evaluated and a warning is
logged.

### Graphical interface

```sh
uv run ft_linear_regression gui [--config PATH] [-v | -q] [--host HOST] [--port PORT] [--debug]
```

The dashboard is served by default on `http://127.0.0.1:8050`. It loads the saved
model on startup, so before any training both parameters are `0` and the regression
line lies flat on the x-axis:

![Dashboard before training](docs/screenshots/dashboard-untrained.png)

Pressing **Train** runs gradient descent with the chosen hyperparameters, saves the
result to the model file and refreshes every panel. Typing a mileage in the
**Predict** panel shows the estimated price and places it on the graph.

## Configuration

Default settings live in `config/default.yaml`:

```yaml
path:
  dataset_path: "data/data.csv"
  model_path: "data/model.json"

training:
  learning_rate: 0.1
  iterations: 10000
```

Command-line options always take precedence over the configuration file. If
`config/default.yaml` is missing and no `--config` is given, built-in defaults with the
same values are used; a `--config` path that does not exist is an error. Unknown
sections or keys are rejected, so a typo such as `learning_rat` is reported instead of
being silently ignored, and values are type-checked (`iterations: "abc"` or
`model_path: 42` are refused).

## Project structure

```
ft_linear_regression/
├── config/
│   └── default.yaml        # Default paths and hyperparameters
├── docs/
│   └── screenshots/        # Images used in this README
├── data/
│   ├── data.csv            # Training dataset (km, price)
│   └── model.json          # Trained parameters (generated)
├── src/ft_linear_regression/
│   ├── __main__.py         # CLI entry point, argument parsing and error reporting
│   ├── config.py           # YAML configuration loading and validation
│   ├── log.py              # Colored log formatter and logging setup
│   ├── dataset.py          # CSV dataset loading and validation (numpy arrays)
│   ├── model.py            # Hypothesis, metadata, model save and load
│   ├── metrics.py          # Cost function and precision metrics (R², RMSE, MAE)
│   ├── train.py            # Gradient descent and train subcommand
│   ├── predict.py          # predict subcommand
│   ├── evaluate.py         # evaluate subcommand (precision metrics)
│   └── gui.py              # Dash web dashboard (gui subcommand)
├── Makefile
└── pyproject.toml
```

## Bonus features

All bonus items from the subject are covered by the graphical interface, and the
precision is also available from the command line with `make evaluate`:

### Data distribution and regression line

The dataset is plotted as a scatter of price against mileage. The fitted line
`theta0 + theta1 * km` is drawn on the same graph, along with the current prediction.

![Regression line over the dataset](docs/screenshots/regression.png)

### Precision

The model is evaluated on the dataset with three metrics, printed by the `evaluate`
subcommand and displayed in the dashboard next to the current parameters:

- **R²** (coefficient of determination): share of the price variance explained by the model.
- **RMSE** (root mean squared error): typical prediction error, in price units.
- **MAE** (mean absolute error): average absolute prediction error, in price units.

![Parameters and precision metrics](docs/screenshots/metrics.png)

### Additional features

The cost `J(theta)` is recorded at every iteration and plotted on a logarithmic scale,
which makes convergence easy to check. With the default settings the cost stabilizes
after about 1000 iterations.

![Cost per iteration](docs/screenshots/cost.png)

If the learning rate is too high, gradient descent diverges and the parameters
overflow. The interface detects it, keeps the previous model and reports the error
instead of saving invalid values.

<img src="docs/screenshots/diverged.png" alt="Divergence detection" width="340">

## Results

With the default configuration (learning rate `0.1`, `10000` iterations) on the
provided dataset of 24 samples:

| Metric   | Value       |
| -------- | ----------- |
| `theta0` | 8499.60     |
| `theta1` | -0.021449   |
| R²       | 0.7330      |
| RMSE     | 667.57      |
| MAE      | 557.84      |

The model explains about 73% of the price variance. As expected, the price decreases
with mileage, by roughly 21 units for every 1000 km.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
