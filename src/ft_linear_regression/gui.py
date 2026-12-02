import argparse
import logging

import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, no_update

from .config import load_config
from .dataset import Array, load_dataset
from .metrics import compute_metrics
from .model import Model
from .train import fit, validate_hyperparameters

logger = logging.getLogger(__name__)

ACCENT = "#2563eb"
MUTED = "#6b7280"

CARD = {
    "background": "white",
    "border": "1px solid #e5e7eb",
    "borderRadius": "8px",
    "padding": "16px",
}
LABEL = {"fontSize": "12px", "color": MUTED, "marginBottom": "4px", "display": "block"}
INPUT = {"width": "100%", "padding": "6px 8px", "boxSizing": "border-box"}


def model_to_store(model: Model, history: list[float] | None = None) -> dict:
    """Serialize a model and its cost history for the dcc.Store component."""
    return {"theta0": model.theta0, "theta1": model.theta1, "history": history or []}


def stat(label: str, value: str) -> html.Div:
    """Render a labelled value for the stats bar."""
    return html.Div(
        [html.Span(label, style=LABEL), html.Div(value, style={"fontSize": "18px", "fontWeight": 600})],
        style={"flex": 1},
    )


def build_layout(config, model: Model) -> html.Div:
    """Build the dashboard layout: training and prediction sidebar, stats and graphs."""
    sidebar = html.Div(
        [
            html.Div(
                [
                    html.H3("Training", style={"marginTop": 0}),
                    html.Label("Learning rate", style=LABEL),
                    dcc.Input(id="lr", type="number", value=config.training.learning_rate,
                              min=0, step="any", style=INPUT),
                    html.Label("Iterations", style={**LABEL, "marginTop": "10px"}),
                    dcc.Input(id="iterations", type="number", value=config.training.iterations,
                              min=1, max=100_000, step=1, style=INPUT),
                    html.Button("Train", id="train-btn", n_clicks=0,
                                style={"marginTop": "12px", "width": "100%", "padding": "8px",
                                       "background": ACCENT, "color": "white", "border": "none",
                                       "borderRadius": "6px", "cursor": "pointer"}),
                    html.Div(id="train-msg", style={"marginTop": "8px", "fontSize": "13px"}),
                ],
                style=CARD,
            ),
            html.Div(
                [
                    html.H3("Predict", style={"marginTop": 0}),
                    html.Label("Mileage (km)", style=LABEL),
                    dcc.Input(id="mileage", type="number", min=0, debounce=False,
                              placeholder="e.g. 100000", style=INPUT),
                    html.Div(id="prediction", style={"marginTop": "10px", "fontSize": "22px",
                                                     "fontWeight": 600}),
                ],
                style={**CARD, "marginTop": "16px"},
            ),
        ],
        style={"width": "260px", "flexShrink": 0},
    )

    main = html.Div(
        [
            html.Div(id="stats", style={**CARD, "display": "flex", "gap": "16px"}),
            html.Div(dcc.Graph(id="fit-graph"), style={**CARD, "marginTop": "16px"}),
            html.Div(dcc.Graph(id="cost-graph"), style={**CARD, "marginTop": "16px"}),
        ],
        style={"flex": 1, "minWidth": 0},
    )

    return html.Div(
        [
            dcc.Store(id="model-store", data=model_to_store(model)),
            html.H2("ft_linear_regression", style={"margin": "0 0 16px"}),
            html.Div([sidebar, main], style={"display": "flex", "gap": "16px"}),
        ],
        style={"fontFamily": "system-ui, sans-serif", "background": "#f9fafb",
               "minHeight": "100vh", "padding": "24px", "boxSizing": "border-box"},
    )


def fit_figure(model: Model, mileages: Array, prices: Array, mileage: float | None) -> go.Figure:
    """Plot the dataset, the regression line and, if given, the predicted point for mileage."""
    fig = go.Figure()
    fig.add_scatter(x=mileages, y=prices, mode="markers", name="dataset",
                    marker={"color": MUTED, "size": 8})
    x_max = max(float(mileages.max()), mileage or 0.0) * 1.05
    fig.add_scatter(x=[0, x_max], y=[model.estimate_price(0), model.estimate_price(x_max)],
                    mode="lines", name="θ0 + θ1·km", line={"color": ACCENT, "width": 2})
    if mileage is not None:
        fig.add_scatter(x=[mileage], y=[model.estimate_price(mileage)], mode="markers",
                        name="prediction", marker={"color": "#dc2626", "size": 12, "symbol": "x"})
    fig.update_layout(title="Price vs mileage", xaxis_title="mileage (km)",
                      yaxis_title="price", template="plotly_white", height=380,
                      margin={"l": 50, "r": 20, "t": 50, "b": 40})
    return fig


def cost_figure(history: list[float]) -> go.Figure:
    """Plot the cost J(theta) per gradient descent iteration on a log scale."""
    fig = go.Figure()
    if history:
        fig.add_scatter(y=history, mode="lines", line={"color": ACCENT})
        title = f"Cost J(θ) per iteration — final {history[-1]:,.0f}"
    else:
        title = "Cost J(θ) per iteration — press Train to see convergence"
    fig.update_layout(title=title, xaxis_title="iteration", yaxis_title="J(θ)",
                      yaxis_type="log", template="plotly_white", height=300,
                      margin={"l": 50, "r": 20, "t": 50, "b": 40})
    return fig


def create_app(config) -> Dash:
    """Create the Dash app with its layout and callbacks, bound to the configured dataset and model."""
    dataset_path = config.path.dataset_path
    mileages, prices = load_dataset(dataset_path)
    model_path = config.path.model_path

    logger.info("loaded %d samples from %s", len(mileages), dataset_path)

    app = Dash(__name__, title="ft_linear_regression")
    app.layout = build_layout(config, Model.load(model_path))

    @app.callback(
        Output("model-store", "data"),
        Output("train-msg", "children"),
        Input("train-btn", "n_clicks"),
        State("lr", "value"),
        State("iterations", "value"),
        prevent_initial_call=True,
    )
    def on_train(_, lr, iterations):
        # Dash number inputs may hand back 100.0 for an integer field.
        """Train a model with the submitted hyperparameters, save it and update the store."""
        if isinstance(iterations, float) and iterations.is_integer():
            iterations = int(iterations)
        history: list[float] = []
        try:
            validate_hyperparameters(lr, iterations)
            model = fit(mileages, prices, lr, iterations, dataset_path, history)
            model.save(model_path)
            logger.info("trained (lr=%g, iterations=%d), model saved to %s", lr, iterations, model_path)
        except (OSError, ValueError) as error:
            logger.error("training failed: %s", error)
            return no_update, html.Span(str(error), style={"color": "#dc2626"})
        return model_to_store(model, history), html.Span(f"Saved to {model_path}", style={"color": MUTED})

    @app.callback(
        Output("fit-graph", "figure"),
        Output("cost-graph", "figure"),
        Output("stats", "children"),
        Output("prediction", "children"),
        Input("model-store", "data"),
        Input("mileage", "value"),
    )
    def render(store, mileage):
        """Refresh the graphs, stats and prediction from the stored model and entered mileage."""
        model = Model(store["theta0"], store["theta1"])
        metrics = compute_metrics(model, mileages, prices)
        stats = [
            stat("θ0", f"{model.theta0:,.2f}"),
            stat("θ1", f"{model.theta1:.6f}"),
            stat("R²", f"{metrics.r2:.4f}"),
            stat("RMSE", f"{metrics.rmse:,.0f}"),
            stat("MAE", f"{metrics.mae:,.0f}"),
        ]
        if mileage is not None and mileage < 0:
            mileage = None
        prediction = f"{model.estimate_price(mileage):,.2f}" if mileage is not None else "—"
        return (fit_figure(model, mileages, prices, mileage), cost_figure(store["history"]),
                stats, prediction)

    return app


def run_gui(args: argparse.Namespace) -> None:
    """Run the gui subcommand: start the dashboard web server."""
    config = load_config(args.config)
    app = create_app(config)
    logger.info("dashboard on http://%s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug)
