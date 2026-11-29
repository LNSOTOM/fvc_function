"""Dash application for inspecting how the U-Net derives individual map pixels."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from dash import Dash, Input, Output, State, dcc, html

MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from visualization.pixel_explainer import (
    ablate_activation_channel,
    explain_pixel,
    list_visualizable_layers,
    load_model,
    load_raster_patch,
    semantic_logits,
)


COLORSCALE = [
    [0.0, "#313695"],
    [0.25, "#74add1"],
    [0.5, "#ffffbf"],
    [0.75, "#f46d43"],
    [1.0, "#a50026"],
]


def _heatmap(
    values: np.ndarray,
    title: str,
    colorscale="Viridis",
    selected_pixel: tuple[int, int] | None = None,
) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=np.asarray(values),
            colorscale=colorscale,
            colorbar={"title": "value"},
            hovertemplate="x=%{x}<br>y=%{y}<br>value=%{z:.5g}<extra></extra>",
        )
    )
    if selected_pixel is not None:
        y, x = selected_pixel
        figure.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers",
                marker={"symbol": "x", "size": 13, "color": "white", "line": {"width": 2}},
                name="selected pixel",
                hoverinfo="skip",
            )
        )
    figure.update_layout(
        title=title,
        height=430,
        margin={"l": 45, "r": 20, "t": 55, "b": 40},
        yaxis={"autorange": "reversed", "scaleanchor": "x"},
        uirevision=title,
    )
    return figure


def _bar(values: np.ndarray, title: str, x_title: str) -> go.Figure:
    values = np.asarray(values)
    figure = go.Figure(go.Bar(x=np.arange(values.size), y=values))
    figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="normalised |activation x gradient|",
        height=350,
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
    )
    return figure


def _selected_coordinates(click_data, default_y: int, default_x: int) -> tuple[int, int]:
    if not click_data or not click_data.get("points"):
        return default_y, default_x
    point = click_data["points"][0]
    return int(round(point["y"])), int(round(point["x"]))


def create_app(
    model: torch.nn.Module,
    model_input: torch.Tensor,
    class_names: list[str],
    raster_name: str,
    input_kind: str = "bands",
) -> Dash:
    """Create a configured Dash app without starting its server."""
    if input_kind not in {"bands", "pca"}:
        raise ValueError("input_kind must be 'bands' or 'pca'.")
    with torch.no_grad():
        initial_logits = semantic_logits(model(model_input))
        initial_prediction = initial_logits.argmax(dim=1)[0].cpu().numpy()

    height, width = initial_prediction.shape
    default_y, default_x = height // 2, width // 2
    layers = list_visualizable_layers(model)
    if not layers:
        raise ValueError("No visualizable 4-D leaf layers were found in the model.")
    default_layer = layers[-2] if len(layers) > 1 else layers[0]
    class_options = [
        {"label": f"{index}: {name}", "value": index}
        for index, name in enumerate(class_names)
    ]

    app = Dash(__name__)
    app.title = "FVC U-Net Pixel Explainer"
    app.layout = html.Div(
        [
            html.H1("FVC U-Net Pixel Explainer"),
            html.P(
                [
                    "Click a pixel in the prediction map. The app backpropagates that class logit ",
                    "to the raster bands and selected layer. Attribution uses ",
                    html.Code("|activation x gradient|"),
                    "; ablation is a separate causal intervention.",
                ],
                className="intro",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Output class"),
                            dcc.Dropdown(
                                id="class-index",
                                options=class_options,
                                value=0,
                                clearable=False,
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Layer"),
                            dcc.Dropdown(
                                id="layer-name",
                                options=[{"label": name, "value": name} for name in layers],
                                value=default_layer,
                                clearable=False,
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Activation channel to ablate"),
                            dcc.Dropdown(id="channel-index", options=[], value=None, clearable=False),
                        ]
                    ),
                    html.Button("Ablate selected channel", id="ablate-button", n_clicks=0),
                ],
                className="controls",
            ),
            html.Div(id="pixel-summary", className="summary"),
            html.Div(
                [
                    dcc.Graph(
                        id="prediction-map",
                        figure=_heatmap(
                            initial_prediction,
                            f"Predicted class map — {raster_name} (click a pixel)",
                            colorscale="Turbo",
                            selected_pixel=(default_y, default_x),
                        ),
                    ),
                    dcc.Graph(id="probability-map"),
                ],
                className="grid",
            ),
            html.Div(
                [
                    dcc.Graph(id="input-attribution"),
                    dcc.Graph(id="layer-attribution"),
                ],
                className="grid",
            ),
            html.Div(
                [
                    dcc.Graph(id="band-attribution"),
                    dcc.Graph(id="channel-attribution"),
                ],
                className="grid",
            ),
            html.Div(id="ablation-summary", className="summary"),
            dcc.Graph(id="ablation-map"),
        ],
        className="page",
    )

    @app.callback(
        Output("prediction-map", "figure"),
        Output("probability-map", "figure"),
        Output("input-attribution", "figure"),
        Output("layer-attribution", "figure"),
        Output("band-attribution", "figure"),
        Output("channel-attribution", "figure"),
        Output("channel-index", "options"),
        Output("channel-index", "value"),
        Output("pixel-summary", "children"),
        Input("prediction-map", "clickData"),
        Input("class-index", "value"),
        Input("layer-name", "value"),
        State("channel-index", "value"),
    )
    def update_explanation(click_data, class_index, layer_name, current_channel):
        y, x = _selected_coordinates(click_data, default_y, default_x)
        result = explain_pixel(
            model,
            model_input,
            class_index=int(class_index),
            y=y,
            x=x,
            layer_names=[layer_name],
        )
        channel_values = result.channel_attributions[layer_name]
        options = [
            {"label": f"Channel {index} ({value:.2%})", "value": index}
            for index, value in enumerate(channel_values)
        ]
        channel = (
            int(current_channel)
            if current_channel is not None and 0 <= int(current_channel) < len(options)
            else int(np.argmax(channel_values))
        )
        predicted_class = int(result.prediction[y, x])
        predicted_name = class_names[predicted_class]
        selected_name = class_names[int(class_index)]
        summary = (
            f"Pixel (y={y}, x={x}) predicts {predicted_class}: {predicted_name}. "
            f"P({selected_name})={result.probabilities[int(class_index), y, x]:.4f}; "
            f"logit={result.logits[int(class_index), y, x]:.4f}."
        )
        return (
            _heatmap(
                result.prediction,
                f"Predicted class map — {raster_name} (click a pixel)",
                colorscale="Turbo",
                selected_pixel=(y, x),
            ),
            _heatmap(
                result.probabilities[int(class_index)],
                f"P({selected_name})",
                selected_pixel=(y, x),
            ),
            _heatmap(
                result.input_attribution,
                f"Input spatial attribution to {selected_name} at ({y}, {x})",
                colorscale="Magma",
                selected_pixel=(y, x),
            ),
            _heatmap(
                result.activation_attributions[layer_name],
                f"Layer attribution: {layer_name}",
                colorscale="Magma",
            ),
            _bar(
                result.band_attribution,
                "Input PCA-component attribution" if input_kind == "pca" else "Input spectral-band attribution",
                "component index (0 = PC1)" if input_kind == "pca" else "input band",
            ),
            _bar(channel_values, f"Channel attribution: {layer_name}", "activation channel"),
            options,
            channel,
            summary,
        )

    @app.callback(
        Output("ablation-map", "figure"),
        Output("ablation-summary", "children"),
        Input("ablate-button", "n_clicks"),
        State("prediction-map", "clickData"),
        State("class-index", "value"),
        State("layer-name", "value"),
        State("channel-index", "value"),
        prevent_initial_call=True,
    )
    def run_ablation(_n_clicks, click_data, class_index, layer_name, channel_index):
        if channel_index is None:
            return go.Figure(), "Choose an activation channel first."
        y, x = _selected_coordinates(click_data, default_y, default_x)
        baseline, ablated = ablate_activation_channel(
            model,
            model_input,
            layer_name=layer_name,
            channel_index=int(channel_index),
        )
        baseline_probability = torch.softmax(baseline, dim=1)[0, int(class_index)]
        ablated_probability = torch.softmax(ablated, dim=1)[0, int(class_index)]
        difference = (ablated_probability - baseline_probability).cpu().numpy()
        delta = float(difference[y, x])
        summary = (
            f"Zeroing {layer_name} channel {channel_index} changed the selected class "
            f"probability at (y={y}, x={x}) by {delta:+.6f}. "
            "The map shows ablated minus baseline probability."
        )
        return (
            _heatmap(
                difference,
                "Causal ablation effect (ablated probability - baseline probability)",
                colorscale=COLORSCALE,
                selected_pixel=(y, x),
            ),
            summary,
        )

    app.index_string = """
    <!DOCTYPE html>
    <html>
      <head>
        {%metas%}<title>{%title%}</title>{%favicon%}{%css%}
        <style>
          body { margin: 0; background: #f3f6f8; color: #17212b;
                 font-family: Inter, system-ui, sans-serif; }
          .page { max-width: 1500px; margin: auto; padding: 24px; }
          .intro, .summary { background: white; padding: 14px 18px; border-radius: 10px;
                             box-shadow: 0 2px 10px #00000012; }
          .controls { display: grid; grid-template-columns: 1fr 2fr 1.2fr auto; gap: 12px;
                      align-items: end; margin: 18px 0; }
          .controls button { height: 38px; border: 0; border-radius: 7px; color: white;
                             background: #176b87; padding: 0 16px; cursor: pointer; }
          .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
          @media (max-width: 900px) {
            .controls, .grid { grid-template-columns: 1fr; }
          }
        </style>
      </head>
      <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
    </html>
    """
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactively explain individual pixels in an FVC U-Net output map."
    )
    parser.add_argument("--checkpoint", required=True, help="Trained .pth or Lightning checkpoint.")
    parser.add_argument("--raster", required=True, help="Predictor GeoTIFF or ENVI raster.")
    parser.add_argument("--sensor-profile", default=os.getenv("SENSOR_PROFILE", "mica_aug"))
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--input-kind", choices=["bands", "pca"], default="bands")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.environ["SENSOR_PROFILE"] = args.sensor_profile

    import config_param

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device=device)
    model_input, _profile = load_raster_patch(args.raster, args.patch_size, device=device)
    class_names = list(config_param.CLASS_NAMES)
    app = create_app(model, model_input, class_names, Path(args.raster).name, args.input_kind)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
