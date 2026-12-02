import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, dash_table, ctx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SL1_PATH = os.path.join(BASE_DIR, "df_sl1l2_cache.parquet")
MPR_PATH = os.path.join(BASE_DIR, "df_mpr_cache.parquet")

df = pd.read_parquet(SL1_PATH)
df_mpr = pd.read_parquet(MPR_PATH) if os.path.exists(MPR_PATH) else None

if df_mpr is not None and len(df_mpr) > 0:
    if "LEAD_HR" not in df_mpr.columns and "FCST_LEAD" in df_mpr.columns:
        df_mpr["LEAD_HR"] = df_mpr["FCST_LEAD"].astype(int) // 10000
    if "CYCLE_HR" not in df_mpr.columns and "FCST_INIT_BEG" in df_mpr.columns:
        init_dt_mpr = pd.to_datetime(df_mpr["FCST_INIT_BEG"], format="%Y%m%d_%H%M%S", errors="coerce")
        df_mpr["CYCLE_HR"] = init_dt_mpr.dt.hour.apply(lambda h: f"{int(h):02d}Z" if pd.notna(h) else "UNK")

if "VALID_DT" not in df.columns and "FCST_VALID_BEG" in df.columns:
    df["VALID_DT"] = pd.to_datetime(df["FCST_VALID_BEG"], format="%Y%m%d_%H%M%S", errors="coerce")
if "INIT_DT" not in df.columns:
    if "FCST_INIT_BEG" in df.columns:
        df["INIT_DT"] = pd.to_datetime(df["FCST_INIT_BEG"], format="%Y%m%d_%H%M%S", errors="coerce")
    else:
        df["INIT_DT"] = df["VALID_DT"] - pd.to_timedelta(df["LEAD_HR"], unit="h")
if "LEAD_HR" not in df.columns and "FCST_LEAD" in df.columns:
    df["LEAD_HR"] = df["FCST_LEAD"].astype(int) // 10000

df["LEAD_HR"] = df["LEAD_HR"].astype(int)
df["VALID_HR"] = df["VALID_DT"].dt.hour
df["VALID_DAY"] = df["VALID_DT"].dt.floor("D")
df["CYCLE_HR"] = df["INIT_DT"].dt.hour.apply(lambda h: f"{int(h):02d}Z" if pd.notna(h) else "UNK")

if "ME" not in df.columns:
    df["ME"] = df["FBAR"] - df["OBAR"]
if "RMSE" not in df.columns and "MSE" in df.columns:
    df["RMSE"] = np.sqrt(df["MSE"].clip(lower=0))

BUOY_COORDS = {
    "45001": (48.06, -87.79, "Superior"), "45004": (47.58, -86.59, "Superior"),
    "45006": (47.34, -89.79, "Superior"), "45023": (47.27, -88.61, "Superior"),
    "45025": (46.97, -88.40, "Superior"), "45027": (46.86, -91.93, "Superior"),
    "45028": (46.81, -91.83, "Superior"), "45136": (48.54, -86.95, "Superior"),
    "45175": (47.00, -90.40, "Superior"), "45176": (47.55, -89.15, "Superior"),
    "45002": (45.34, -86.41, "Michigan"), "45007": (42.67, -87.03, "Michigan"),
    "45010": (43.00, -87.85, "Michigan"), "45013": (43.10, -87.85, "Michigan"),
    "45014": (44.80, -87.76, "Michigan"), "45020": (44.03, -87.05, "Michigan"),
    "45022": (45.40, -85.09, "Michigan"), "45024": (43.98, -86.56, "Michigan"),
    "45026": (41.98, -86.62, "Michigan"), "45029": (42.90, -86.27, "Michigan"),
    "45161": (43.18, -86.36, "Michigan"), "45168": (42.40, -86.33, "Michigan"),
    "45170": (41.76, -86.97, "Michigan"), "45174": (45.08, -87.35, "Michigan"),
    "45186": (44.68, -86.27, "Michigan"), "45187": (45.80, -85.08, "Michigan"),
    "45003": (45.35, -82.84, "Huron"),    "45008": (44.28, -82.42, "Huron"),
    "45137": (45.55, -81.02, "Huron"),    "45143": (44.94, -80.63, "Huron"),
    "45149": (43.54, -82.08, "Huron"),    "45154": (46.05, -82.64, "Huron"),
    "45162": (44.82, -81.33, "Huron"),    "45163": (43.99, -83.59, "Huron"),
    "45147": (42.43, -82.68, "St. Clair"),"45005": (41.68, -82.40, "Erie"),
    "45132": (42.46, -81.22, "Erie"),     "45142": (42.74, -79.29, "Erie"),
    "45164": (41.73, -81.69, "Erie"),     "45165": (41.70, -83.26, "Erie"),
    "45167": (42.18, -80.14, "Erie"),     "45169": (41.62, -81.82, "Erie"),
    "45172": (41.52, -82.71, "Erie"),     "45173": (41.51, -82.87, "Erie"),
    "45012": (43.62, -77.40, "Ontario"),  "45135": (43.78, -76.87, "Ontario"),
    "45139": (43.25, -79.53, "Ontario"),  "45151": (43.50, -79.35, "Ontario"),
    "45159": (43.77, -78.98, "Ontario"),
}

LAKE_CENTERS = {
    "Superior": (47.65, -87.80), "Michigan": (43.95, -86.85),
    "Huron": (44.80, -82.40), "Erie": (42.15, -81.20),
    "Ontario": (43.62, -77.90), "St. Clair": (42.45, -82.67),
}

def extract_buoy_id(mask_str):
    m = re.search(r"(45\d{3})", str(mask_str))
    return m.group(1) if m else None

def get_station_lake(mask_str):
    s = str(mask_str)
    b_id = extract_buoy_id(s)
    if b_id and b_id in BUOY_COORDS:
        return BUOY_COORDS[b_id][2]
    for lk in LAKE_CENTERS:
        if lk.lower() in s.lower():
            return lk
    return "Basin" if "greatlakes" in s.lower() else "Other"

df["LAKE"] = df["VX_MASK"].apply(get_station_lake)
stations = sorted(df["VX_MASK"].unique())
lakes_list = [lk for lk in ["Superior", "Michigan", "Huron", "Erie", "Ontario", "St. Clair"] if lk in df["LAKE"].unique()]
variables = sorted(df["FCST_VAR"].unique())
default_var = "HTSGW" if "HTSGW" in variables else variables[0]
default_station = "GreatLakes" if "GreatLakes" in stations else stations[0]
metrics = [m for m in ["ME", "RMSE", "SI"] if m in df.columns]

avail_cycles = sorted([c for c in df["CYCLE_HR"].unique() if c != "UNK"])
cycle_options = [{"label": c, "value": c} for c in avail_cycles]

TARGET_LEADS_24H = [0, 24, 48, 72, 96, 120, 144]
lead_24h_options = [{"label": "All Leads (Mean)", "value": -1}] + [
    {"label": f"f{int(h):03d} ({int(h)}h)", "value": int(h)} for h in TARGET_LEADS_24H
]

app = Dash(__name__, title="GLWU Wave Verification")
server = app.server  # WSGI entry point for Render / Gunicorn / Posit Connect

app.layout = html.Div(
    style={"fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif", "backgroundColor": "#f1f5f9", "padding": "12px"},
    children=[
        html.Div(
            style={"backgroundColor": "#0f2942", "color": "white", "padding": "12px 16px", "borderRadius": "8px", "marginBottom": "10px",
                   "display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "12px"},
            children=[
                html.H3("GLWU Wave Model Verification Dashboard", style={"margin": 0, "fontSize": "17px", "whiteSpace": "nowrap"}),
                html.Div(
                    style={"display": "flex", "gap": "14px", "alignItems": "center", "flexWrap": "wrap"},
                    children=[
                        html.Div(
                            style={"backgroundColor": "#1e3a5f", "padding": "6px 10px", "borderRadius": "6px", "border": "1px solid #38bdf8", "whiteSpace": "nowrap"},
                            children=[
                                dcc.RadioItems(
                                    id="view-mode-radio",
                                    options=[{"label": " Buoy-by-Buoy", "value": "buoy"}, {"label": " Lake-by-Lake", "value": "lake"}],
                                    value="buoy", inline=True,
                                    inputStyle={"marginRight": "4px", "marginLeft": "8px", "cursor": "pointer"},
                                    labelStyle={"fontSize": "12px", "fontWeight": "bold", "cursor": "pointer", "marginRight": "6px"}
                                )
                            ]
                        ),
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px"}, children=[
                            html.Span(id="target-label", children="Station / Buoy:", style={"fontSize": "12px", "whiteSpace": "nowrap"}),
                            dcc.Dropdown(id="target-dd", options=stations, value=default_station, clearable=False, style={"width": "185px", "color": "#0f172a"}),
                        ]),
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px"}, children=[
                            html.Span("Cycles:", style={"fontSize": "12px", "whiteSpace": "nowrap"}),
                            dcc.Dropdown(id="cycle-dd", options=cycle_options, value=avail_cycles, multi=True, placeholder="Select cycles...", style={"minWidth": "240px", "color": "#0f172a"}),
                        ]),
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px"}, children=[
                            html.Span("Variable:", style={"fontSize": "12px", "whiteSpace": "nowrap"}),
                            dcc.Dropdown(id="var-dd", options=variables, value=default_var, clearable=False, searchable=False, style={"width": "115px", "color": "#0f172a"}),
                        ]),
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px"}, children=[
                            html.Span("Metric:", style={"fontSize": "12px", "whiteSpace": "nowrap"}),
                            dcc.Dropdown(id="metric-dd", options=metrics, value=metrics[0], clearable=False, searchable=False, style={"width": "100px", "color": "#0f172a"}),
                        ]),
                    ],
                ),
            ],
        ),
        dcc.Tabs(
            id="main-tabs", value="tab-overview", style={"fontSize": "13px", "fontWeight": "600"},
            children=[
                dcc.Tab(label="1. Map & Daily Time Series", value="tab-overview", children=[
                    html.Div(style={"display": "grid", "gridTemplateColumns": "1.02fr 1fr", "gap": "12px", "marginTop": "10px"}, children=[
                        html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="buoy-map", style={"height": "680px"})]),
                        html.Div(style={"display": "flex", "flexDirection": "column", "gap": "12px"}, children=[
                            html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="lead-plot", style={"height": "295px"})]),
                            html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[
                                html.Div(style={"display": "flex", "justifyContent": "flex-end", "alignItems": "center", "gap": "8px", "marginBottom": "6px"}, children=[
                                    html.Span("Time-Series Forecast Lead (24h):", style={"fontSize": "12px", "fontWeight": "bold", "color": "#334155"}),
                                    dcc.Dropdown(id="ts-lead-dd", options=lead_24h_options, value=-1, clearable=False, searchable=False, style={"width": "195px", "fontSize": "12px"}),
                                ]),
                                dcc.Graph(id="ts-plot", style={"height": "325px"})
                            ]),
                        ]),
                    ])
                ]),
                dcc.Tab(label="2. Taylor Diagram & Conditional Calibration", value="tab-calib", children=[
                    html.Div(style={"backgroundColor": "white", "padding": "12px", "borderRadius": "8px", "marginTop": "10px"}, children=[
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px", "marginBottom": "10px"}, children=[
                            html.Span("Forecast Lead Hour (24h):", style={"fontWeight": "bold", "fontSize": "13px", "color": "#0f2942"}),
                            dcc.Dropdown(id="calib-lead-dd", options=lead_24h_options, value=-1, clearable=False, searchable=False, style={"width": "205px", "fontSize": "13px"}),
                        ]),
                        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1.15fr", "gap": "12px"}, children=[
                            dcc.Graph(id="taylor-plot", style={"height": "600px"}),
                            dcc.Graph(id="calib-plot", style={"height": "600px"}),
                        ]),
                    ])
                ]),
                dcc.Tab(label="3. Storm Convergence & Diurnal Matrix", value="tab-diag", children=[
                    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "marginTop": "10px"}, children=[
                        html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="doodle-plot", style={"height": "600px"})]),
                        html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="diurnal-plot", style={"height": "600px"})]),
                    ])
                ]),
                dcc.Tab(label="4. Sub-3ft Wave Analysis (< 3 ft)", value="tab-sub3ft", children=[
                    html.Div(style={"backgroundColor": "white", "padding": "12px", "borderRadius": "8px", "marginTop": "10px"}, children=[
                        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px", "marginBottom": "10px"}, children=[
                            html.Span("Forecast Lead Hour (24h):", style={"fontWeight": "bold", "fontSize": "13px", "color": "#0f2942"}),
                            dcc.Dropdown(id="sub3ft-lead-dd", options=lead_24h_options, value=-1, clearable=False, searchable=False, style={"width": "205px", "fontSize": "13px"}),
                        ]),
                        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1.15fr", "gap": "12px"}, children=[
                            dcc.Graph(id="sub3ft-box-plot", style={"height": "590px"}),
                            dcc.Graph(id="sub3ft-curve-plot", style={"height": "590px"}),
                        ]),
                    ])
                ]),
                dcc.Tab(label="5. Wind-Wave Analysis", value="tab-windwave", children=[
                    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "marginTop": "10px"}, children=[
                        html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="windwave-scatter-plot", style={"height": "600px"})]),
                        html.Div(style={"backgroundColor": "white", "padding": "10px", "borderRadius": "8px"}, children=[dcc.Graph(id="windwave-regime-plot", style={"height": "600px"})]),
                    ])
                ]),
                dcc.Tab(label="6. Verification Scorecard", value="tab-scorecard", children=[
                    html.Div(style={"backgroundColor": "white", "padding": "16px", "borderRadius": "8px", "marginTop": "10px"}, children=[
                        html.Div(id="scorecard-header", style={"fontWeight": "bold", "fontSize": "15px", "marginBottom": "10px", "color": "#0f2942"}),
                        html.Div(id="scorecard-container"),
                    ])
                ]),
            ],
        ),
    ],
)

@app.callback(Output("target-label", "children"), Output("target-dd", "options"), Output("target-dd", "value"), Input("view-mode-radio", "value"), Input("buoy-map", "clickData"))
def sync_mode_and_map_click(view_mode, click_data):
    if view_mode == "lake":
        lbl, opts = "Select Lake:", [{"label": f"Lake {lk}", "value": lk} for lk in lakes_list]
        default_val = lakes_list[0] if lakes_list else "Superior"
    else:
        lbl, opts = "Station / Buoy:", [{"label": f"{s} ({get_station_lake(s)})" if get_station_lake(s) != "Basin" else f"{s} (Basin)", "value": s} for s in stations]
        default_val = default_station
    if ctx.triggered_id == "buoy-map" and click_data and "points" in click_data and click_data["points"]:
        cdata = click_data["points"][0].get("customdata")
        clicked_id = cdata[0] if isinstance(cdata, (list, tuple)) else cdata
        if clicked_id in [o["value"] for o in opts]:
            return lbl, opts, clicked_id
    return lbl, opts, default_val

@app.callback(
    Output("buoy-map", "figure"), Output("lead-plot", "figure"), Output("ts-plot", "figure"),
    Output("taylor-plot", "figure"), Output("calib-plot", "figure"), Output("doodle-plot", "figure"),
    Output("diurnal-plot", "figure"), Output("sub3ft-box-plot", "figure"), Output("sub3ft-curve-plot", "figure"),
    Output("windwave-scatter-plot", "figure"), Output("windwave-regime-plot", "figure"),
    Output("scorecard-header", "children"), Output("scorecard-container", "children"),
    Input("view-mode-radio", "value"), Input("target-dd", "value"), Input("cycle-dd", "value"),
    Input("var-dd", "value"), Input("metric-dd", "value"), Input("ts-lead-dd", "value"),
    Input("calib-lead-dd", "value"), Input("sub3ft-lead-dd", "value"),
)
def update_dashboard(view_mode, target_val, selected_cycles, var, metric, ts_lead, calib_lead, sub3_lead):
    active_cycles = selected_cycles if (selected_cycles and len(selected_cycles) > 0) else avail_cycles
    cycle_label = ", ".join(active_cycles)
    df_vc = df[(df["FCST_VAR"] == var) & (df["CYCLE_HR"].isin(active_cycles))].copy()
    empty = go.Figure().update_layout(title=f"No data for {target_val} / {var}")

    map_rows = []
    if view_mode == "lake":
        for lk_name in lakes_list:
            if lk_name in LAKE_CENTERS:
                lat, lon = LAKE_CENTERS[lk_name]
                s_df = df_vc[df_vc["LAKE"] == lk_name]
                if len(s_df) > 0 and s_df["TOTAL"].sum() > 0:
                    val = np.average(s_df[metric], weights=s_df["TOTAL"])
                    map_rows.append({"ID": lk_name, "Label": f"Lake {lk_name} ({s_df['VX_MASK'].nunique()} buoys)", "Lat": lat, "Lon": lon, metric: val, "Selected": "Selected" if lk_name == target_val else "Other"})
        marker_sizes = [32 if r["Selected"] == "Selected" else 24 for r in map_rows]
        map_title, display_name = f"Lake-by-Lake Mode — Click Lake ({var} {metric} | Active: Lake {target_val})", f"Lake {target_val}"
        sub = df_vc[df_vc["LAKE"] == target_val].copy()
    else:
        for mask_name in stations:
            b_id = extract_buoy_id(mask_name)
            if b_id and b_id in BUOY_COORDS:
                lat, lon, lake = BUOY_COORDS[b_id]
                s_df = df_vc[df_vc["VX_MASK"] == mask_name]
                if len(s_df) > 0 and s_df["TOTAL"].sum() > 0:
                    val = np.average(s_df[metric], weights=s_df["TOTAL"])
                    map_rows.append({"ID": mask_name, "Label": f"{mask_name} (Lake {lake})", "Lat": lat, "Lon": lon, metric: val, "Selected": "Selected" if mask_name == target_val else "Other"})
        marker_sizes = [20 if r["Selected"] == "Selected" else 13 for r in map_rows]
        map_title, display_name = f"Buoy-by-Buoy Mode — Click Buoy ({var} {metric} | Active: {target_val})", target_val
        sub = df_vc[df_vc["VX_MASK"] == target_val].copy()

    map_df = pd.DataFrame(map_rows)
    if len(map_df) > 0:
        fig_map = px.scatter_geo(map_df, lat="Lat", lon="Lon", color=metric, hover_name="Label", hover_data={metric: ":.3f", "Lat": False, "Lon": False, "Selected": False, "ID": False}, custom_data=["ID"], color_continuous_scale="RdBu_r" if metric == "ME" else "Viridis", title=map_title)
        fig_map.update_traces(marker=dict(size=marker_sizes, line=dict(width=[3.5 if s == "Selected" else 1.3 for s in map_df["Selected"]], color=["#dc2626" if s == "Selected" else "black" for s in map_df["Selected"]])))
        fig_map.update_geos(scope="north america", resolution=50, center=dict(lat=45.1, lon=-84.5), projection_scale=5.3, showland=True, landcolor="#e2e8f0", showlakes=True, lakecolor="#bae6fd", showcountries=True, showsubunits=True)
    else:
        fig_map = go.Figure().update_layout(title="No matching locations for current filter")
    fig_map.update_layout(margin=dict(l=0, r=0, t=42, b=0), clickmode="event+select")

    if len(sub) == 0:
        return fig_map, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, "No Data", html.Div("No data.")

    sub_lead = sub[sub["LEAD_HR"].isin(TARGET_LEADS_24H)].copy()
    sub_lead["w_val"] = sub_lead[metric] * sub_lead["TOTAL"]
    lead_df = sub_lead.groupby("LEAD_HR", as_index=False)[["w_val", "TOTAL"]].sum().sort_values("LEAD_HR")
    lead_df[metric] = lead_df["w_val"] / lead_df["TOTAL"]
    lead_df["LeadLabel"] = lead_df["LEAD_HR"].apply(lambda h: f"f{int(h):03d}")
    fig_lead = px.line(lead_df, x="LeadLabel", y=metric, markers=True, title=f"{display_name} — {var} {metric} (24h Leads)")
    fig_lead.update_traces(marker=dict(size=9), line=dict(width=2.5))
    if metric == "ME":
        fig_lead.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_lead.update_layout(template="plotly_white", xaxis_title="Forecast Lead Hour", margin=dict(l=45, r=20, t=45, b=35))

    sub_ts = sub if ts_lead == -1 else sub[sub["LEAD_HR"] == ts_lead].copy()
    lead_tag = "All Leads Mean" if ts_lead == -1 else f"f{int(ts_lead):03d}"
    fig_ts = go.Figure()
    if len(sub_ts) > 0:
        sub_ts["w_o"] = sub_ts["OBAR"] * sub_ts["TOTAL"]
        obs_daily = sub_ts.groupby("VALID_DAY", as_index=False)[["w_o", "TOTAL"]].sum().sort_values("VALID_DAY")
        obs_daily["OBAR"] = obs_daily["w_o"] / obs_daily["TOTAL"]
        fig_ts.add_trace(go.Scatter(x=obs_daily["VALID_DAY"], y=obs_daily["OBAR"], mode="lines+markers", name="Observed (Daily)", line=dict(color="black", width=2.6), marker=dict(size=5)))
        cycle_palette = {"01Z": "#0284c7", "07Z": "#16a34a", "13Z": "#d97706", "19Z": "#dc2626"}
        for cyc in active_cycles:
            c_sub = sub_ts[sub_ts["CYCLE_HR"] == cyc].copy()
            if len(c_sub) > 0:
                c_sub["w_f"] = c_sub["FBAR"] * c_sub["TOTAL"]
                c_daily = c_sub.groupby("VALID_DAY", as_index=False)[["w_f", "TOTAL"]].sum().sort_values("VALID_DAY")
                c_daily["FBAR"] = c_daily["w_f"] / c_daily["TOTAL"]
                fig_ts.add_trace(go.Scatter(x=c_daily["VALID_DAY"], y=c_daily["FBAR"], mode="lines+markers", name=f"Cycle {cyc}", line=dict(color=cycle_palette.get(cyc, "#6366f1"), width=1.6), marker=dict(size=4)))
        fig_ts.update_layout(title=dict(text=f"{display_name} — Daily {var} ({lead_tag})", y=0.97, yanchor="top", x=0.01, font=dict(size=14)), template="plotly_white", hovermode="x unified", margin=dict(l=45, r=20, t=72, b=35), legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0.0, font=dict(size=11)))
    else:
        fig_ts.update_layout(title=f"No data for {display_name} at lead {lead_tag}")

    use_mpr = (df_mpr is not None) and len(df_mpr) > 0
    if use_mpr:
        src_df = df_mpr[df_mpr["FCST_VAR"] == var].copy()
        if "CYCLE_HR" in src_df.columns:
            src_df = src_df[src_df["CYCLE_HR"].isin(active_cycles)]
        src_df["LAKE"] = src_df["VX_MASK"].apply(get_station_lake)
        f_col, o_col = "FCST", "OBS"
    else:
        src_df = df_vc.copy()
        f_col, o_col = "FBAR", "OBAR"

    if calib_lead != -1 and "LEAD_HR" in src_df.columns:
        src_df = src_df[src_df["LEAD_HR"].astype(int) == int(calib_lead)].copy()
        calib_lead_lbl = f"f{int(calib_lead):03d}"
    else:
        calib_lead_lbl = "All Leads"

    lake_colors = {"Superior": "#1f77b4", "Michigan": "#2ca02c", "Ontario": "#ff7f0e", "Huron": "#9467bd", "Erie": "#d62728", "St. Clair": "#17becf", "Other": "#525252"}
    fig_taylor = go.Figure()
    max_r, theta_arc = 2.65, np.linspace(0, np.pi / 2, 200)
    fig_taylor.add_trace(go.Scatter(x=max_r * np.cos(theta_arc), y=max_r * np.sin(theta_arc), mode="lines", line=dict(color="black", width=1.5), showlegend=False, hoverinfo="skip"))
    fig_taylor.add_trace(go.Scatter(x=1.0 * np.cos(theta_arc), y=1.0 * np.sin(theta_arc), mode="lines", line=dict(color="black", width=1.2), showlegend=False, hoverinfo="skip"))
    for r_ring in [0.5, 1.5, 2.0, 2.5]:
        fig_taylor.add_trace(go.Scatter(x=r_ring * np.cos(theta_arc), y=r_ring * np.sin(theta_arc), mode="lines", line=dict(color="#e2e8f0", width=1), showlegend=False, hoverinfo="skip"))
    for r_val in [0.20, 0.40, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 1.0]:
        ang = np.arccos(r_val)
        fig_taylor.add_trace(go.Scatter(x=[0, max_r * np.cos(ang)], y=[0, max_r * np.sin(ang)], mode="lines", line=dict(color="#cbd5e1", width=0.9, dash="dot"), showlegend=False, hoverinfo="skip"))
        fig_taylor.add_annotation(x=(max_r + 0.11) * np.cos(ang), y=(max_r + 0.11) * np.sin(ang), text=f"{r_val:.2f}" if r_val < 1.0 else "1.0", showarrow=False, font=dict(size=10, color="#334155"))
    for crmsd in [0.25, 0.50, 0.75, 1.00, 1.25]:
        ang_c = np.linspace(0, np.pi, 200)
        cx, cy = 1.0 + crmsd * np.cos(ang_c), crmsd * np.sin(ang_c)
        mask_in = (cx >= 0) & (np.hypot(cx, cy) <= max_r)
        fig_taylor.add_trace(go.Scatter(x=cx[mask_in], y=cy[mask_in], mode="lines", line=dict(color="#2a9d8f", width=1.1, dash="dash"), showlegend=False, hoverinfo="skip"))
    fig_taylor.add_trace(go.Scatter(x=[1.0], y=[0.0], mode="markers", marker=dict(symbol="star", size=16, color="#facc15", line=dict(color="black", width=1.3)), name="Observed Ref (σ=1, R=1)"))

    group_col = "LAKE" if view_mode == "lake" else "VX_MASK"
    taylor_rows = []
    if len(src_df) > 0:
        for grp_name, grp in src_df.groupby(group_col):
            if len(grp) < 10 or (view_mode == "lake" and grp_name in ["Basin", "Other"]):
                continue
            std_o, std_f = grp[o_col].std(), grp[f_col].std()
            if std_o > 0 and std_f > 0:
                corr = grp[f_col].corr(grp[o_col])
                if pd.notna(corr):
                    corr = np.clip(corr, -1.0, 1.0)
                    norm_std, ang = std_f / std_o, np.arccos(corr)
                    lake = grp_name if view_mode == "lake" else get_station_lake(grp_name)
                    taylor_rows.append({"RawID": grp_name, "Label": f"Lake {grp_name}" if view_mode == "lake" else grp_name, "Lake": lake, "R": corr, "NormStd": norm_std, "X": norm_std * np.cos(ang), "Y": norm_std * np.sin(ang)})

    t_df = pd.DataFrame(taylor_rows)
    if len(t_df) > 0:
        gl_sub = t_df[t_df["Lake"] == "Basin"]
        if len(gl_sub) > 0:
            fig_taylor.add_trace(go.Scatter(x=gl_sub["X"], y=gl_sub["Y"], mode="markers+text", text=gl_sub["Label"], textposition="middle right", marker=dict(symbol="diamond", size=14, color="black"), name="GreatLakes (Basin)"))
        for lk_name in ["Superior", "Michigan", "Ontario", "Huron", "Erie", "St. Clair", "Other"]:
            lk_sub = t_df[t_df["Lake"] == lk_name]
            if len(lk_sub) > 0:
                fig_taylor.add_trace(go.Scatter(
                    x=lk_sub["X"], y=lk_sub["Y"], mode="markers+text", text=lk_sub["Label"], textposition="top right",
                    textfont=dict(size=10 if view_mode == "lake" else 9),
                    marker=dict(size=[16 if r_id == target_val else (13 if view_mode == "lake" else 9) for r_id in lk_sub["RawID"]], color=lake_colors.get(lk_name, "#525252"), line=dict(width=[2.6 if r_id == target_val else 1.0 for r_id in lk_sub["RawID"]], color=["#facc15" if r_id == target_val else "white" for r_id in lk_sub["RawID"]])),
                    name=f"Lake {lk_name}" if lk_name not in ["Other", "St. Clair"] else lk_name,
                    hovertemplate="<b>%{text}</b><br>Norm Std: %{customdata[0]:.2f}<br>R: %{customdata[1]:.3f}<extra></extra>",
                    customdata=lk_sub[["NormStd", "R"]].values
                ))
    fig_taylor.update_layout(title=f"A. Normalized Taylor Diagram ({'Lake-by-Lake' if view_mode == 'lake' else 'Buoy-by-Buoy'}) — {var} ({calib_lead_lbl})<br><sup>Radial: σ_F / σ_O | Angular: Correlation (R) | Dashed: CRMSD</sup>", xaxis=dict(range=[0, max_r + 0.18], title="Normalized Standard Deviation (σ_F / σ_O)", showgrid=False, zeroline=True), yaxis=dict(range=[0, max_r + 0.18], scaleanchor="x", scaleratio=1, showgrid=False, zeroline=True), template="plotly_white", legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.88)", bordercolor="#cbd5e1", borderwidth=1, font=dict(size=10)), margin=dict(l=45, r=20, t=60, b=45))

    fig_cal = go.Figure()
    if len(src_df) >= 20:
        src_df["Q_BIN"] = pd.qcut(src_df[f_col], q=12, duplicates="drop")
        basin_cal = src_df.groupby("Q_BIN", observed=False, as_index=False).agg(FCST_MEAN=(f_col, "mean"), OBS_MEAN=(o_col, "mean"), OBS_STD=(o_col, "std"), N=(o_col, "count")).dropna()
        basin_cal["CI95"] = 1.96 * (basin_cal["OBS_STD"] / np.sqrt(basin_cal["N"].clip(lower=1)))
        if view_mode == "buoy" and target_val != "GreatLakes":
            buoy_df = src_df[src_df["VX_MASK"] == target_val].copy()
            parent_lk = get_station_lake(target_val)
            if len(buoy_df) >= 12:
                buoy_df["B_BIN"] = pd.qcut(buoy_df[f_col], q=8, duplicates="drop")
                buoy_cal = buoy_df.groupby("B_BIN", observed=False, as_index=False).agg(FCST_MEAN=(f_col, "mean"), OBS_MEAN=(o_col, "mean"), OBS_STD=(o_col, "std"), N=(o_col, "count")).dropna()
                buoy_cal["CI95"] = 1.96 * (buoy_cal["OBS_STD"] / np.sqrt(buoy_cal["N"].clip(lower=1)))
                max_v = max(buoy_cal["FCST_MEAN"].max(), buoy_cal["OBS_MEAN"].max(), basin_cal["FCST_MEAN"].max(), 1.2) * 1.05
                fig_cal.add_trace(go.Scatter(x=[0, max_v, max_v, 0], y=[0, max_v * 1.10, max_v * 0.90, 0], fill="toself", fillcolor="rgba(148,163,184,0.22)", line=dict(width=0), name="±10% Conditional Bias Band"))
                fig_cal.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", line=dict(dash="dash", color="black", width=1.8), name="Perfect Reliability (FCST = OBS)"))
                fig_cal.add_trace(go.Scatter(x=basin_cal["FCST_MEAN"], y=basin_cal["OBS_MEAN"], mode="lines+markers", line=dict(color="black", width=2.2, dash="dot"), marker=dict(size=6, color="black"), name="Basin-Wide Mean"))
                if parent_lk in lake_colors:
                    lk_df = src_df[src_df["LAKE"] == parent_lk].copy()
                    if len(lk_df) >= 20:
                        lk_df["L_BIN"] = pd.qcut(lk_df[f_col], q=8, duplicates="drop")
                        lk_cal = lk_df.groupby("L_BIN", observed=False, as_index=False).agg(FCST_MEAN=(f_col, "mean"), OBS_MEAN=(o_col, "mean")).dropna()
                        fig_cal.add_trace(go.Scatter(x=lk_cal["FCST_MEAN"], y=lk_cal["OBS_MEAN"], mode="lines+markers", line=dict(dash="dash", width=2.0, color=lake_colors[parent_lk]), marker=dict(size=7, color=lake_colors[parent_lk]), name=f"Lake {parent_lk} Mean"))
                fig_cal.add_trace(go.Scatter(x=buoy_cal["FCST_MEAN"], y=buoy_cal["OBS_MEAN"], mode="lines+markers", line=dict(color="#dc2626", width=3.4), marker=dict(size=9, color="#dc2626"), error_y=dict(type="data", array=buoy_cal["CI95"], visible=True, color="#dc2626", thickness=1.5), name=f"Buoy {target_val} (±95% CI)"))
                fig_cal.add_trace(go.Bar(x=[f"{v:.2f}" for v in buoy_cal["FCST_MEAN"]], y=buoy_cal["N"], xaxis="x2", yaxis="y2", marker_color="#dc2626", opacity=0.82, showlegend=False))
                fig_cal.update_layout(title=f"B. Reliability / Conditional Calibration — Buoy {target_val} ({calib_lead_lbl})<br><sup>Comparing Selected Buoy vs. Parent Lake & Basin Mean</sup>", xaxis=dict(title=f"Forecast Value FCST ({var})", range=[0, max_v]), yaxis=dict(title=f"Conditional Observed Mean E[OBS | FCST] ({var})", range=[0, max_v]), xaxis2=dict(domain=[0.56, 0.97], anchor="y2", tickfont=dict(size=9), title=dict(text=f"Sharpness ({target_val} Pairs)", font=dict(size=10))), yaxis2=dict(domain=[0.08, 0.34], anchor="x2", tickfont=dict(size=9)), template="plotly_white", legend=dict(x=0.02, y=0.99, bgcolor="rgba(255,255,255,0.88)", bordercolor="#cbd5e1", borderwidth=1, font=dict(size=10)), margin=dict(l=55, r=20, t=60, b=45))
            else:
                fig_cal.update_layout(title=f"Not enough paired samples for Buoy {target_val} at {calib_lead_lbl}")
        else:
            max_v = max(basin_cal["FCST_MEAN"].max(), basin_cal["OBS_MEAN"].max(), 1.35) * 1.05
            fig_cal.add_trace(go.Scatter(x=[0, max_v, max_v, 0], y=[0, max_v * 1.10, max_v * 0.90, 0], fill="toself", fillcolor="rgba(148,163,184,0.22)", line=dict(width=0), name="±10% Conditional Bias Band"))
            fig_cal.add_trace(go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", line=dict(dash="dash", color="black", width=1.8), name="Perfect Reliability (FCST = OBS)"))
            for lk_name in ["Superior", "Michigan", "Huron", "Erie", "Ontario"]:
                lk_df = src_df[src_df["LAKE"] == lk_name].copy()
                if len(lk_df) >= 25:
                    lk_df["L_BIN"] = pd.qcut(lk_df[f_col], q=8, duplicates="drop")
                    lk_cal = lk_df.groupby("L_BIN", observed=False, as_index=False).agg(FCST_MEAN=(f_col, "mean"), OBS_MEAN=(o_col, "mean")).dropna()
                    is_sel_lake = (view_mode == "lake" and lk_name == target_val)
                    fig_cal.add_trace(go.Scatter(x=lk_cal["FCST_MEAN"], y=lk_cal["OBS_MEAN"], mode="lines+markers", line=dict(dash="solid" if is_sel_lake else "dash", width=3.4 if is_sel_lake else 1.6, color=lake_colors[lk_name]), marker=dict(size=9 if is_sel_lake else 6, color=lake_colors[lk_name]), name=f"Lake {lk_name} (Selected)" if is_sel_lake else f"Lake {lk_name}"))
            fig_cal.add_trace(go.Scatter(x=basin_cal["FCST_MEAN"], y=basin_cal["OBS_MEAN"], mode="lines+markers", line=dict(color="black", width=3.2), marker=dict(size=8, color="black"), error_y=dict(type="data", array=basin_cal["CI95"], visible=True, color="black", thickness=1.5), name="Basin-Wide Calibration (±95% CI)"))
            fig_cal.add_trace(go.Bar(x=[f"{v:.1f}" for v in basin_cal["FCST_MEAN"]], y=basin_cal["N"] / 1000.0, xaxis="x2", yaxis="y2", marker_color="#4b8bbe", opacity=0.88, showlegend=False))
            fig_cal.update_layout(title=f"B. Reliability / Conditional Calibration — {var} ({calib_lead_lbl})<br><sup>12-Quantile Point Calibration (Below 1:1 Line = Over-Prediction)</sup>", xaxis=dict(title=f"Forecast Value FCST ({var})", range=[0, max_v]), yaxis=dict(title=f"Conditional Observed Mean E[OBS | FCST] ({var})", range=[0, max_v]), xaxis2=dict(domain=[0.56, 0.97], anchor="y2", tickfont=dict(size=9), title=dict(text="Sharpness (Pairs ×10³)", font=dict(size=10))), yaxis2=dict(domain=[0.08, 0.34], anchor="x2", tickfont=dict(size=9)), template="plotly_white", legend=dict(x=0.02, y=0.99, bgcolor="rgba(255,255,255,0.88)", bordercolor="#cbd5e1", borderwidth=1, font=dict(size=10)), margin=dict(l=55, r=20, t=60, b=45))
    else:
        fig_cal.update_layout(title=f"No calibration data for {var} at {calib_lead_lbl}")

    sub["w_o"] = sub["OBAR"] * sub["TOTAL"]
    obs_all = sub.groupby("VALID_DT", as_index=False)[["w_o", "TOTAL"]].sum().sort_values("VALID_DT")
    obs_all["OBAR"] = obs_all["w_o"] / obs_all["TOTAL"]
    peak_t = obs_all.loc[obs_all["OBAR"].idxmax(), "VALID_DT"]
    w_start, w_end = peak_t - pd.Timedelta(hours=60), peak_t + pd.Timedelta(hours=36)
    obs_w = obs_all[(obs_all["VALID_DT"] >= w_start) & (obs_all["VALID_DT"] <= w_end)]
    fcst_w = sub[(sub["VALID_DT"] >= w_start) & (sub["VALID_DT"] <= w_end)]
    fig_doodle = go.Figure()
    for init_t in sorted(fcst_w["INIT_DT"].dropna().unique()):
        r_df = fcst_w[fcst_w["INIT_DT"] == init_t].sort_values("VALID_DT")
        if len(r_df) >= 2:
            fig_doodle.add_trace(go.Scatter(x=r_df["VALID_DT"], y=r_df["FBAR"], mode="lines", line=dict(width=1.3), opacity=0.55, showlegend=False))
    fig_doodle.add_trace(go.Scatter(x=obs_w["VALID_DT"], y=obs_w["OBAR"], mode="lines+markers", line=dict(color="black", width=3), name="Observed (OBAR)"))
    fig_doodle.update_layout(title=f"Cycle-to-Cycle Convergence ({display_name}) — Peak {peak_t.strftime('%Y-%m-%d %HZ')}", template="plotly_white", yaxis_title=var)

    sub["w_me"] = sub["ME"] * sub["TOTAL"]
    piv = sub.groupby(["VALID_HR", "LEAD_HR"], as_index=False)[["w_me", "TOTAL"]].sum()
    piv["ME"] = piv["w_me"] / piv["TOTAL"]
    mat = piv.pivot(index="VALID_HR", columns="LEAD_HR", values="ME").sort_index()
    keep_cols = [c for c in mat.columns if c in TARGET_LEADS_24H]
    mat = mat[keep_cols] if len(keep_cols) > 0 else mat
    fig_diurnal = px.imshow(mat.values, x=[f"f{int(c):03d}" for c in mat.columns], y=[f"{int(r):02d}Z" for r in mat.index], color_continuous_scale="RdBu_r", color_continuous_midpoint=0, labels=dict(x="Forecast Lead Hour", y="Valid Hour (UTC)", color="ME"), title=f"Diurnal Cycle vs. Lead-Hour Bias (ME) — {display_name}")
    fig_diurnal.update_layout(template="plotly_white")

    wave_var = "HTSGW" if "HTSGW" in variables else var
    if use_mpr:
        s3_base = df_mpr[df_mpr["FCST_VAR"] == wave_var].copy()
        if "CYCLE_HR" in s3_base.columns:
            s3_base = s3_base[s3_base["CYCLE_HR"].isin(active_cycles)]
        f_s3, o_s3 = "FCST", "OBS"
    else:
        s3_base = df[(df["FCST_VAR"] == wave_var) & (df["CYCLE_HR"].isin(active_cycles))].copy()
        f_s3, o_s3 = "FBAR", "OBAR"

    if sub3_lead != -1 and "LEAD_HR" in s3_base.columns:
        s3_base = s3_base[s3_base["LEAD_HR"].astype(int) == int(sub3_lead)].copy()
        s3_lead_lbl = f"f{int(sub3_lead):03d}"
    else:
        s3_lead_lbl = "All Leads"

    s3_base["LAKE"] = s3_base["VX_MASK"].apply(get_station_lake)
    s3_df = s3_base[(s3_base[o_s3] >= 0.0) & (s3_base[o_s3] < 0.94)].copy()
    s3_df["ERR"] = s3_df[f_s3] - s3_df[o_s3]
    target_lakes = ["Erie", "Michigan", "Ontario", "Superior", "Huron"]
    sea_bins = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.94]

    if view_mode == "buoy":
        buoy_only = s3_df[~s3_df["VX_MASK"].str.contains("GreatLakes", case=False, na=False)].copy()
        buoy_stats = []
        for b_name, b_sub in buoy_only.groupby("VX_MASK"):
            if len(b_sub) >= 10:
                me_val, pct_under = b_sub["ERR"].mean(), (b_sub["ERR"] < 0).mean() * 100.0
                q75, q25 = b_sub["ERR"].quantile(0.75), b_sub["ERR"].quantile(0.25)
                buoy_stats.append({"ENTITY": b_name, "ME": me_val, "PCT_UNDER": pct_under, "N": len(b_sub), "WHISK_TOP": min(b_sub["ERR"].max(), q75 + 1.5 * (q75 - q25))})
        stats_df = pd.DataFrame(buoy_stats).sort_values("ME") if buoy_stats else pd.DataFrame()
        if len(stats_df) > 0:
            if len(stats_df) > 12:
                stats_df = pd.concat([stats_df.head(6), stats_df.tail(6), stats_df[stats_df["ENTITY"] == target_val]]).drop_duplicates("ENTITY").sort_values("ME")
            fig_sub3_box = go.Figure()
            fig_sub3_box.add_trace(go.Box(y=[None], name="Underestimation (ME < 0)", marker_color="#b94a48", fillcolor="#b94a48", line=dict(color="black")))
            fig_sub3_box.add_trace(go.Box(y=[None], name="Near-Unbiased (ME ≈ 0)", marker_color="#d9d9d9", fillcolor="#d9d9d9", line=dict(color="black")))
            fig_sub3_box.add_trace(go.Box(y=[None], name="Overestimation (ME > 0)", marker_color="#3b7ea1", fillcolor="#3b7ea1", line=dict(color="black")))
            x_tick_labels = []
            for _, row in stats_df.iterrows():
                ent, me_val = row["ENTITY"], row["ME"]
                b_vals = buoy_only[buoy_only["VX_MASK"] == ent]["ERR"]
                x_lbl = f"{ent}<br>[n={int(row['N']):,}]"
                x_tick_labels.append(x_lbl)
                is_active = (ent == target_val)
                box_col = "#b94a48" if me_val <= -0.05 else ("#1f4e78" if me_val >= 0.12 else ("#4b8bbe" if me_val >= 0.04 else "#d9d9d9"))
                fig_sub3_box.add_trace(go.Box(y=b_vals, x=[x_lbl] * len(b_vals), name=ent, fillcolor=box_col, line=dict(color="#f59e0b" if is_active else "black", width=2.8 if is_active else 1.2), boxpoints=False, showlegend=False))
                fig_sub3_box.add_annotation(x=x_lbl, y=row["WHISK_TOP"] + 0.07, text=f"<b>{me_val:+.2f}m<br>({row['PCT_UNDER']:.0f}%)</b>", showarrow=False, font=dict(size=9, color="#b45309" if is_active else "black"))
            fig_sub3_box.add_trace(go.Scatter(x=x_tick_labels, y=stats_df["ME"], mode="markers", marker=dict(symbol="diamond", size=10, color="#facc15", line=dict(color="black", width=1.2)), name="Mean Error (ME)"))
            fig_sub3_box.add_hline(y=0, line_dash="dash", line_color="black", line_width=1.4)
            fig_sub3_box.update_layout(title=dict(text=f"A. Sub-3 ft (OBS < 0.94 m) Error by Buoy ({s3_lead_lbl})<br><sup>Active Buoy Highlighted in Gold | Sorted Low-to-High Bias</sup>", y=0.97, yanchor="top"), yaxis=dict(title="Forecast Error: FCST − OBS (m)", range=[-0.55, 0.98], gridcolor="#e2e8f0"), xaxis=dict(categoryorder="array", categoryarray=x_tick_labels, tickfont=dict(size=9.5)), template="plotly_white", legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0.0, bgcolor="rgba(255,255,255,0.9)", font=dict(size=9.5)), margin=dict(l=55, r=15, t=88, b=55))

            fig_sub3_curve = go.Figure()
            fig_sub3_curve.add_hrect(y0=-0.35, y1=0.0, fillcolor="rgba(220, 38, 38, 0.08)", line_width=0, layer="below")
            fig_sub3_curve.add_hline(y=0, line_dash="dash", line_color="black", line_width=1.4)
            fig_sub3_curve.add_annotation(x=0.22, y=-0.30, text="<i><b>Underestimation Zone (FCST < OBS)</b></i>", showarrow=False, font=dict(size=11, color="#991b1b"))
            s3_df["SEA_BIN"] = pd.cut(s3_df[o_s3], bins=sea_bins, include_lowest=True)
            basin_grp = s3_df.groupby("SEA_BIN", observed=False, as_index=False).agg(OBS_MID=(o_s3, "mean"), ME_COND=("ERR", "mean"), CNT=("ERR", "count")).dropna()
            fig_sub3_curve.add_trace(go.Scatter(x=basin_grp["OBS_MID"], y=basin_grp["ME_COND"], mode="lines+markers", name="Basin-Wide Mean", line=dict(color="black", width=2.6, dash="dot"), marker=dict(symbol="square", size=7, color="black")))
            parent_lk = get_station_lake(target_val)
            if parent_lk in target_lakes:
                lk_grp = s3_df[s3_df["LAKE"] == parent_lk].groupby("SEA_BIN", observed=False, as_index=False).agg(OBS_MID=(o_s3, "mean"), ME_COND=("ERR", "mean"), CNT=("ERR", "count")).dropna()
                fig_sub3_curve.add_trace(go.Scatter(x=lk_grp["OBS_MID"], y=lk_grp["ME_COND"], mode="lines+markers", name=f"Lake {parent_lk} Mean", line=dict(color="#0284c7", width=2.4), marker=dict(size=8, color="#0284c7")))
            stn_sub = s3_df[s3_df["VX_MASK"] == target_val]
            if len(stn_sub) >= 10:
                stn_grp = stn_sub.groupby("SEA_BIN", observed=False, as_index=False).agg(OBS_MID=(o_s3, "mean"), ME_COND=("ERR", "mean"), CNT=("ERR", "count")).dropna()
                fig_sub3_curve.add_trace(go.Scatter(x=stn_grp["OBS_MID"], y=stn_grp["ME_COND"], mode="lines+markers", name=f"Buoy {target_val}", line=dict(color="#dc2626", width=3.4), marker=dict(size=9, color="#dc2626")))
            fig_sub3_curve.update_layout(title=dict(text=f"B. Sub-3 ft Sea-State Bias — {target_val} ({s3_lead_lbl})<br><sup>Comparing Selected Buoy vs. Parent Lake & Basin Mean</sup>", y=0.97, yanchor="top"), xaxis=dict(title="Observed Significant Wave Height OBS (m) [0 to 3 ft]", range=[0.0, 0.94], gridcolor="#e2e8f0"), yaxis=dict(title="Mean Forecast Error: E[FCST − OBS | OBS] (m)", range=[-0.35, 0.42], gridcolor="#e2e8f0"), template="plotly_white", legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0.0, bgcolor="rgba(255,255,255,0.9)", font=dict(size=10)), margin=dict(l=55, r=20, t=88, b=55))
        else:
            fig_sub3_box, fig_sub3_curve = empty, empty
    else:
        s3_lakes = s3_df[s3_df["LAKE"].isin(target_lakes)].copy()
        if len(s3_lakes) > 0:
            lake_stats = []
            for lk in target_lakes:
                l_sub = s3_lakes[s3_lakes["LAKE"] == lk]
                if len(l_sub) > 0:
                    me_val, pct_under = l_sub["ERR"].mean(), (l_sub["ERR"] < 0).mean() * 100.0
                    q75, q25 = l_sub["ERR"].quantile(0.75), l_sub["ERR"].quantile(0.25)
                    lake_stats.append({"LAKE": lk, "ME": me_val, "PCT_UNDER": pct_under, "N": len(l_sub), "WHISK_TOP": min(l_sub["ERR"].max(), q75 + 1.5 * (q75 - q25))})
            stats_df = pd.DataFrame(lake_stats).sort_values("ME")
            fig_sub3_box = go.Figure()
            fig_sub3_box.add_trace(go.Box(y=[None], name="Underestimation (ME < 0)", marker_color="#b94a48", fillcolor="#b94a48", line=dict(color="black")))
            fig_sub3_box.add_trace(go.Box(y=[None], name="Near-Unbiased (ME ≈ 0)", marker_color="#d9d9d9", fillcolor="#d9d9d9", line=dict(color="black")))
            fig_sub3_box.add_trace(go.Box(y=[None], name="Overestimation (ME > 0)", marker_color="#3b7ea1", fillcolor="#3b7ea1", line=dict(color="black")))
            x_tick_labels = []
            for _, row in stats_df.iterrows():
                lk, me_val = row["LAKE"], row["ME"]
                l_vals = s3_lakes[s3_lakes["LAKE"] == lk]["ERR"]
                x_lbl = f"{lk}<br>[n={int(row['N']):,}]"
                x_tick_labels.append(x_lbl)
                is_active = (lk == target_val)
                box_col = "#b94a48" if me_val <= -0.05 else ("#1f4e78" if me_val >= 0.12 else ("#4b8bbe" if me_val >= 0.04 else "#d9d9d9"))
                fig_sub3_box.add_trace(go.Box(y=l_vals, x=[x_lbl] * len(l_vals), name=lk, fillcolor=box_col, line=dict(color="#f59e0b" if is_active else "black", width=2.8 if is_active else 1.4), boxpoints=False, showlegend=False))
                fig_sub3_box.add_annotation(x=x_lbl, y=row["WHISK_TOP"] + 0.08, text=f"<b>ME: {me_val:+.3f}m<br>({row['PCT_UNDER']:.0f}% under)</b>", showarrow=False, font=dict(size=10, color="black"))
            fig_sub3_box.add_trace(go.Scatter(x=x_tick_labels, y=stats_df["ME"], mode="markers", marker=dict(symbol="diamond", size=12, color="#facc15", line=dict(color="black", width=1.3)), name="Mean Error (ME)"))
            fig_sub3_box.add_hline(y=0, line_dash="dash", line_color="black", line_width=1.4)
            fig_sub3_box.update_layout(title=dict(text=f"A. Sub-3 ft (OBS < 0.94 m) Error by Lake ({s3_lead_lbl})<br><sup>Color = Bias Direction (Red: Underestimation | Blue: Overestimation)</sup>", y=0.97, yanchor="top"), yaxis=dict(title="Forecast Error: FCST − OBS (m)", range=[-0.55, 0.98], gridcolor="#e2e8f0"), xaxis=dict(categoryorder="array", categoryarray=x_tick_labels), template="plotly_white", legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0.0, bgcolor="rgba(255,255,255,0.9)", font=dict(size=9.5)), margin=dict(l=55, r=15, t=88, b=55))

            s3_lakes["SEA_BIN"] = pd.cut(s3_lakes[o_s3], bins=sea_bins, include_lowest=True)
            lake_line_colors = {"Erie": "#d62728", "Michigan": "#ff7f0e", "Ontario": "#7f7f7f", "Superior": "#1f77b4", "Huron": "#6a3d9a"}
            fig_sub3_curve = go.Figure()
            fig_sub3_curve.add_hrect(y0=-0.35, y1=0.0, fillcolor="rgba(220, 38, 38, 0.08)", line_width=0, layer="below")
            fig_sub3_curve.add_hline(y=0, line_dash="dash", line_color="black", line_width=1.4)
            fig_sub3_curve.add_annotation(x=0.22, y=-0.30, text="<i><b>Underestimation Zone (FCST < OBS)</b></i>", showarrow=False, font=dict(size=11, color="#991b1b"))
            for lk in target_lakes:
                lk_sub = s3_lakes[s3_lakes["LAKE"] == lk]
                if len(lk_sub) >= 15:
                    grp = lk_sub.groupby("SEA_BIN", observed=False, as_index=False).agg(OBS_MID=(o_s3, "mean"), ME_COND=("ERR", "mean"), CNT=("ERR", "count"))
                    grp = grp[grp["CNT"] >= 5].dropna()
                    fig_sub3_curve.add_trace(go.Scatter(x=grp["OBS_MID"], y=grp["ME_COND"], mode="lines+markers", name=f"Lake {lk}", line=dict(color=lake_line_colors[lk], width=3.6 if lk == target_val else 2.0), marker=dict(size=9 if lk == target_val else 7, color=lake_line_colors[lk])))
            basin_grp = s3_lakes.groupby("SEA_BIN", observed=False, as_index=False).agg(OBS_MID=(o_s3, "mean"), ME_COND=("ERR", "mean"), CNT=("ERR", "count"))
            basin_grp = basin_grp[basin_grp["CNT"] >= 10].dropna()
            fig_sub3_curve.add_trace(go.Scatter(x=basin_grp["OBS_MID"], y=basin_grp["ME_COND"], mode="lines+markers", name="Basin-Wide Mean", line=dict(color="black", width=3.2), marker=dict(symbol="square", size=8, color="black")))
            fig_sub3_curve.update_layout(title=dict(text=f"B. Bias Evolution Across Sub-3 ft Sea States ({s3_lead_lbl})<br><sup>Isolating Calm-Ripple vs. Moderate-Chop Underestimation</sup>", y=0.97, yanchor="top"), xaxis=dict(title="Observed Significant Wave Height OBS (m) [0 to 3 ft]", range=[0.0, 0.94], gridcolor="#e2e8f0"), yaxis=dict(title="Mean Forecast Error: E[FCST − OBS | OBS] (m)", range=[-0.35, 0.42], gridcolor="#e2e8f0"), template="plotly_white", legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0.0, bgcolor="rgba(255,255,255,0.9)", font=dict(size=9.5)), margin=dict(l=55, r=20, t=88, b=55))
        else:
            fig_sub3_box, fig_sub3_curve = empty, empty

    df_wave_scope = df[(df["FCST_VAR"] == wave_var) & (df["CYCLE_HR"].isin(active_cycles))].copy()
    df_wave_scope = df_wave_scope[df_wave_scope["LAKE"] == target_val] if view_mode == "lake" else df_wave_scope[df_wave_scope["VX_MASK"] == target_val]
    wind_var = next((v for v in ["WIND", "WSPD", "UGRD", "VGRD"] if v in variables), None)
    per_var = next((v for v in ["WVPER", "PERPW", "SWPER"] if v in variables), None)

    if wind_var is not None:
        df_w = df[(df["FCST_VAR"] == wind_var) & (df["CYCLE_HR"].isin(active_cycles))].copy()
        df_w = df_w[df_w["LAKE"] == target_val] if view_mode == "lake" else df_w[df_w["VX_MASK"] == target_val]
        df_w = df_w[["VX_MASK", "VALID_DT", "LEAD_HR", "CYCLE_HR", "FBAR", "OBAR"]].rename(columns={"FBAR": "WIND_FCST", "OBAR": "WIND_OBS"})
        df_ww = pd.merge(df_wave_scope, df_w, on=["VX_MASK", "VALID_DT", "LEAD_HR", "CYCLE_HR"], how="inner")
        df_ww["WIND_ME"] = df_ww["WIND_FCST"] - df_ww["WIND_OBS"]
        sample_ww = df_ww.sample(min(len(df_ww), 2500), random_state=42) if len(df_ww) > 0 else df_ww
        fig_ww_scat = px.scatter(sample_ww, x="WIND_ME", y="ME", color="OBAR", color_continuous_scale="Viridis", opacity=0.65, labels={"WIND_ME": f"{wind_var} Bias (m/s)", "ME": f"{wave_var} Bias (m)", "OBAR": "Obs Wave (m)"}, title=f"{display_name} — Wind Forcing Bias vs. Wave Height Bias")
        fig_ww_scat.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_ww_scat.add_vline(x=0, line_dash="dash", line_color="gray")
        fig_ww_scat.update_layout(template="plotly_white")
    else:
        fig_ww_scat = px.density_heatmap(df_wave_scope, x="OBAR", y="FBAR", nbinsx=25, nbinsy=25, color_continuous_scale="Blues", labels={"OBAR": "Observed Wave Height (m)", "FBAR": "Forecast Wave Height (m)"}, title=f"{display_name} — Observed vs. Forecast Wave Joint Density")
        max_h = max(df_wave_scope["OBAR"].max(), df_wave_scope["FBAR"].max(), 1.0)
        fig_ww_scat.add_trace(go.Scatter(x=[0, max_h], y=[0, max_h], mode="lines", line=dict(dash="dash", color="red"), name="1:1"))
        fig_ww_scat.update_layout(template="plotly_white")

    if per_var is not None:
        df_p = df[(df["FCST_VAR"] == per_var) & (df["CYCLE_HR"].isin(active_cycles))].copy()
        df_p = df_p[df_p["LAKE"] == target_val] if view_mode == "lake" else df_p[df_p["VX_MASK"] == target_val]
        df_p = df_p[["VX_MASK", "VALID_DT", "LEAD_HR", "CYCLE_HR", "OBAR"]].rename(columns={"OBAR": "PERIOD_OBS"})
        df_wp = pd.merge(df_wave_scope, df_p, on=["VX_MASK", "VALID_DT", "LEAD_HR", "CYCLE_HR"], how="inner")
        fig_ww_reg = px.density_heatmap(df_wp, x="PERIOD_OBS", y="OBAR", z="ME", histfunc="avg", nbinsx=12, nbinsy=12, color_continuous_scale="RdBu_r", color_continuous_midpoint=0, labels={"PERIOD_OBS": f"Observed Wave Period ({per_var}, s)", "OBAR": "Observed Wave Height (m)", "ME": "Mean Bias (m)"}, title=f"{display_name} — Wind-Sea vs. Swell Bias Matrix")
        fig_ww_reg.update_layout(template="plotly_white")
    else:
        df_wave_scope["H_CLASS"] = pd.cut(df_wave_scope["OBAR"], bins=[0, 0.5, 0.94, 1.5, 10.0], labels=["Calm (<0.5m)", "Light (0.5–0.94m)", "Moderate (0.94–1.5m)", "High (≥1.5m)"])
        sub_24 = df_wave_scope[df_wave_scope["LEAD_HR"].isin(TARGET_LEADS_24H)].copy()
        sub_24["w_me"] = sub_24["ME"] * sub_24["TOTAL"]
        reg_p = sub_24.groupby(["H_CLASS", "LEAD_HR"], observed=False, as_index=False)[["w_me", "TOTAL"]].sum()
        reg_p["ME"] = reg_p["w_me"] / reg_p["TOTAL"]
        mat_w = reg_p.pivot(index="H_CLASS", columns="LEAD_HR", values="ME")
        fig_ww_reg = px.imshow(mat_w.values, x=[f"f{int(c):03d}" for c in mat_w.columns], y=[str(r) for r in mat_w.index], text_auto=".3f", color_continuous_scale="RdBu_r", color_continuous_midpoint=0, labels=dict(x="Forecast Lead Hour", y="Sea-State Regime", color="ME (m)"), title=f"{display_name} — Sea-State Intensity vs. Lead-Hour Bias")
        fig_ww_reg.update_layout(template="plotly_white")

    sc_sub = df_vc[df_vc["LEAD_HR"].isin(TARGET_LEADS_24H)].copy()
    if view_mode == "lake":
        sc_sub = sc_sub[sc_sub["LAKE"].isin(lakes_list)]
        row_col, row_label = "LAKE", "Lake Basin"
    else:
        row_col, row_label = "VX_MASK", "Station / Buoy"

    sc_sub["w_m"] = sc_sub[metric] * sc_sub["TOTAL"]
    sc_grp = sc_sub.groupby([row_col, "LEAD_HR"], as_index=False)[["w_m", "TOTAL"]].sum()
    sc_grp[metric] = sc_grp["w_m"] / sc_grp["TOTAL"]
    sc_piv = sc_grp.pivot(index=row_col, columns="LEAD_HR", values=metric).round(3)
    sc_piv["Mean"] = sc_piv.mean(axis=1).round(3)
    sc_piv = sc_piv.reset_index().rename(columns={row_col: row_label})
    sc_piv = sc_piv.rename(columns={h: f"f{int(h):03d}" for h in TARGET_LEADS_24H if h in sc_piv.columns})

    lead_cols = [c for c in sc_piv.columns if c != row_label]
    style_cond = [{"if": {"column_id": row_label}, "fontWeight": "bold", "textAlign": "left", "backgroundColor": "#f8fafc"}]
    vals_flat = sc_piv[lead_cols].values.flatten()
    vals_flat = vals_flat[~np.isnan(vals_flat)]
    if len(vals_flat) > 0:
        if metric == "ME":
            max_abs = max(np.max(np.abs(vals_flat)), 0.05)
            for col in lead_cols:
                for idx, val in enumerate(sc_piv[col]):
                    if pd.notna(val):
                        alpha = round(0.12 + 0.55 * min(abs(val) / max_abs, 1.0), 2)
                        style_cond.append({"if": {"row_index": idx, "column_id": col}, "backgroundColor": f"rgba(220, 38, 38, {alpha})" if val > 0 else f"rgba(2, 132, 199, {alpha})"})
        else:
            vmin, vmax = np.min(vals_flat), max(np.max(vals_flat), np.min(vals_flat) + 0.01)
            for col in lead_cols:
                for idx, val in enumerate(sc_piv[col]):
                    if pd.notna(val):
                        alpha = round(0.10 + 0.50 * ((val - vmin) / (vmax - vmin)), 2)
                        style_cond.append({"if": {"row_index": idx, "column_id": col}, "backgroundColor": f"rgba(234, 88, 12, {alpha})"})

    mode_tag = "Lake-by-Lake" if view_mode == "lake" else "Buoy-by-Buoy"
    scorecard_title = f"GLWU Verification Scorecard ({mode_tag}) — {var} {metric} (Cycles: {cycle_label})"
    scorecard_table = dash_table.DataTable(
        data=sc_piv.to_dict("records"), columns=[{"name": c, "id": c} for c in sc_piv.columns], sort_action="native",
        style_table={"overflowX": "auto", "maxHeight": "560px", "overflowY": "auto"},
        style_header={"backgroundColor": "#0f2942", "color": "white", "fontWeight": "bold", "textAlign": "center"},
        style_cell={"padding": "8px 12px", "textAlign": "center", "fontFamily": "monospace", "fontSize": "13px", "border": "1px solid #e2e8f0"},
        style_data_conditional=style_cond,
    )

    return (
        fig_map, fig_lead, fig_ts, fig_taylor, fig_cal, fig_doodle, fig_diurnal,
        fig_sub3_box, fig_sub3_curve, fig_ww_scat, fig_ww_reg,
        scorecard_title, scorecard_table
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)
