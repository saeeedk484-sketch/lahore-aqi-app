"""
Machine Learning Based Air Quality Prediction in Lahore, Pakistan
Stage 3 - Complete hosted application & engineering analysis (Streamlit)
Run locally:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import aqi_core as core

st.set_page_config(page_title="Lahore AQI Prediction", page_icon="🌫️", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Training the model on 2019-2023 Lahore data...")
def get_art():
    return core.train_all()


art = get_art()
model, off, cols = art["model"], art["offsets"], art["columns"]

# =============================================================== TOP BAR (theme toggle)
_sp, _tg = st.columns([4, 1])
dark = _tg.toggle("🌙 Dark mode", value=False)

# =============================================================== THEME
if dark:
    bg, bg2, fg, muted, card, border = "#0e1117", "#161a23", "#e8eaed", "#9aa4b2", "#1b2030", "#2c3345"
    tmpl = "plotly_dark"
else:
    bg, bg2, fg, muted, card, border = "#ffffff", "#f3f6f9", "#16202b", "#5b6775", "#f5f8fb", "#dfe6ee"
    tmpl = "plotly_white"

st.markdown(f"""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{ background:{bg}; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background:{bg2}; }}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp li,.stApp label,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"] p,
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCheckbox"] p,
.stApp [data-testid="stExpander"] summary p, .stApp button[data-baseweb="tab"] p,
.stApp [data-testid="stToggle"] p {{ color:{fg} !important; }}
.stApp [data-testid="stCaptionContainer"] p {{ color:{muted} !important; }}
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp input {{
  background:{card} !important; color:{fg} !important; }}
.stApp [data-testid="stExpander"] {{ background:{card}; border:1px solid {border}; border-radius:10px; }}
.stApp [data-testid="stDataFrame"] {{ border:1px solid {border}; border-radius:8px; }}
[data-testid="stHeader"] button, [data-testid="stHeader"] a, [data-testid="stHeader"] svg,
[data-testid="stToolbar"] * {{ color:{fg} !important; fill:{fg} !important; opacity:1 !important; }}
.card {{ background:{card}; border:1px solid {border}; border-radius:14px; padding:16px 18px; height:100%; }}
.card h4 {{ margin:0 0 6px 0; font-size:1.02rem; }}
.card p, .card li {{ font-size:.93rem; line-height:1.5; margin:0 0 4px 0; color:{fg} !important; }}
.hero {{ padding:8px 0 4px 0; }}
.hero h1 {{ font-size:2.15rem; line-height:1.2; margin-bottom:.35rem; }}
.hero .sub {{ font-size:1.05rem; color:{muted} !important; max-width:980px; }}
.result {{ border-radius:16px; padding:22px; text-align:center; color:#fff; }}
.result .big {{ font-size:3.4rem; font-weight:800; line-height:1.05; }}
.result .cat {{ font-size:1.15rem; font-weight:600; margin-top:4px; }}
.pill {{ display:inline-block; padding:2px 10px; border-radius:999px; background:{card};
        border:1px solid {border}; font-size:.8rem; margin-right:6px; color:{fg}; }}
</style>
""", unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(template=tmpl, height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=45, b=10),
                      font=dict(color=fg), legend=dict(orientation="h", y=1.12))
    return fig


# =============================================================== 1. HERO
st.markdown("""
<div class="hero">
<h1>Machine Learning Based Air Quality Prediction in Lahore, Pakistan</h1>
<p class="sub">Lahore regularly ranks among the most polluted cities in the world, especially during the
October-February smog season. This app uses 4+ years of daily Lahore data to predict
<b>tomorrow's PM2.5 Air Quality Index (AQI)</b> from today's weather and the recent AQI trend,
so that people and planners get a one-day early warning.</p>
</div>
""", unsafe_allow_html=True)
st.markdown("")

# ---------------------------------------------------------------- About (intro & features)
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""<div class="card"><h4>🎯 The engineering problem</h4>
<p>Fine particulate matter (PM2.5) is a pollutant whose concentration is set by a balance between
<b>emissions</b> (traffic, industry, burning, heating) and <b>removal</b> (wind dilution, mixing, deposition).
Physics-based dispersion models need detailed emission data that is rarely available.
Here a data-driven model learns that balance directly from measured AQI and weather.</p></div>""",
                unsafe_allow_html=True)
with c2:
    st.markdown("""<div class="card"><h4>🧭 System boundaries</h4>
<ul><li><b>Control volume:</b> the Lahore airshed, treated as one well-mixed city-scale box</li>
<li><b>Inputs:</b> daily AQI history + daily weather (temperature, humidity, dew point, wind, pressure) + season</li>
<li><b>Output:</b> next-day AQI (PM2.5)</li>
<li><b>Not included:</b> emission inventories, rainfall, mixing-layer height, cross-border transport</li></ul></div>""",
                unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="card"><h4>🛠️ Key capabilities</h4>
<ul><li>Interactive inputs in engineering units (°C, %, km/h, hPa)</li>
<li>Live next-day AQI prediction with health category</li>
<li>Model validation: parity, residual and error-by-severity plots</li>
<li>Feature importance and sensitivity trends</li>
<li>Written interpretation using chemical-engineering principles</li></ul></div>""",
                unsafe_allow_html=True)

st.markdown("")
st.markdown(
    f"<span class='pill'>Data: Lahore daily AQI, Jun 2019 - Nov 2023</span>"
    f"<span class='pill'>Model: tuned Support Vector Regression (SVR)</span>"
    f"<span class='pill'>Test R² = {art['m_model']['R2']:.2f}</span>"
    f"<span class='pill'>Test RMSE = {art['m_model']['RMSE']:.1f} AQI</span>",
    unsafe_allow_html=True)

# =============================================================== 2a. INPUTS (main page, works on phone too)
st.markdown("---")
st.header("🎛️ Process Inputs")
st.caption("Change any value below. The prediction right under this section updates instantly.")
with st.container(border=True):
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown("**📅 Date & recent air quality (AQI, PM2.5)**")
        date_in = st.date_input("Today's date", value=dt.date.today())
        aqi_today = st.number_input("AQI today", 0, 500, 220, step=5)
        aqi_lag1 = st.number_input("AQI yesterday", 0, 500, 210, step=5)
        aqi_lag2 = st.number_input("AQI 2 days ago", 0, 500, 200, step=5)
        aqi_roll7 = st.number_input("Average AQI of last 7 days", 0, 500, 190, step=5)
    with ic2:
        st.markdown("**🌡️ Today's weather**")
        temp_c = st.slider("Average temperature (°C)", 4.0, 40.0, 14.0, 0.5)
        swing_c = st.slider("Daily temperature swing, max − min (°C)", 2.0, 25.0, 10.0, 0.5)
        rh = st.slider("Average relative humidity (%)", 20, 100, 72, 1)
    with ic3:
        st.markdown("**💨 Wind & pressure**")
        wind_kmh = st.slider("Average wind speed (km/h)", 0.0, 30.0, 4.0, 0.5)
        pres_hpa = st.slider("Average atmospheric pressure (hPa)", 970.0, 1000.0, 985.0, 0.5)
        with st.expander("Advanced (optional)"):
            st.caption("If left off, these are estimated from the values above.")
            manual = st.checkbox("Enter older AQI values manually")
            lag6 = st.number_input("AQI 6 days ago", 0, 500, 190, disabled=not manual)
            lag13 = st.number_input("AQI 13 days ago", 0, 500, 190, disabled=not manual)

inp = dict(date=date_in, aqi_today=aqi_today, aqi_lag1=aqi_lag1, aqi_lag2=aqi_lag2,
           aqi_roll7=aqi_roll7, temp_c=temp_c, swing_c=swing_c, rh=rh,
           wind_kmh=wind_kmh, pres_hpa=pres_hpa)
if manual:
    inp["aqi_lag6"], inp["aqi_lag13"] = lag6, lag13

# =============================================================== 2. LIVE PREDICTION
st.markdown("---")
st.header("📈 Live Model Prediction")
pred = core.predict(model, off, cols, inp)
cat, colour = core.aqi_category(pred)
delta = pred - aqi_today
tcat, _ = core.aqi_category(aqi_today)

r1, r2 = st.columns([1, 1.25])
with r1:
    arrow = "▲" if delta > 0 else "▼"
    st.markdown(f"""<div class="result" style="background:{colour}">
<div>Predicted AQI for tomorrow</div><div class="big">{pred:.0f}</div>
<div class="cat">{cat}</div>
<div style="margin-top:8px;opacity:.95">{arrow} {abs(delta):.0f} vs today ({aqi_today}, {tcat})</div>
</div>""", unsafe_allow_html=True)
    advice = {
        "Good": "Air quality is satisfactory. Normal outdoor activity is fine.",
        "Moderate": "Acceptable for most people; unusually sensitive people should limit long outdoor exertion.",
        "Unhealthy for Sensitive Groups": "Children, elderly and people with asthma/heart disease should reduce prolonged outdoor activity.",
        "Unhealthy": "Everyone may feel effects. Reduce outdoor exertion and wear an N95 mask outside.",
        "Very Unhealthy": "Avoid outdoor activity. Use N95 masks and keep windows closed.",
        "Hazardous": "Health emergency conditions. Stay indoors, use air purifiers if available.",
    }[cat]
    st.markdown(f"**Health note:** {advice}")
    st.caption(f"Typical model error: ±{art['m_model']['MAE']:.0f} AQI (mean absolute error on unseen test days).")
with r2:
    steps = [dict(range=[lo, hi], color=c) for lo, hi, c in
             [(0, 50, "#b9f0cf"), (50, 100, "#fbeeb0"), (100, 150, "#f9d1a8"),
              (150, 200, "#f5b5b0"), (200, 300, "#d9bfe6"), (300, 500, "#d99a9a")]]
    g = go.Figure(go.Indicator(mode="gauge+number", value=pred,
                               gauge=dict(axis=dict(range=[0, 500]), bar=dict(color=colour),
                                          steps=steps, threshold=dict(line=dict(color=fg, width=3),
                                                                      value=aqi_today)),
                               number=dict(font=dict(color=fg)),
                               title=dict(text="Tomorrow's AQI (black line = today)")))
    st.plotly_chart(style(g, 300), width="stretch")

with st.expander("See exactly what the model receives (inputs converted to the dataset's units)"):
    row = core.build_row(inp, off, cols).T
    row.columns = ["value"]
    st.dataframe(row.round(2), width="stretch", height=260)
    st.caption("Daily max/min values are completed using typical daily offsets from the training data; "
               "dew point is computed from temperature and humidity (Magnus equation).")

# =============================================================== 3. ENGINEERING ANALYSIS
st.markdown("---")
st.header("🔬 Engineering Analysis & Interpretation")
t1, t2, t3, t4 = st.tabs(["Model performance (parity)", "Residual analysis",
                          "Feature importance", "Sensitivity trends"])

y_te, p_te, base = art["y_te"], art["pred"], art["base"]
mm, mb = art["m_model"], art["m_base"]
gain = (mb["RMSE"] - mm["RMSE"]) / mb["RMSE"] * 100

# ---------------------------------------------------------------- TAB 1
with t1:
    a, b, c, d = st.columns(4)
    a.metric("R² (test)", f"{mm['R2']:.3f}", f"{mm['R2'] - mb['R2']:+.3f} vs baseline")
    b.metric("RMSE (AQI)", f"{mm['RMSE']:.1f}", f"{mm['RMSE'] - mb['RMSE']:+.1f} vs baseline", delta_color="inverse")
    c.metric("MAE (AQI)", f"{mm['MAE']:.1f}", f"{mm['MAE'] - mb['MAE']:+.1f} vs baseline", delta_color="inverse")
    d.metric("Test days", f"{len(y_te)}", f"from {art['split_date']:%d %b %Y}", delta_color="off")

    left, right = st.columns(2)
    with left:
        lim = [float(min(y_te.min(), p_te.min())) - 10, float(max(y_te.max(), p_te.max())) + 10]
        f = go.Figure()
        f.add_trace(go.Scatter(x=y_te, y=p_te, mode="markers", name="Test days",
                               marker=dict(size=6, opacity=.6, color="#0f9d8a")))
        f.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect prediction (y = x)",
                               line=dict(color="red", dash="dash")))
        f.update_layout(title="Parity plot: predicted vs actual next-day AQI",
                        xaxis_title="Actual AQI", yaxis_title="Predicted AQI")
        st.plotly_chart(style(f), width="stretch")
    with right:
        f = go.Figure()
        f.add_trace(go.Scatter(x=y_te.index, y=y_te.values, name="Actual", line=dict(width=1.6)))
        f.add_trace(go.Scatter(x=y_te.index, y=p_te, name="Predicted (SVR)", line=dict(width=1.4)))
        f.update_layout(title="Test period: actual vs predicted", yaxis_title="AQI (PM2.5)")
        st.plotly_chart(style(f), width="stretch")

    comp = pd.read_csv(Path(__file__).parent / "model_comparison.csv")
    comp = comp[comp["Model"].str.contains("tuned|baseline")].sort_values("RMSE", ascending=False)
    f = go.Figure(go.Bar(x=comp["RMSE"], y=comp["Model"], orientation="h",
                         marker_color=["#c0392b" if "baseline" in m else "#0f9d8a" for m in comp["Model"]],
                         text=comp["RMSE"].round(1), textposition="outside"))
    f.update_layout(title="Why SVR? Test RMSE of all tuned models (lower is better)", xaxis_title="RMSE (AQI)")
    st.plotly_chart(style(f, 330), width="stretch")

    st.markdown(f"""
**Interpretation.** On days the model never saw, it explains **{mm['R2']*100:.0f}%** of the variance in next-day AQI
and cuts the error by **{gain:.0f}%** compared with the naive rule *"tomorrow = today"*
(RMSE {mm['RMSE']:.1f} vs {mb['RMSE']:.1f}). The extra skill comes from the weather: it tells the model *why* the air
will get cleaner or dirtier, not just how dirty it is now. Five models were tuned and compared (bottom chart); they
finish within about 1 AQI unit of each other, which says the limit is the **information in the data**, not the algorithm.

On the parity plot the points hug the red line for ordinary days (AQI below ~200) but fall **below** it for
AQI above ~300. Severe smog episodes are caused by a sudden jump in the emission term (crop-residue burning, heating,
traffic) that is trapped by a temperature inversion. In a mass balance
$\\;V\\frac{{dC}}{{dt}} = E - Q\\,C\\;$ that is a step change in the source $E$, and no emission data is available to the model,
so it can only see the effect after it starts.
""")

# ---------------------------------------------------------------- TAB 2
with t2:
    res = y_te.values - p_te
    within = (np.abs(res) <= 25).mean() * 100
    a, b, c = st.columns(3)
    a.metric("Mean residual (bias)", f"{res.mean():+.1f} AQI")
    b.metric("Residual std. dev.", f"{res.std():.1f} AQI")
    c.metric("Days within ±25 AQI", f"{within:.0f}%")

    left, right = st.columns(2)
    with left:
        f = go.Figure(go.Histogram(x=res, nbinsx=30, marker_color="#34495e"))
        f.update_layout(title="Residual distribution (actual − predicted)", xaxis_title="Residual (AQI)",
                        yaxis_title="Days")
        st.plotly_chart(style(f), width="stretch")
    with right:
        f = go.Figure(go.Scatter(x=p_te, y=res, mode="markers",
                                 marker=dict(size=6, opacity=.6, color="#e67e22")))
        f.add_hline(y=0, line_color="red")
        f.update_layout(title="Residuals vs predicted AQI", xaxis_title="Predicted AQI",
                        yaxis_title="Residual (AQI)")
        st.plotly_chart(style(f), width="stretch")

    edges = [0, 100, 150, 200, 300, 600]
    labels = ["≤100", "101-150", "151-200", "201-300", ">300"]
    grp = pd.cut(y_te.values, edges, labels=labels)
    dfb = pd.DataFrame({"grp": grp, "bias": p_te - y_te.values, "abs": np.abs(res)}).groupby("grp", observed=True).agg(
        bias=("bias", "mean"), mae=("abs", "mean"), n=("abs", "size")).reset_index()
    f = go.Figure(go.Bar(x=dfb["grp"].astype(str), y=dfb["bias"],
                         marker_color=["#2980b9" if v >= 0 else "#c0392b" for v in dfb["bias"]],
                         text=[f"n={n}" for n in dfb["n"]], textposition="outside"))
    f.add_hline(y=0, line_color=fg)
    f.update_layout(title="Average prediction bias by actual AQI level (predicted − actual)",
                    xaxis_title="Actual next-day AQI", yaxis_title="Bias (AQI)")
    st.plotly_chart(style(f, 330), width="stretch")

    worst = dfb.iloc[-1]
    st.markdown(f"""
**Interpretation.** The residuals are centred near zero (bias {res.mean():+.1f}) and roughly bell-shaped, so the
model is not systematically over- or under-predicting overall, and about **{within:.0f}%** of days are within ±25 AQI.

Two patterns matter from an engineering view:

1. **Error grows with concentration.** The residual cloud fans out at high predicted AQI. Concentration in a box model scales as
   $C \\propto \\dfrac{{E}}{{u\\,H}}$ (emission divided by wind speed times mixing height). Because it is a *ratio* of
   variable quantities, its fluctuations are proportional to its level, so absolute errors naturally widen when AQI is high.
2. **Severe days are under-predicted.** For actual AQI above 300 the mean bias is **{worst['bias']:+.0f}**
   (bottom chart). The model is conservative and "regresses toward the mean" when it meets extreme events that are rare in the
   training data. **Practical consequence:** treat a prediction in the "Very Unhealthy" range as a *minimum* estimate.
""")

# ---------------------------------------------------------------- TAB 3
with t3:
    imp = art["importance"].copy()
    top = imp.head(12).iloc[::-1]
    grp_imp = imp.groupby("group")["importance"].sum().clip(lower=0).sort_values()

    left, right = st.columns(2)
    with left:
        f = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h",
                             error_x=dict(type="data", array=top["std"]), marker_color="#16a085"))
        f.update_layout(title="Top 12 features (permutation importance)",
                        xaxis_title="Increase in test RMSE when feature is shuffled (AQI)")
        st.plotly_chart(style(f, 430), width="stretch")
    with right:
        f = go.Figure(go.Bar(x=grp_imp.values, y=grp_imp.index, orientation="h", marker_color="#8e44ad"))
        f.update_layout(title="Importance grouped by physical driver",
                        xaxis_title="Summed importance (AQI RMSE increase)")
        st.plotly_chart(style(f, 430), width="stretch")

    t3names = ", ".join(f"`{n}`" for n in imp.head(3)["feature"])
    st.markdown(f"""
**How to read it.** Permutation importance shuffles one feature at a time on unseen test data and measures how much the
prediction error worsens. A bigger bar means the model relies on that input more. Most important here: {t3names}.

**Interpretation (physical drivers):**
- **AQI history (persistence) dominates.** A city airshed behaves like a stirred tank with residence time
  $\\tau = V/Q$. Without new emissions, concentration decays as $C(t)=C_0\\,e^{{-t/\\tau}}$, so pollution cannot vanish overnight;
  today's level strongly sets tomorrow's. This is the same reason the outlet of a CSTR depends on its current contents.
- **Wind speed is the main weather lever.** Wind sets the ventilation flow $Q = u\\,W\\,H$ that flushes pollutants out of the box.
  Higher wind means more dilution and lower PM2.5.
- **Season (month) is a proxy for emissions and mixing.** Winter brings heating and crop-residue burning (more emission)
  together with shallow mixing layers (less volume), a double penalty that the model picks up through the calendar features.
- **Dew point / humidity** relate to fog and secondary aerosol formation (moisture-assisted conversion of gases such as
  NH₃, NOₓ and SO₂ into particles), a chemistry effect that keeps winter smog dense.
- Pressure and temperature matter less once season and wind are known, because they largely repeat the seasonal signal
  (they are correlated with it), so their importance is shared and can look smaller.
""")

# ---------------------------------------------------------------- TAB 4
with t4:
    st.caption("All other inputs are held at the values you set in the Process Inputs section. The orange dot is your current setting.")
    sweeps = [
        ("wind_kmh", "Wind speed (km/h)", np.linspace(0, 30, 31), wind_kmh),
        ("temp_c", "Average temperature (°C)", np.linspace(4, 38, 35), temp_c),
        ("rh", "Relative humidity (%)", np.linspace(20, 100, 33), rh),
        ("pres_hpa", "Atmospheric pressure (hPa)", np.linspace(970, 1000, 31), pres_hpa),
    ]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s[1] for s in sweeps], vertical_spacing=.17)
    sens = {}
    for i, (key, lab, xs, cur) in enumerate(sweeps):
        ys = core.sweep(model, off, cols, inp, key, xs)
        sens[key] = (xs[0], xs[-1], ys[0], ys[-1])
        r, c = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=3, color="#0f9d8a"),
                                 showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(x=[cur], y=[pred], mode="markers", marker=dict(size=11, color="#e67e22"),
                                 showlegend=False), row=r, col=c)
        fig.update_xaxes(title_text=lab, row=r, col=c)
        fig.update_yaxes(title_text="Predicted AQI", row=r, col=c)
    st.plotly_chart(style(fig, 620), width="stretch")

    def sent(key, name, unit):
        x0, x1, y0, y1 = sens[key]
        return (f"- **{name}:** moving from {x0:.0f} to {x1:.0f} {unit} changes the predicted AQI from "
                f"**{y0:.0f}** to **{y1:.0f}** ({y1 - y0:+.0f}).")

    st.markdown("**What the model says for your current scenario:**")
    st.markdown("\n".join([sent("wind_kmh", "Wind", "km/h"), sent("temp_c", "Temperature", "°C"),
                           sent("rh", "Humidity", "%"), sent("pres_hpa", "Pressure", "hPa")]))
    st.markdown("""
**Interpretation (chemical-engineering view):**
- **Wind ↓ AQI.** In the steady-state box model $C_{ss}=\\dfrac{E}{u\\,W\\,H + k\\,V}$ concentration falls as wind speed $u$
  rises, because more clean air flushes the airshed. Calm air means stagnation, so the curve is steepest at low wind speeds.
- **Temperature ↓ AQI.** Cold air is denser and forms strong near-surface inversions (shallow mixing height $H$),
  squeezing the same emissions into a smaller volume. Cold weather also increases emissions (heating, burning) and
  favours particle formation from semi-volatile species such as ammonium nitrate.
- **Humidity.** High moisture promotes hygroscopic particle growth and aqueous-phase formation of secondary aerosol; it
  also accompanies winter fog. Rain would remove particles (wet scavenging), but rainfall is not in this dataset, so
  that cleansing effect cannot appear here.
- **Pressure.** Higher pressure means sinking, stagnant air (subsidence) that suppresses vertical mixing and traps
  pollutants near the ground. Part of this trend also reflects the seasonal cycle, so it should be read as an association,
  not as pure cause and effect.
""")

# =============================================================== 4. TAKEAWAYS
st.markdown("---")
st.header("✅ Key Takeaways & Limitations")
k1, k2 = st.columns(2)
with k1:
    st.markdown(f"""<div class="card"><h4>What the model tells us</h4>
<ul><li>Next-day AQI is predicted with R² = {mm['R2']:.2f} and an average error of about {mm['MAE']:.0f} AQI.</li>
<li>Persistence plus wind and season explain most of the skill, in line with a well-mixed box with a finite residence time.</li>
<li>Weather lowers error by about {gain:.0f}% compared with the "tomorrow = today" rule.</li></ul></div>""",
                unsafe_allow_html=True)
with k2:
    st.markdown("""<div class="card"><h4>Limitations & next steps</h4>
<ul><li>Extreme smog days (AQI > 300) are under-predicted; use such outputs as a lower bound.</li>
<li>Daily, city-level data only: no emission, rainfall, mixing-height or fire-count inputs.</li>
<li>Only about 1,270 usable days; adding more years or hourly data would help.</li>
<li>Next steps: add satellite fire counts, boundary-layer height and rainfall; try sequence models (LSTM).</li></ul></div>""",
                unsafe_allow_html=True)

st.caption("Machine Learning course project · Chemical Engineering · Data: Lahore daily AQI & weather (2019-2023). "
           "Model: Support Vector Regression, chronological 80/20 train-test split.")
