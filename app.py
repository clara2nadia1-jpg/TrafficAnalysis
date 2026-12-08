import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Madrid Traffic Dashboard", layout="wide")
D = Path(os.environ.get("MTD_DASH", "dashboard_data"))
LABELS = ["Light", "Medium", "Heavy"]
DOW = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
NEW_MAP = hasattr(px, "scatter_map")


@st.cache_data(show_spinner=False)
def load():
    return dict(
        sensors=pd.read_csv(D / "sensors.csv"),
        daily=pd.read_parquet(D / "daily.parquet"),
        prof=pd.read_parquet(D / "profile_daytype.parquet"),
        dow=pd.read_parquet(D / "dow_hour.parquet"),
        alt=pd.read_parquet(D / "alternatives.parquet"),
        pred=pd.read_parquet(D / "pred_test.parquet"),
        metrics=json.loads((D / "metrics.json").read_text()),
        imp=pd.read_csv(D / "feature_importance.csv"),
        cprof=pd.read_csv(D / "cluster_profiles.csv"),
        csum=pd.read_csv(D / "cluster_summary.csv"),
        dead=pd.read_csv(D / "dead_runs.csv", parse_dates=["run_start", "run_end"]),
    )


def style_map(fig, lat, lon, zoom=11):
    if NEW_MAP:
        fig.update_layout(map_style="carto-positron", map_center=dict(lat=lat, lon=lon), map_zoom=zoom)
    else:
        fig.update_layout(mapbox_style="carto-positron", mapbox_center=dict(lat=lat, lon=lon), mapbox_zoom=zoom)
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=520)
    return fig


def scatter_map(df, **kw):
    f = px.scatter_map if NEW_MAP else px.scatter_mapbox
    return f(df, lat="latitude", lon="longitude", **kw)


def line_trace(lat, lon, **kw):
    return (go.Scattermap if NEW_MAP else go.Scattermapbox)(lat=lat, lon=lon, **kw)


try:
    data = load()
except Exception as e:
    st.error(f"Data dashboard belum lengkap di '{D}'. Jalankan notebook sampai bagian 9 dulu.\n\n{e}")
    st.stop()

sensors, daily, prof, dow, alt = data["sensors"], data["daily"], data["prof"], data["dow"], data["alt"]
sensors["label"] = sensors["id"].astype(str) + " — " + sensors["name"].fillna("(tanpa nama)")
lab = dict(zip(sensors["id"], sensors["label"]))
lat0, lon0 = sensors["latitude"].mean(), sensors["longitude"].mean()

page = st.sidebar.radio("Halaman", ["1. Hotspot & alternatif", "2. Prediksi kepadatan", "3. Performa model",
                                    "4. Klaster sensor", "5. Anomali & sensor mati"])
st.title("Madrid Traffic Analysis and Prediction")

# ---------------------------------------------------------------- 1
if page.startswith("1"):
    st.sidebar.header("Filter")
    ukuran = st.sidebar.radio("Ukuran", ["Rata-rata intensitas", "Intensitas jam puncak", "Intensitas per lajur"])
    day_types = sorted(daily["day_type"].dropna().unique())
    dsel = st.sidebar.multiselect("Tipe hari", day_types, default=day_types)
    dmin, dmax = daily["date"].min().date(), daily["date"].max().date()
    rng = st.sidebar.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)
    hws = sorted(sensors["highway"].dropna().unique())
    hsel = st.sidebar.multiselect("Kelas jalan", hws, default=hws)
    if len(rng) != 2:
        st.info("Pilih tanggal awal dan akhir."); st.stop()

    d = daily[daily["day_type"].isin(dsel) & (daily["date"].dt.date >= rng[0]) & (daily["date"].dt.date <= rng[1])]
    g = (d.assign(w=d["mean_int"] * d["n_hours"]).groupby("id")
          .agg(w=("w", "sum"), n=("n_hours", "sum"), peak=("peak_int", "mean")).reset_index())
    g["mean"] = g["w"] / g["n"].clip(lower=1)
    g = g.merge(sensors[sensors["active"]][["id", "label", "name", "highway", "lanes", "latitude", "longitude"]], on="id")
    g["per_lane"] = g["mean"] / g["lanes"]
    g = g[g["highway"].isin(hsel)]
    col = {"Rata-rata intensitas": "mean", "Intensitas jam puncak": "peak", "Intensitas per lajur": "per_lane"}[ukuran]
    if g.empty:
        st.warning("Tidak ada data untuk filter ini."); st.stop()
    top10 = g.sort_values(col, ascending=False).head(10)

    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.subheader("Top 10 sensor")
        fig = px.bar(top10.iloc[::-1], x=col, y="label", orientation="h")
        fig.update_layout(height=420, yaxis_title=None, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(top10[["id", "name", "highway", "lanes", "mean", "peak", "per_lane"]].round(1), hide_index=True)
    with c2:
        st.subheader("Peta sensor")
        fig = scatter_map(g, color=col, size=np.clip(g[col], 1, None), size_max=18, hover_name="label",
                          color_continuous_scale="YlOrRd")
        st.plotly_chart(style_map(fig, lat0, lon0), width="stretch")

    st.subheader("Heatmap")
    h1, h2 = st.columns(2)
    p = prof[prof["id"].isin(top10["id"]) & prof["day_type"].isin(dsel)].groupby(["id", "hour"])["mean_int"].mean().unstack()
    p.index = [lab.get(i, i) for i in p.index]
    h1.plotly_chart(px.imshow(p, aspect="auto", color_continuous_scale="YlOrRd", title="Sensor (top 10) × jam"), width="stretch")
    hm = dow[dow["id"].isin(top10["id"])].groupby(["dow", "hour"])["mean_int"].mean().unstack()
    hm.index = [DOW[int(i)] for i in hm.index]
    h2.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd", title="Hari dalam seminggu × jam"), width="stretch")

    st.subheader("Perbandingan profil 24 jam antar tipe hari")
    sid_p = st.selectbox("Sensor", top10["id"], format_func=lambda i: lab.get(i, i), key="prof_sensor")
    pp = prof[prof["id"] == sid_p]
    st.plotly_chart(px.line(pp, x="hour", y="mean_int", color="day_type", markers=True), width="stretch")

    st.subheader("Alternatif lokasi untuk hotspot")
    a1, a2, a3 = st.columns(3)
    hid = a1.selectbox("Hotspot", top10["id"], format_func=lambda i: lab.get(i, i), key="hot_sensor")
    sub = alt[alt["hotspot_id"] == hid]
    if sub.empty:
        st.info("Sensor ini tidak punya sel berlabel Heavy dengan alternatif yang memenuhi syarat.")
    else:
        dtv = a2.selectbox("Tipe hari", sorted(sub["day_type"].unique()))
        sub = sub[sub["day_type"] == dtv]
        hr = a3.selectbox("Jam", sorted(sub["hour"].unique()))
        sub = sub[sub["hour"] == hr].sort_values("alt_rank")
        st.dataframe(sub[["alt_rank", "alt_id", "alt_name", "alt_highway", "dist_m", "ff_time_min", "hotspot_ipl", "alt_ipl",
                          "ipl_ratio", "alt_label"]].round(2), hide_index=True)
        fig = go.Figure()
        for _, r in sub.iterrows():
            fig.add_trace(line_trace([r["hotspot_lat"], r["alt_lat"]], [r["hotspot_lon"], r["alt_lon"]], mode="lines",
                                     line=dict(width=3, color="green"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(line_trace(sub["alt_lat"], sub["alt_lon"], mode="markers+text", marker=dict(size=12, color="green"),
                                 text=sub["alt_rank"].astype(str), name="alternatif"))
        r0 = sub.iloc[0]
        fig.add_trace(line_trace([r0["hotspot_lat"]], [r0["hotspot_lon"]], mode="markers", marker=dict(size=16, color="red"), name="hotspot"))
        st.plotly_chart(style_map(fig, r0["hotspot_lat"], r0["hotspot_lon"], 14), width="stretch")

# ---------------------------------------------------------------- 2
elif page.startswith("2"):
    pred = data["pred"]
    st.subheader("Prediksi kelas kepadatan 1 jam ke depan (data uji)")
    sid = st.selectbox("Sensor", sorted(pred["id"].unique()), format_func=lambda i: lab.get(i, i))
    ps = pred[pred["id"] == sid].copy()
    ps["ts"] = pd.to_datetime(ps["ts"])
    when = st.selectbox("Waktu (jam target)", ps["ts"].dt.strftime("%Y-%m-%d %H:%M").tolist())
    r = ps[ps["ts"].dt.strftime("%Y-%m-%d %H:%M") == when].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediksi (Random Forest)", LABELS[int(r["pred"])])
    c2.metric("Aktual", LABELS[int(r["actual"])])
    c3.metric("Baseline pekan lalu", LABELS[int(r["baseline"])])
    pr = pd.DataFrame({"kelas": LABELS, "probabilitas": [r["p_light"], r["p_medium"], r["p_heavy"]]})
    st.plotly_chart(px.bar(pr, x="kelas", y="probabilitas", range_y=[0, 1]), width="stretch")
    acc = (ps["pred"] == ps["actual"]).mean()
    st.caption(f"Akurasi sensor ini pada sampel data uji: {acc:.1%} ({len(ps)} jam)")

# ---------------------------------------------------------------- 3
elif page.startswith("3"):
    m = data["metrics"]
    st.subheader("Performa model di data uji")
    tab = pd.DataFrame({k: {"macro-F1": v["macro_f1"], "macro-precision": v["macro_precision"],
                            "macro-recall": v["macro_recall"], "accuracy": v["accuracy"]} for k, v in m["models"].items()}).T.round(4)
    st.dataframe(tab.sort_values("macro-F1", ascending=False))
    name = st.selectbox("Confusion matrix model", list(m["models"]), index=list(m["models"]).index("Random Forest"))
    cm = np.array(m["models"][name]["confusion"])
    fig = px.imshow(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), x=LABELS, y=LABELS, text_auto=".2f",
                    color_continuous_scale="Blues", zmin=0, zmax=1, labels=dict(x="prediksi", y="aktual"))
    st.plotly_chart(fig, width="stretch")
    imp = data["imp"]
    mn = st.selectbox("Feature importance model", sorted(imp["model"].unique()))
    st.plotly_chart(px.bar(imp[imp["model"] == mn].sort_values("importance"), x="importance", y="feature", orientation="h"),
                    width="stretch")

# ---------------------------------------------------------------- 4
elif page.startswith("4"):
    st.subheader("Klaster sensor berdasarkan pola intensitas harian")
    sc = sensors.dropna(subset=["cluster"]).copy()
    sc["cluster"] = sc["cluster"].astype(int)
    pick = st.selectbox("Sorot klaster", ["Semua"] + sorted(sc["cluster"].unique().tolist()))
    sc["tampil"] = sc["cluster"].astype(str)
    if pick != "Semua":
        sc["tampil"] = np.where(sc["cluster"] == pick, f"klaster {pick}", "lainnya")
    fig = scatter_map(sc, color="tampil", hover_name="label", size_max=14,
                      size=np.where(sc["tampil"] == "lainnya", 6, 12))
    st.plotly_chart(style_map(fig, lat0, lon0), width="stretch")
    cp = data["cprof"]
    if pick != "Semua":
        cp = cp[cp["cluster"] == pick]
    cp = cp.assign(cluster=cp["cluster"].astype(str))
    st.plotly_chart(px.line(cp, x="hour", y="z", color="cluster", facet_col="group", title="Profil rata-rata klaster (z-score)"),
                    width="stretch")
    st.dataframe(data["csum"], hide_index=True)
    st.dataframe(pd.crosstab(sc["cluster"], sc["highway"]))

# ---------------------------------------------------------------- 5
else:
    st.subheader("Anomali intensitas dan sensor mati")
    ids = sensors[sensors["active"]]["id"].tolist() or sensors["id"].tolist()
    sid = st.selectbox("Sensor", ids, format_func=lambda i: lab.get(i, i))
    s = pd.read_parquet(D / "anomaly_scores.parquet", filters=[("id", "=", int(sid))])
    s["ts"] = pd.to_datetime(s["ts"])
    d0, d1 = s["ts"].min().date(), s["ts"].max().date()
    default_start = max(d0, (s["ts"].max() - pd.Timedelta(days=60)).date())
    rng = st.date_input("Rentang tanggal", (default_start, d1), min_value=d0, max_value=d1)
    if len(rng) == 2:
        w = s[(s["ts"].dt.date >= rng[0]) & (s["ts"].dt.date <= rng[1])].sort_values("ts")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w["ts"], y=w["intensity_clean"], mode="lines", name="intensitas"))
        fig.add_trace(go.Scatter(x=w["ts"], y=w["med"], mode="lines", name="median jam-seminggu", line=dict(dash="dot")))
        an = w[w["is_anomaly"] == 1]
        fig.add_trace(go.Scatter(x=an["ts"], y=an["intensity_clean"], mode="markers", name="tidak biasa", marker=dict(color="red", size=7)))
        st.plotly_chart(fig, width="stretch")
        st.write(f"Jam tidak biasa pada rentang ini: **{len(an)}** dari {len(w)} jam")
        st.dataframe(an.sort_values("score", ascending=False).head(20)[["ts", "intensity_clean", "med", "score"]].round(2), hide_index=True)
    dd = data["dead"][data["dead"]["id"] == sid]
    st.markdown("**Periode sensor mati** (nol berurutan)")
    st.dataframe(dd if len(dd) else pd.DataFrame({"info": ["tidak ada"]}), hide_index=True)
