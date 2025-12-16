# clustering.py
"""
Clustering Dashboard - clustering.py
Auto-loads dataset.csv from the same folder (so place your raw CSV as 'dataset.csv')
Modern, interactive Streamlit dashboard with:
 - feature selection
 - Robust scaling
 - KMeans, Agglomerative, DBSCAN
 - PCA 2D (Plotly)
 - 3D interactive scatter
 - Heatmap correlation
 - Silhouette score, cluster profiling
 - Download CSV hasil clustering

How to run (in project folder):
1) pip install -r requirements.txt  (or pip install streamlit pandas numpy scikit-learn plotly matplotlib seaborn)
2) streamlit run clustering.py

"""

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances_argmin_min
import plotly.express as px
import plotly.graph_objects as go

# ---------------------- Page config & styling ----------------------
st.set_page_config(page_title="Clustering Dashboard", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .card { background: linear-gradient(180deg,#ffffff 0%,#f7fbff 100%); padding:16px; border-radius:12px; box-shadow:0 6px 18px rgba(14,30,37,0.08); }
    .title {font-size:22px; font-weight:700}
    .muted {color:#6b7280}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------- Helpers ----------------------
@st.cache_data
def load_local_csv(path="dataset.csv"):
    """Load dataset.csv from same folder. Raises FileNotFoundError if not present."""
    df = pd.read_csv(path)
    return df

@st.cache_data
def example_dataset(n=500, seed=42):
    np.random.seed(seed)
    price = np.abs(np.random.normal(1000, 250, n)).round()
    low = (price - np.abs(np.random.normal(10, 30, n))).round()
    high = (price + np.abs(np.random.normal(10, 30, n))).round()
    close = (price + np.random.randint(-20, 20, n)).round()
    diff = close - price
    volume = np.abs(np.random.lognormal(mean=12, sigma=2, size=n)).astype(int)
    value = (volume * close).astype(int)
    freq = np.random.poisson(300, size=n).astype(int)
    df = pd.DataFrame({
        'Tertinggi': high,
        'Terendah': low,
        'Penutupan': close,
        'Selisih': diff,
        'Volume': volume,
        'Nilai': value,
        'Frekuensi': freq,
    })
    return df

@st.cache_data
def robust_scale(df, features):
    X = df[features].fillna(0).astype(float)
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)
    cols = [f + '_scaled' for f in features]
    return pd.DataFrame(Xs, columns=cols), scaler

@st.cache_data
def compute_pca(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    pcs = pca.fit_transform(X)
    return pcs, pca.explained_variance_ratio_

def run_clustering(X, algorithm, K=5, eps=0.5, min_samples=5, linkage='ward'):
    if algorithm == 'KMeans':
        model = KMeans(n_clusters=K, n_init=10, random_state=42)
        labels = model.fit_predict(X)
        centroids = model.cluster_centers_
    elif algorithm == 'Agglomerative':
        model = AgglomerativeClustering(n_clusters=K, linkage=linkage)
        labels = model.fit_predict(X)
        # compute centroids in scaled space
        centroids = np.vstack([X[labels==i].mean(axis=0) for i in range(len(np.unique(labels)))])
    else:  # DBSCAN
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        unique = [u for u in np.unique(labels) if u != -1]
        centroids = np.vstack([X[labels==i].mean(axis=0) for i in unique]) if len(unique)>0 else None
    return labels, centroids

def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8')
def cluster_summary(df, selected):
    summary = df.groupby('Klaster')[selected].mean()
    return summary

def interpret_cluster(means):
    text = []
    if means.get('Volume',0) > means.mean():
        text.append("aktivitas perdagangan tinggi")
    if means.get('Frekuensi',0) > means.mean():
        text.append("frekuensi transaksi tinggi")
    if abs(means.get('Selisih',0)) > abs(means.mean()):
        text.append("volatilitas harga tinggi")
    if len(text)==0:
        return "pergerakan relatif stabil dan kurang aktif"
    return ", ".join(text)


# ---------------------- Sidebar controls ----------------------
st.sidebar.title('Kontrol Dashboard')
# Informasi dataset & tujuan
st.sidebar.markdown("### 📄 Informasi Dataset")
st.sidebar.markdown("**Dataset yang dipakai:** dataset.csv")
st.sidebar.markdown("**Tujuan:** Melakukan segmentasi pasar saham berdasarkan aktivitas perdagangan dan dinamika harga harian.")

st.sidebar.markdown('---')
st.sidebar.subheader('Algoritma & parameter')
st.sidebar.subheader("Skenario Fitur")

skenario = st.sidebar.selectbox(
    "Pilih skenario analisis",
    [
        "Skenario 1 – Aktivitas Perdagangan",
        "Skenario 2 – Harga & Volatilitas",
        "Skenario 3 – Semua Fitur"
    ]
)
algorithm = st.sidebar.selectbox('Algoritma', ['KMeans','Agglomerative','DBSCAN'])
K = st.sidebar.slider('Jumlah klaster (K)', 2, 12, 5) if algorithm in ['KMeans','Agglomerative'] else None
#linkage = st.sidebar.selectbox('Linkage (Agglomerative)', ['ward','complete','average','single']) if algorithm=='Agglomerative' else None

eps = st.sidebar.number_input('DBSCAN eps', min_value=0.01, max_value=10.0, value=0.5, step=0.01) if algorithm=='DBSCAN' else None
min_samples = st.sidebar.slider('DBSCAN min_samples', 1, 50, 5) if algorithm=='DBSCAN' else None

st.sidebar.markdown('---')
st.sidebar.subheader('Visualisasi')
show_pca = st.sidebar.checkbox('PCA 2D (Plotly)', value=True)
show_3d = st.sidebar.checkbox('Scatter 3D', value=True)


st.sidebar.markdown('---')
run_button = st.sidebar.button('Jalankan Clustering')

# ---------------------- Main layout ----------------------
# ---------------------- Judul Tengah ----------------------
st.markdown(
    """
    <h1 style='text-align: center; font-size: 38px;'>
        📊 Clustering Dashboard
    </h1>
    """,
    unsafe_allow_html=True
)

# Optional subtitle (boleh dihapus atau diubah)
st.markdown(
    """
    <p style='text-align: center; color: #6b7280; font-size: 16px;'>
        Analisis pengelompokkan pada dataset saham Bursa Efek Indonesia
    </p>
    """,
    unsafe_allow_html=True
)

# Load dataset (auto)
try:
    df = load_local_csv("dataset.csv")
    st.success("dataset.csv berhasil dimuat.")
except FileNotFoundError:
    st.error("dataset.csv tidak ditemukan. Pastikan file berada pada folder yang sama dengan clustering.py")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat dataset.csv: {e}")
    st.stop()


# Feature selection
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) < 2:
    st.error('Tidak ditemukan cukup kolom numerik pada dataset. Periksa isi CSV.')
    st.stop()

with st.expander('Kolom numerik terdeteksi (klik untuk lihat)'):
    st.write(numeric_cols)

# default features preferred
preferred = ['Tertinggi','Terendah','Penutupan','Selisih','Volume','Nilai','Frekuensi']
fitur_skenario_1 = ['Volume', 'Nilai', 'Frekuensi']
fitur_skenario_2 = ['Tertinggi', 'Penutupan', 'Selisih']
fitur_skenario_3 = ['Tertinggi','Penutupan','Selisih','Volume','Nilai','Frekuensi']
default_selected = [c for c in preferred if c in numeric_cols]
#selected = st.multiselect('Pilih fitur numerik untuk clustering (minimal 2)', numeric_cols, default=default_selected)
if skenario == "Skenario 1 – Aktivitas Perdagangan":
    selected = [f for f in fitur_skenario_1 if f in numeric_cols]

elif skenario == "Skenario 2 – Harga & Volatilitas":
    selected = [f for f in fitur_skenario_2 if f in numeric_cols]

else:
    selected = [f for f in fitur_skenario_3 if f in numeric_cols]

st.markdown(f"**Fitur aktif:** {', '.join(selected)}")


# scale features
X_scaled_df, scaler = robust_scale(df, selected)
X_scaled = X_scaled_df.values

# run clustering when pressed
if run_button:
    if len(selected) < 2:
        st.error('Tidak dapat menjalankan clustering: pilih minimal 2 fitur.')
    else:
        with st.spinner('Menjalankan clustering...'):
            labels, centroids = run_clustering(
    X_scaled,
    algorithm,
    K=K if K is not None else 5,
    eps=eps if eps is not None else 0.5,
    min_samples=min_samples if min_samples is not None else 5,
    linkage='ward'       # default linkage
)

            df_result = df.copy()
            df_result['Klaster'] = labels
            df_result['Algoritma'] = algorithm
            df_result['Skenario'] = skenario


            # silhouette
            try:
                unique_labels = set(labels)
                if len(unique_labels) <= 1 or (len(unique_labels) == 2 and -1 in unique_labels):
                    sil = np.nan
                else:
                    if -1 in labels:
                        mask = labels != -1
                        sil = silhouette_score(X_scaled[mask], labels[mask])
                    else:
                        sil = silhouette_score(X_scaled, labels)
            except Exception:
                sil = np.nan

            # summary cards
            st.markdown('<div class="card">', unsafe_allow_html=True)
            c1,c2,c3,c4 = st.columns([2,2,2,3])
            with c1:
                st.markdown('<div class="title">Algoritma</div>', unsafe_allow_html=True)
                st.write(algorithm)
            with c2:
                st.markdown('<div class="title">Jumlah klaster (unik)</div>', unsafe_allow_html=True)
                st.write(len(set(labels)))
            with c3:
                st.markdown('<div class="title">Silhouette score</div>', unsafe_allow_html=True)
                st.write('%.4f' % sil if not np.isnan(sil) else 'N/A')
            with c4:
                st.markdown('<div class="title">Baris dataset</div>', unsafe_allow_html=True)
                st.write(f"{df_result.shape[0]:,}")
            st.markdown('---')
            st.info(f"""
Algoritma : {algorithm}  
Skenario  : {skenario}  
Fitur     : {', '.join(selected)}
""")

            tabs = st.tabs([
    "Ringkasan Insight",
    "Data",
    "PCA 2D",
    "3D Scatter",
    "Distribusi Fitur",
    "Radar Klaster",
    "Profil Klaster",
    "Evaluasi & Export"
])

    # =========================
    # TAB 0 — RINGKASAN INSIGHT
    # =========================
    with tabs[0]:
        st.subheader("Executive Summary Segmentasi Saham")

        jumlah_klaster = len(set(labels))
        klaster_aktif = df_result.groupby('Klaster')['Volume'].mean().idxmax()
        klaster_volatil = df_result.groupby('Klaster')['Selisih'].mean().abs().idxmax()

        st.markdown(f"""
        **Hasil utama dari analisis clustering:**
        - Jumlah klaster terbentuk: **{jumlah_klaster}**
        - Klaster dengan aktivitas perdagangan tertinggi: **Klaster {klaster_aktif}**
        - Klaster dengan volatilitas harga tertinggi: **Klaster {klaster_volatil}**

        **Interpretasi pasar saham:**
        - Klaster dengan volume & frekuensi tinggi cenderung cocok untuk **trader jangka pendek**
        - Klaster dengan pergerakan harga stabil lebih cocok untuk **investor jangka panjang**
        - Klaster volatil berpotensi memberikan **return tinggi dengan risiko tinggi**
        """)

    # =================
    # TAB 1 — DATA
    # =================
    with tabs[1]:
        st.subheader("Dataset & Hasil Clustering")
        st.dataframe(df_result.head(500))
        st.download_button(
            "Download hasil clustering (CSV)",
            df_to_csv_bytes(df_result),
            file_name="hasil_clustering.csv"
        )

    # =================
    # TAB 2 — PCA 2D
    # =================
    with tabs[2]:
        st.subheader("Visualisasi PCA 2D")

        pcs, var = compute_pca(X_scaled, n_components=2)
        pca_df = pd.DataFrame(pcs, columns=["PC1", "PC2"])
        pca_df["Klaster"] = labels
        pca_df["Index"] = df_result.index.astype(str)

        if show_pca:
            fig = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color="Klaster",
                hover_data=["Index"],
                title=f"Explained Variance — PC1: {var[0]*100:.1f}%, PC2: {var[1]*100:.1f}%"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("PCA 2D dinonaktifkan melalui sidebar.")

    # =====================
    # TAB 3 — SCATTER 3D
    # =====================
    with tabs[3]:
        st.subheader("Scatter 3D Berdasarkan Fitur Asli")

        x3 = st.selectbox("Sumbu X", selected, index=0)
        y3 = st.selectbox("Sumbu Y", selected, index=1)
        z3 = st.selectbox("Sumbu Z", selected, index=2 if len(selected) > 2 else 0)

        if show_3d:
            fig3d = px.scatter_3d(
                df_result,
                x=x3,
                y=y3,
                z=z3,
                color="Klaster",
                hover_name=df_result.index.astype(str),
                height=700
            )
            st.plotly_chart(fig3d, use_container_width=True)
        else:
            st.info("Scatter 3D dinonaktifkan melalui sidebar.")

    # =========================
    # TAB 4 — DISTRIBUSI FITUR
    # =========================
    with tabs[4]:
        st.subheader("Distribusi Fitur per Klaster")

        fitur = st.selectbox("Pilih fitur numerik", selected)
        fig = px.box(
            df_result,
            x="Klaster",
            y=fitur,
            points="all",
            title=f"Distribusi {fitur} pada tiap klaster"
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================
    # TAB 5 — RADAR KLASTER
    # =========================
    with tabs[5]:
        st.subheader("Radar Karakteristik Klaster")

        summary = df_result.groupby("Klaster")[selected].mean()
        summary_norm = (summary - summary.min()) / (summary.max() - summary.min())

        fig = go.Figure()
        for k in summary_norm.index:
            fig.add_trace(go.Scatterpolar(
                r=summary_norm.loc[k].values,
                theta=summary_norm.columns,
                fill="toself",
                name=f"Klaster {k}"
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1])),
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)

    # =========================
    # TAB 6 — PROFIL KLASTER
    # =========================
    with tabs[6]:
        st.subheader("Profil & Interpretasi Klaster")

        profile = df_result.groupby("Klaster")[selected].agg(["mean", "median", "count"])
        profile.columns = ["_".join(col) for col in profile.columns]
        st.dataframe(profile)

        st.markdown("### Interpretasi Naratif")
        for k in sorted(df_result["Klaster"].unique()):
            subset = df_result[df_result["Klaster"] == k]
            means = subset[selected].mean()

            narasi = []
            if "Volume" in means and means["Volume"] > df_result["Volume"].mean():
                narasi.append("aktivitas perdagangan tinggi")
            if "Frekuensi" in means and means["Frekuensi"] > df_result["Frekuensi"].mean():
                narasi.append("frekuensi transaksi tinggi")
            if "Selisih" in means and abs(means["Selisih"]) > abs(df_result["Selisih"].mean()):
                narasi.append("volatilitas harga tinggi")

            deskripsi = ", ".join(narasi) if narasi else "pergerakan relatif stabil dan kurang aktif"

            st.markdown(f"""
            **Klaster {k}**  
            Jumlah saham: {len(subset)}  
            Karakter utama: **{deskripsi}**  
            """)

    # =========================
    # TAB 7 — EVALUASI & EXPORT
    # =========================
    with tabs[7]:
        sil_text = f"{sil:.4f}" if not np.isnan(sil) else "N/A"

        st.markdown(f"""
**Algoritma:** {algorithm}  
**Skenario:** {skenario}  
**Silhouette Score:** {sil_text}
""")

        st.subheader("Evaluasi Hasil Clustering")

        st.markdown("Distribusi jumlah anggota per klaster")
        counts = df_result["Klaster"].value_counts().sort_index()
        st.bar_chart(counts)

        st.markdown("Silhouette Score")
        st.write(f"{sil:.4f}" if not np.isnan(sil) else "N/A")

        st.markdown("Centroid (ruang fitur ter-skala)")
        if centroids is not None:
            cent_df = pd.DataFrame(centroids, columns=X_scaled_df.columns)
            st.dataframe(cent_df)
        else:
            st.write("Centroid tidak tersedia (DBSCAN / klaster kosong).")


    st.markdown('</div>', unsafe_allow_html=True)
    st.success('Clustering selesai ✅')

else:
    st.info('Siapkan parameter di sidebar lalu tekan tombol "Jalankan Clustering".')
