"""Deteksi Gangguan Bearing Motor dari Suara - Matematika 3 (D4 Teknik Elektronika)
Jalankan: streamlit run app.py
Pipeline: Audio -> segmentasi -> window Hann -> FFT -> fitur -> seleksi fitur -> bandingkan model -> prediksi
"""
import glob, io, os, time
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from scipy.io import wavfile
from scipy.signal import resample_poly, butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit, cross_validate,
)
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score

st.set_page_config(page_title="Deteksi Gangguan Bearing", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 2rem; }
    .katex-display { overflow-x: auto; overflow-y: hidden; max-width: 100%; padding: 0.25rem 0; }
    [data-testid="stMetricLabel"] > div { white-space: normal !important; line-height: 1.25; }
    [data-testid="stMetricValue"] { font-size: clamp(1.1rem, 1.8vw, 1.7rem); }
    </style>""",
    unsafe_allow_html=True,
)
EPS, SR = 1e-12, 16000
SOS_BP = butter(4, [2000, 7500], btype="bandpass", fs=SR, output="sos")
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".mpeg", ".mpg", ".mpga", ".mp2", ".m4a", ".aac", ".mp4", ".webm")
FAULT_KW = ("abnormal", "anomaly", "fault", "rusak", "defect", "inner", "outer", "ball")
NORMAL_KW = ("normal", "baik", "healthy", "good", "sain")

# ============================================================ MATEMATIKA INTI
def my_fft(x):
    """Cooley-Tukey radix-2 rekursif: X[k] = E[k] + W_N^k O[k]; X[k+N/2] = E[k] - W_N^k O[k]."""
    N = len(x)
    if N == 1:
        return x.astype(complex)
    E, O = my_fft(x[0::2]), my_fft(x[1::2])
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([E + W * O, E - W * O])

def stft_mag(x, N, hop):
    if len(x) < N:
        x = np.pad(x, (0, N - len(x)))
    w = np.hanning(N)
    n = 1 + (len(x) - N) // hop
    idx = np.arange(N)[None, :] + hop * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * w, axis=1))

def envelope_spectrum(x, sr=SR):
    """Band-pass 2-7.5 kHz -> Hilbert analytic signal -> spektrum amplop FFT."""
    xbp = sosfiltfilt(SOS_BP, x) if len(x) > 27 else x
    env = np.abs(hilbert(xbp))
    env = env - np.mean(env)
    w = np.hanning(len(env))
    E = np.abs(np.fft.rfft(env * w)) / (len(env) / 2 + EPS)
    fe = np.fft.rfftfreq(len(env), 1 / sr)
    return xbp, fe, E

def seg_features(x, sr, N, hop, norm=True):
    x = x - np.mean(x)
    raw_rms = float(np.sqrt(np.mean(x ** 2)))
    if norm:
        x = x / (raw_rms + EPS)
    S = stft_mag(x, N, hop)
    ps = S / (S.sum(1, keepdims=True) + EPS)            # distribusi spektral p_k
    f = np.fft.rfftfreq(N, 1 / sr)
    cen = (ps * f).sum(1)
    bw = np.sqrt((ps * (f - cen[:, None]) ** 2).sum(1))
    cs = np.cumsum(S, 1)
    roll = f[(cs >= 0.85 * cs[:, -1:]).argmax(1)]
    P = S ** 2
    tot = P.sum(1) + EPS
    band = lambda lo, hi: (P[:, (f >= lo) & (f < hi)].sum(1) / tot).mean()
    flux = float(np.sqrt((np.diff(ps, axis=0) ** 2).sum(1)).mean()) if S.shape[0] > 1 else 0.0
    xbp, fe, E = envelope_spectrum(x, sr)
    m_low = (fe >= 10) & (fe <= 300)
    el = E[m_low] if np.any(m_low) else E
    feats = {
        "zcr": np.mean(np.abs(np.diff(np.sign(x))) > 0),
        "kurtosis": kurtosis(x),
        "crest": np.max(np.abs(x)) / (np.sqrt(np.mean(x ** 2)) + EPS),
        "centroid": cen.mean(), "bandwidth": bw.mean(), "rolloff85": roll.mean(),
        "flux": flux,
        "entropy": (-(ps * np.log2(ps + EPS)).sum(1) / np.log2(S.shape[1])).mean(),
        "flatness": (np.exp(np.log(S + EPS).mean(1)) / (S + EPS).mean(1)).mean(),
        "E_0-1k": band(0, 1000), "E_1-3k": band(1000, 3000), "E_3-8k": band(3000, 8001),
        "bp_kurtosis": kurtosis(xbp),
        "bp_crest": np.max(np.abs(xbp)) / (np.sqrt(np.mean(xbp ** 2)) + EPS),
        "env_peak_ratio": float(np.max(el) / (np.mean(el) + EPS)),
        "bp_energy_ratio": float(np.sum(xbp ** 2) / (np.sum(x ** 2) + EPS)),
    }
    if not norm:
        feats["rms"] = raw_rms
    return feats

def _ffmpeg_decode(raw):
    """Fallback universal (MPEG/MP2/M4A/MP4/AAC/WEBM...) via ffmpeg bawaan paket imageio-ffmpeg."""
    import subprocess, tempfile, imageio_ffmpeg
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(raw); tmp = f.name
    try:
        p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", tmp, "-vn", "-f", "f32le",
                            "-ac", "1", "-ar", str(SR), "pipe:1"], capture_output=True)
    finally:
        os.remove(tmp)
    if p.returncode != 0 or not p.stdout:
        raise ValueError("format audio tidak dikenali / tidak ada track audio")
    return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64)

def read_wav(src):
    """WAV via scipy; lalu soundfile (MP3/FLAC/OGG); lalu ffmpeg (MPEG, M4A, dll). Hasil: mono 16 kHz."""
    if isinstance(src, str):
        with open(src, "rb") as f:
            raw = f.read()
    else:
        raw = src.read()
    try:
        sr, x0 = wavfile.read(io.BytesIO(raw))
        x = x0.astype(np.float64)
        if np.issubdtype(x0.dtype, np.integer): x /= np.iinfo(x0.dtype).max
    except Exception:
        try:
            import soundfile as sf
            x, sr = sf.read(io.BytesIO(raw), dtype="float64")
        except Exception:
            return _ffmpeg_decode(raw), SR
    if x.ndim > 1: x = x.mean(1)
    if len(x) == 0:
        raise ValueError("file audio kosong")
    if sr != SR:
        g = np.gcd(int(sr), SR); x = resample_poly(x, SR // g, int(sr) // g)
    return x, SR

def synth(fault, rng, T=10):
    t = np.arange(SR * T) / SR
    f0 = rng.uniform(48, 52)
    x = sum(a / k * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6.28)) for k, a in [(1, 1), (2, .6), (3, .4)])
    x += rng.uniform(.04, .08) * rng.standard_normal(len(t))
    if fault:                                            # impuls periodik (mirip BPFO) + resonansi 3.2 kHz
        imp = np.zeros(len(t)); imp[(np.arange(0, T, 1 / rng.uniform(85, 95)) * SR).astype(int)] = 1
        tt = np.arange(0, .01, 1 / SR)
        x += rng.uniform(.2, .7) * np.convolve(imp, np.exp(-800 * tt) * np.sin(2 * np.pi * 3200 * tt))[:len(t)]
    return x / np.max(np.abs(x))

def classify_audio_path(rel_path):
    low = rel_path.lower()
    if any(k in low for k in FAULT_KW):
        return 1
    if any(k in low for k in NORMAL_KW):
        return 0
    return None

@st.cache_data(show_spinner="Ekstraksi fitur...")
def build(source, path, maxn, seg_s, N, seed, norm):
    rng = np.random.default_rng(seed)
    clips, notes = [], []                                # (x, label, nama)
    if source == "Demo sintetis":
        clips = [(synth(l, rng), l, f"synth_{l}_{i}") for l in (0, 1) for i in range(maxn)]
    else:
        folder = os.path.abspath(os.path.expanduser(path.strip())) if path else ""
        if not folder or not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Folder dataset tidak ditemukan: '{path}'. "
                "Buat subfolder 'normal' & 'abnormal' berisi file audio, atau arahkan ke folder dataset yang valid."
            )
        files = sorted(
            p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
            if os.path.isfile(p) and p.lower().endswith(AUDIO_EXTS)
        )
        if not files:
            raise ValueError(f"Tidak ada file audio ({', '.join(AUDIO_EXTS[:6])}, ...) ditemukan di '{folder}'.")
        cls_files, unlabeled = {0: [], 1: []}, 0
        for p in files:
            lbl = classify_audio_path(os.path.relpath(p, folder))
            if lbl is None:
                unlabeled += 1
            else:
                cls_files[lbl].append(p)
        if unlabeled:
            notes.append(f"{unlabeled} file dilewati karena nama/foldernya tidak mengandung label normal/abnormal.")
        missing = [nm for l, nm in [(0, "Normal (normal/baik/healthy)"), (1, "Fault (abnormal/fault/rusak)")] if not cls_files[l]]
        if missing:
            raise ValueError(f"Kelas kosong: {', '.join(missing)}. Pastikan subfolder/nama file memuat label kelasnya.")
        failed = 0
        for l in (0, 1):
            for p in rng.permutation(cls_files[l])[:maxn]:
                try:
                    clips.append((read_wav(p)[0], l, os.path.basename(p)))
                except Exception:
                    failed += 1
        if failed:
            notes.append(f"{failed} file gagal didekode dan dilewati.")
    rows, ex, short_clips = [], {}, 0
    L = int(seg_s * SR)
    for x, l, name in clips:
        ex.setdefault(l, x)
        n_seg = len(x) // L
        if n_seg == 0:
            short_clips += 1
            continue
        for s in range(n_seg):
            r = seg_features(x[s * L:(s + 1) * L], SR, N, N // 2, norm=norm)
            rows.append({**r, "y": l, "file": name})
    if short_clips:
        notes.append(f"{short_clips} klip lebih pendek dari {seg_s}s sehingga tidak menghasilkan segmen.")
    df = pd.DataFrame(rows)
    if df.empty or "y" not in df.columns or df["y"].nunique() < 2:
        raise ValueError(
            f"Segmen valid tidak cukup untuk kedua kelas (Normal & Fault) pada panjang segmen {seg_s}s. "
            "Coba turunkan 'Panjang segmen (detik)' atau periksa isi folder dataset."
        )
    return df, ex, notes

def split_train_test(df, seed):
    """Split per file secara terstratifikasi agar proporsi Normal/Fault seimbang di train & test."""
    min_cls_files = min(df[df.y == 0]["file"].nunique(), df[df.y == 1]["file"].nunique())
    if min_cls_files >= 2:
        n_sp = min(4, min_cls_files)
        sgkf = StratifiedGroupKFold(n_splits=n_sp, shuffle=True, random_state=seed)
        for tr, te in sgkf.split(df, df.y, df.file):
            dtr, dte = df.iloc[tr], df.iloc[te]
            if dtr["y"].nunique() == 2 and dte["y"].nunique() == 2:
                return dtr, dte, False
    for offset in range(10):
        gss = GroupShuffleSplit(1, test_size=.25, random_state=seed + offset)
        tr, te = next(gss.split(df, df.y, df.file))
        dtr, dte = df.iloc[tr], df.iloc[te]
        if dtr["y"].nunique() == 2 and dte["y"].nunique() == 2:
            return dtr, dte, False
    sss = StratifiedShuffleSplit(1, test_size=.25, random_state=seed)
    tr, te = next(sss.split(df, df.y))
    return df.iloc[tr], df.iloc[te], True

# ============================================================ SIDEBAR
st.sidebar.title("⚙️ Konfigurasi")
has_bearing = os.path.isdir("data/bearing")
src_opts = ["Folder Audio (Dataset Bearing)", "Demo sintetis"] if has_bearing else ["Demo sintetis", "Folder Audio (Dataset Bearing)"]
source = st.sidebar.radio("Sumber data", src_opts)
default_dir = "data/bearing" if has_bearing else "data/mimii"
path = st.sidebar.text_input("Folder dataset", default_dir) if source != "Demo sintetis" else ""
norm = st.sidebar.checkbox("Normalisasi sinyal (DC + RMS)", value=True)
seg_s = st.sidebar.select_slider("Panjang segmen (detik)", [0.5, 1, 2, 5], 1)
N = st.sidebar.select_slider("Ukuran FFT (N)", [256, 512, 1024, 2048, 4096], 1024)
thr = st.sidebar.slider("Ambang redundansi |r|", .70, .99, .90, .01)
with st.sidebar.expander("Opsi lanjutan"):
    maxn = st.slider("Maks. file per kelas", 20, 300, 60, 10)
    seed = st.number_input("Seed", 0, 9999, 42)

st.title("🔧 Deteksi Gangguan Bearing Motor dari Suara")
st.caption("Matematika 3 · D4 Teknik Elektronika · Analisis Sinyal & Pembelajaran Mesin")

try:
    df, ex, load_notes = build(source, path, maxn, seg_s, N, seed, norm)
except Exception as e:
    st.error(f"Dataset gagal dimuat: {e}")
    st.stop()
for note in load_notes:
    st.info(note)

FEATS = [c for c in df.columns if c not in ("y", "file")]
tabs = st.tabs([
    "1 Data & Sampling",
    "2 FFT (Matematika)",
    "3 Ekstraksi Fitur",
    "4 Seleksi Fitur",
    "5 Perbandingan Model",
    "6 Prediksi Audio",
])

# ============================================================ TAB 1
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Segmen total", len(df)); c[1].metric("Normal", int((df.y == 0).sum()))
    c[2].metric("Fault", int((df.y == 1).sum())); c[3].metric("Δf = fs/N", f"{SR / N:.2f} Hz")
    st.latex(r"x[n]=x_a(nT_s),\; T_s=\tfrac{1}{f_s},\; f_s=16\,\text{kHz} \;\Rightarrow\; f_{\max}=\tfrac{f_s}{2}=8\,\text{kHz (Nyquist)}")
    st.latex(r"\text{Segmen: } x_m[n]=x[n+mL],\; L=\lfloor T_{\text{seg}}f_s\rfloor")
    st.latex(r"\text{Window Hann: } w[n]=0.5-0.5\cos\tfrac{2\pi n}{N-1}")
    fig = go.Figure()
    for l, nm in [(0, "Normal"), (1, "Fault")]:
        y_ex = ex[l][:SR]
        t = np.arange(len(y_ex)) / SR
        fig.add_scatter(x=t, y=y_ex, name=nm, opacity=.8)
    fig.update_layout(title="Waveform 1 detik pertama", xaxis_title="t (s)", yaxis_title="amplitudo", height=320)
    st.plotly_chart(fig, width="stretch")
    st.caption("Split train/test dilakukan PER FILE (bukan per segmen) agar tidak ada kebocoran data dari klip yang sama.")

# ============================================================ TAB 2
with tabs[1]:
    st.subheader("Dari sinyal ke spektrum: DFT → FFT")
    st.latex(r"X[k]=\sum_{n=0}^{N-1}x[n]\,w[n]\,e^{-j2\pi kn/N},\quad f_k=\tfrac{k f_s}{N}")
    st.latex(r"X[k]=\underbrace{E[k]}_{\text{genap}}+W_N^{k}\underbrace{O[k]}_{\text{ganjil}},\;\; X[k+\tfrac{N}{2}]=E[k]-W_N^{k}O[k],\;\; W_N=e^{-j2\pi/N}")
    st.latex(r"\text{Kompleksitas: } O(N^2)\to O(N\log_2N)")
    st.latex(r"\text{Parseval: } \sum_{n=0}^{N-1}|x_w[n]|^2=\tfrac{1}{N}\sum_{k=0}^{N-1}|X[k]|^2")
    cls = st.radio("Kelas contoh", ["Normal", "Fault"], horizontal=True)
    xs = ex[0 if cls == "Normal" else 1][:N]
    if len(xs) < N:
        xs = np.pad(xs, (0, N - len(xs)))
        st.caption(f"Contoh sinyal lebih pendek dari N={N} sampel, dilakukan zero-padding.")
    w = np.hanning(N); xw = xs * w
    X = my_fft(xw.astype(complex)); Xn = np.fft.fft(xw)
    c = st.columns(4)
    c[0].metric("|FFT − numpy| max", f"{np.max(np.abs(X - Xn)):.2e}")
    c[1].metric("Parseval waktu", f"{np.sum(xw**2):.4f}"); c[2].metric("Parseval frek.", f"{np.sum(np.abs(X)**2)/N:.4f}")
    c[3].metric("Ops DFT / FFT", f"{N**2:,} / {int(N/2*np.log2(N)):,}")
    f = np.fft.rfftfreq(N, 1 / SR)
    fig = go.Figure(); fig.add_scatter(x=np.arange(N) / SR * 1000, y=xs, name="x[n]"); fig.add_scatter(x=np.arange(N) / SR * 1000, y=xw, name="x[n]·w[n]")
    fig.update_layout(title="Domain waktu: sebelum & sesudah window Hann", xaxis_title="ms", height=300); st.plotly_chart(fig, width="stretch")
    fig = go.Figure(); fig.add_scatter(x=f, y=20 * np.log10(np.abs(X[:N // 2 + 1]) + EPS), name="|X[k]| dB")
    fig.update_layout(title="Spektrum magnitudo (FFT implementasi sendiri)", xaxis_title="Hz", yaxis_title="dB", height=320); st.plotly_chart(fig, width="stretch")
    st.info("Tanpa window, pemotongan segmen = perkalian dengan jendela persegi → *spectral leakage* (sidelobe tinggi). Hann menurunkan leakage dengan harga mainlobe lebih lebar. Naikkan N di sidebar: resolusi Δf membaik, resolusi waktu memburuk.")

# ============================================================ TAB 3
with tabs[2]:
    st.subheader("Definisi fitur (per segmen)")
    st.latex(r"\text{RMS}=\sqrt{\tfrac{1}{L}\sum x^2},\;\;\text{Kurtosis}=\tfrac{\frac{1}{L}\sum(x-\mu)^4}{\sigma^4}-3,\;\;\text{Crest}=\tfrac{\max|x|}{\text{RMS}}")
    st.latex(r"p_k=\tfrac{|X_k|}{\sum|X_k|},\;\; \text{Centroid}=\sum f_kp_k,\;\; \text{BW}=\sqrt{\sum (f_k-C)^2p_k}")
    st.latex(r"H=-\tfrac{\sum p_k\log_2p_k}{\log_2K},\;\; \text{Flux}=\sqrt{\sum_k(p_k^{(t)}-p_k^{(t-1)})^2}")
    st.latex(r"\text{Rolloff}: \min f_K\;\text{s.t.}\;\sum_{k\le K}|X_k|\ge0.85\sum|X_k|,\;\; E_{\text{band}}=\tfrac{\sum_{\text{band}}|X_k|^2}{\sum|X_k|^2}")
    st.latex(r"\text{Amplop Hilbert: } z[n]=x_{\text{bp}}[n]+j\mathcal{H}\{x_{\text{bp}}[n]\},\;\; e[n]=|z[n]|-\overline{|z[n]|},\;\; \text{EnvPeak}=\tfrac{\max_{10\text{–}300\text{ Hz}}|E(f)|}{\text{mean}|E(f)|}")
    st.caption("Alasan fisik: cacat bearing → impuls periodik berfrekuensi rendah yang membangkitkan resonansi pita tinggi (2–7.5 kHz) → kurtosis/crest pita tinggi & puncak spektrum amplop naik, spektrum lebih datar (entropi naik).")
    st.dataframe(df.groupby("y")[FEATS].mean().rename(index={0: "Normal", 1: "Fault"}).T.style.format("{:.4g}"), width="stretch")
    ft = st.selectbox("Distribusi fitur", FEATS, index=FEATS.index("kurtosis"))
    fig = go.Figure()
    for l, nm in [(0, "Normal"), (1, "Fault")]: fig.add_histogram(x=df[df.y == l][ft], name=nm, opacity=.65)
    fig.update_layout(barmode="overlay", height=300); st.plotly_chart(fig, width="stretch")

# ============================================================ TAB 4
with tabs[3]:
    st.subheader("Seleksi fitur: relevan & tidak redundan")
    st.latex(r"r_{ij}=\tfrac{\text{cov}(f_i,f_j)}{\sigma_i\sigma_j}\;(\text{redundansi})")
    st.latex(r"F_i=\tfrac{(\mu_{i,1}-\mu_{i,0})^2}{\sigma_{i,1}^2+\sigma_{i,0}^2}\;(\text{relevansi, Fisher score})")
    st.markdown("**Algoritma:** urutkan fitur menurut $F_i$ turun → ambil fitur jika $\\max_{j\\in\\text{terpilih}}|r_{ij}|<$ ambang. Fitur redundan dibuang, yang paling diskriminatif dipertahankan.")
    C = df[FEATS].corr().fillna(0.0)
    g0, g1 = df[df.y == 0][FEATS], df[df.y == 1][FEATS]
    fisher = ((g1.mean() - g0.mean()) ** 2 / (g1.var() + g0.var() + EPS)).sort_values(ascending=False)
    sel = []
    for ftn in fisher.index:
        if all(abs(C.loc[ftn, s]) < thr for s in sel): sel.append(ftn)
    st.session_state["sel"] = sel
    fig = go.Figure(go.Heatmap(z=C.values, x=FEATS, y=FEATS, zmin=-1, zmax=1, colorscale="RdBu"))
    fig.update_layout(title="Matriks korelasi Pearson", height=480); st.plotly_chart(fig, width="stretch")
    t = pd.DataFrame({"Fisher": fisher, "Status": ["✅ dipilih" if f in sel else "❌ redundan" for f in fisher.index]})
    st.dataframe(t.style.format({"Fisher": "{:.3f}"}), width="stretch")
    st.success(f"{len(FEATS)} fitur → {len(sel)} fitur: {', '.join(sel)}")

# ============================================================ TAB 5
with tabs[4]:
    st.subheader("Perbandingan model & pemilihan terbaik")
    st.latex(r"\text{SVM-RBF: } \min_{w,b}\tfrac{1}{2}\|w\|^2+C\sum\max(0,1-y_i(w\!\cdot\!\phi(x_i)+b))")
    st.latex(r"K(x,x')=e^{-\gamma\|x-x'\|^2},\quad \text{LogReg: } P(y{=}1|x)=\tfrac{1}{1+e^{-(w^\top x+b)}}")
    st.latex(r"\text{kNN: } \hat y=\text{mayoritas } k \text{ tetangga},\quad \text{RF: voting } T \text{ pohon}")
    st.latex(r"z=\tfrac{x-\mu}{\sigma},\quad F_1=\tfrac{2PR}{P+R},\; P=\tfrac{TP}{TP+FP},\; R=\tfrac{TP}{TP+FN}")
    sel = st.session_state.get("sel", FEATS)
    dtr, dte, seg_split_fallback = split_train_test(df, int(seed))
    if seg_split_fallback:
        st.warning("Jumlah file per kelas terlalu sedikit untuk split train/test berbasis file; fallback ke StratifiedShuffleSplit per segmen.")

    models = {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=3, probability=True, class_weight="balanced", random_state=int(seed))),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(200, class_weight="balanced", random_state=int(seed)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(min(5, len(dtr)), weights="distance")),
    }

    min_cls_files = min(dtr[dtr.y == 0]["file"].nunique(), dtr[dtr.y == 1]["file"].nunique())
    min_cls_segs = int(dtr["y"].value_counts().min())
    use_group_cv = min_cls_files >= 2
    n_splits = min(5, min_cls_files) if use_group_cv else min(5, min_cls_segs)
    if not use_group_cv and n_splits >= 2:
        st.info(f"File latih per kelas < 2; cross-validation memakai StratifiedKFold ({n_splits}-fold) pada level segmen.")

    @st.cache_data(show_spinner="Cross-validation...")
    def run_cv(sel_t, tag, use_grp, k_folds):
        out = {}
        if k_folds < 2:
            for nm, m in models.items():
                m.fit(dtr[list(sel_t)], dtr.y)
                pred = m.predict(dte[list(sel_t)])
                prob = m.predict_proba(dte[list(sel_t)])[:, 1]
                auc = roc_auc_score(dte.y, prob) if dte.y.nunique() == 2 else np.nan
                out[nm] = {
                    "accuracy": float((pred == dte.y).mean()),
                    "f1_macro": float(f1_score(dte.y, pred, average="macro", zero_division=0)),
                    "roc_auc": auc,
                    "f1_std": 0.0,
                }
            return pd.DataFrame(out).T
        cv_obj = StratifiedGroupKFold(n_splits=k_folds) if use_grp else StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=int(seed))
        cv_groups = dtr.file if use_grp else None
        for nm, m in models.items():
            cv = cross_validate(
                m, dtr[list(sel_t)], dtr.y, groups=cv_groups, cv=cv_obj,
                scoring=["accuracy", "f1_macro", "roc_auc"], error_score=np.nan,
            )
            out[nm] = {k: float(np.nanmean(cv[f"test_{k}"])) for k in ["accuracy", "f1_macro", "roc_auc"]} | {
                "f1_std": float(np.nanstd(cv["test_f1_macro"]))
            }
        return pd.DataFrame(out).T

    cv_tag = (source, path, maxn, seg_s, N, int(seed), thr, norm, len(dtr), len(dte), use_group_cv, n_splits)
    res = run_cv(tuple(sel), cv_tag, use_group_cv, n_splits)
    st.dataframe(
        res.style.format("{:.4f}", na_rep="-").highlight_max(
            subset=["f1_macro", "roc_auc"],
            props="background-color: #bde5b8; color: #0f3d16; font-weight: 700;",
        ),
        width="stretch",
    )
    best = res.sort_values(["f1_macro", "roc_auc", "accuracy"], ascending=False).index[0]
    cv_label = f"CV {n_splits}-fold {'StratifiedGroupKFold' if use_group_cv else 'StratifiedKFold'}"
    st.success(f"Model terbaik ({cv_label}): **{best}**")
    final = models[best].fit(dtr[sel], dtr.y)
    st.session_state["model"], st.session_state["best"] = final, best
    st.session_state["model_feats"] = list(sel)
    st.session_state["model_norm"] = norm
    pt, pp = final.predict(dte[sel]), final.predict_proba(dte[sel])[:, 1]
    cm = confusion_matrix(dte.y, pt, labels=[0, 1])
    c1, c2 = st.columns([1.15, 1])
    fig = go.Figure(go.Heatmap(z=cm, x=["Normal", "Fault"], y=["Normal", "Fault"], text=cm, texttemplate="%{text}", colorscale="Blues"))
    fig.update_layout(
        title=f"Confusion matrix (test: {len(dte)} segmen)",
        xaxis_title="Prediksi", yaxis_title="Aktual",
        margin=dict(l=55, r=20, t=50, b=45), height=340,
    )
    c1.plotly_chart(fig, width="stretch")
    auc_txt = f"{roc_auc_score(dte.y, pp):.4f}" if dte.y.nunique() == 2 else "N/A (1 kelas)"
    m1, m2 = c2.columns(2)
    m1.metric("AUC test", auc_txt)
    m2.metric("Akurasi test", f"{(pt == dte.y).mean():.4f}")
    rep = classification_report(dte.y, pt, labels=[0, 1], target_names=["Normal", "Fault"], zero_division=0, output_dict=True)
    rep_df = pd.DataFrame({k: rep[k] for k in ["Normal", "Fault", "macro avg", "weighted avg"]}).T
    c2.dataframe(
        rep_df.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}),
        width="stretch",
    )

# ============================================================ TAB 6
def to_fig_spec(x):
    S = stft_mag(x, N, N // 2)
    return go.Figure(go.Heatmap(z=20 * np.log10(S.T + EPS), x=np.arange(S.shape[0]) * (N // 2) / SR, y=np.fft.rfftfreq(N, 1 / SR), colorscale="Viridis")).update_layout(
        title="Spektrogram (STFT)", xaxis_title="t (s)", yaxis_title="Hz", height=340)

with tabs[5]:
    st.subheader("Uji audio baru")
    up = st.file_uploader("Unggah audio (WAV/MP3/MPEG/M4A/FLAC/OGG)", type=["wav", "mp3", "flac", "ogg", "mpeg", "mpg", "mpga", "mp2", "m4a", "aac", "mp4", "webm"])
    fault_thr = st.slider("Ambang keputusan FAULT", 0.20, 0.80, 0.50, 0.05)
    if up and "model" in st.session_state:
        try:
            x, _ = read_wav(io.BytesIO(up.getvalue()))
        except Exception as e:
            st.error(f"Audio tidak valid: {e}"); st.stop()
        L = int(seg_s * SR)
        if len(x) < max(L, N): st.error("Audio terlalu pendek."); st.stop()
        use_norm = st.session_state.get("model_norm", norm)
        F = pd.DataFrame([seg_features(x[s * L:(s + 1) * L], SR, N, N // 2, norm=use_norm) for s in range(len(x) // L)])
        model_feats = st.session_state.get("model_feats", sel)
        p = st.session_state["model"].predict_proba(F[model_feats])[:, 1]
        score = float(p.mean()); label = "FAULT" if score >= fault_thr else "NORMAL"
        c = st.columns(3); c[0].metric("Prediksi", label); c[1].metric("Skor anomali", f"{score:.3f}"); c[2].metric("Segmen fault", f"{(p >= fault_thr).sum()}/{len(p)}")
        x_disp = (x - np.mean(x)) / (np.sqrt(np.mean((x - np.mean(x)) ** 2)) + EPS) if use_norm else x
        fig = go.Figure(); fig.add_scatter(x=np.arange(len(x_disp)) / SR, y=x_disp); fig.update_layout(title="Waveform", xaxis_title="t (s)", height=250); st.plotly_chart(fig, width="stretch")
        st.plotly_chart(to_fig_spec(x_disp), width="stretch")
        _, fe, E = envelope_spectrum(x_disp[:min(len(x_disp), 3 * SR)], SR)
        m_env = (fe >= 5) & (fe <= 300)
        fig_env = go.Figure(); fig_env.add_scatter(x=fe[m_env], y=E[m_env], name="Amplop Hilbert")
        fig_env.update_layout(title="Spektrum Amplop (Hilbert 5–300 Hz, frekuensi benturan bearing)", xaxis_title="Hz", yaxis_title="Magnitudo", height=260)
        st.plotly_chart(fig_env, width="stretch")
        st.dataframe(F[model_feats].mean().to_frame("Rata-rata Fitur").T.style.format("{:.4g}"), width="stretch")
        hist_sig = (up.name, up.size, st.session_state["best"], round(score, 4), fault_thr)
        if st.session_state.get("_last_hist_sig") != hist_sig:
            st.session_state.setdefault("hist", []).append({"waktu": time.strftime("%H:%M:%S"), "file": up.name, "model": st.session_state["best"], "skor": round(score, 4), "hasil": label})
            st.session_state["_last_hist_sig"] = hist_sig
    elif up:
        st.info("Buka tab 5 terlebih dahulu agar model terlatih.")
    h = pd.DataFrame(st.session_state.get("hist", []))
    if not h.empty:
        with st.expander("Histori Pengujian"):
            st.dataframe(h, width="stretch")
            st.download_button("⬇️ Ekspor CSV", h.to_csv(index=False), "histori_pengujian.csv", "text/csv")
