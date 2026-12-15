"""
resp_core.py — Estimasi Respiratory Rate dari rPPG, 100% manual (NumPy saja).
Tanpa SciPy, PyWavelets, maupun PyEMD.
"""
import numpy as np


# =====================================================================
# 0. UTILITAS DASAR
# =====================================================================
def integral_trapesium(y, x):
    """Luas di bawah kurva dengan aturan trapesium: Σ (y[i]+y[i+1])/2 · Δx."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if len(y) < 2:
        return 0.0
    return float(np.sum((y[1:] + y[:-1]) * 0.5 * np.diff(x)))


def resample_linear(t, x, fs):
    """Ratakan timestamp kamera ke grid seragam fs Hz (interpolasi linear)."""
    t_uni = np.arange(0.0, t[-1], 1.0 / fs)
    return t_uni, np.interp(t_uni, t, x)


def deteksi_segmen_valid(t, gap=0.2):
    """Cari titik potong: gap pertama yang setelahnya sampling tetap jarang (ROI hilang)."""
    dt = np.diff(t)
    for i in np.where(dt > gap)[0]:
        if np.median(dt[i:]) > gap:
            return i + 1
    return len(t)


# =====================================================================
# 1. FILTER BUTTERWORTH BANDPASS + FILTFILT (manual)
# =====================================================================
def butter_bandpass(order, f_low, f_high, fs):
    """
    Desain Butterworth bandpass digital:
    prototipe analog low-pass  ->  transformasi LP->BP  ->  transformasi bilinear.
    Mengembalikan koefisien (b, a).
    """
    nyq = fs / 2.0
    wn = np.array([f_low, f_high]) / nyq
    # Pre-warping (kompensasi distorsi frekuensi bilinear), fs internal = 2
    w1, w2 = 4.0 * np.tan(np.pi * wn / 2.0)
    bw, wo = w2 - w1, np.sqrt(w1 * w2)

    # Pole prototipe Butterworth orde N: tersebar rata di setengah lingkaran kiri
    k_idx = np.arange(-order + 1, order, 2)
    p = -np.exp(1j * np.pi * k_idx / (2 * order))

    # Low-pass -> band-pass
    p_lp = p * bw / 2.0
    akar = np.sqrt(p_lp ** 2 - wo ** 2)
    p_bp = np.concatenate([p_lp + akar, p_lp - akar])
    z_bp = np.zeros(order)                 # zero di s = 0
    k_bp = bw ** order

    # Bilinear: s -> z
    fs2 = 4.0
    z_z = (fs2 + z_bp) / (fs2 - z_bp)
    p_z = (fs2 + p_bp) / (fs2 - p_bp)
    z_z = np.concatenate([z_z, -np.ones(len(p_bp) - len(z_bp))])
    k_z = k_bp * np.real(np.prod(fs2 - z_bp) / np.prod(fs2 - p_bp))

    b = np.real(k_z * np.poly(z_z))
    a = np.real(np.poly(p_z))
    return b, a


def lfilter(b, a, x, zi=None):
    """Filter IIR bentuk Direct Form II Transposed: y[n] = Σ b·x − Σ a·y."""
    b, a = np.asarray(b, float) / a[0], np.asarray(a, float) / a[0]
    n = max(len(a), len(b))
    b = np.pad(b, (0, n - len(b)))
    a = np.pad(a, (0, n - len(a)))
    z = np.zeros(n - 1) if zi is None else np.array(zi, float)
    y = np.empty(len(x))
    for i, xi in enumerate(x):
        yi = b[0] * xi + z[0]
        z[:-1] = b[1:-1] * xi + z[1:] - a[1:-1] * yi
        z[-1] = b[-1] * xi - a[-1] * yi
        y[i] = yi
    return y


def lfilter_zi(b, a):
    """Kondisi awal 'steady state' supaya filter tidak kaget di sampel pertama."""
    b, a = np.asarray(b, float) / a[0], np.asarray(a, float) / a[0]
    n = len(a)
    comp = np.zeros((n - 1, n - 1))
    comp[0, :] = -a[1:]
    comp[1:, :-1] = np.eye(n - 2)
    return np.linalg.solve(np.eye(n - 1) - comp.T, b[1:] - a[1:] * b[0])


def filtfilt(b, a, x):
    """Filter maju lalu mundur -> fase nol (sinyal tidak bergeser waktu)."""
    padlen = 3 * max(len(a), len(b))
    # perpanjang ujung secara 'odd' (dicerminkan terhadap titik ujung)
    kiri = 2 * x[0] - x[padlen:0:-1]
    kanan = 2 * x[-1] - x[-2:-padlen - 2:-1]
    ext = np.concatenate([kiri, x, kanan])
    zi = lfilter_zi(b, a)
    y = lfilter(b, a, ext, zi * ext[0])
    y = lfilter(b, a, y[::-1], zi * y[-1])[::-1]
    return y[padlen:-padlen]


# =====================================================================
# 2. DWT sym4 (manual, mode 'symmetric')
# =====================================================================
SYM4_DEC_LO = np.array([-0.07576571478927333, -0.02963552764599851, 0.49761866763201545,
                        0.8037387518059161, 0.29785779560527736, -0.09921954357684722,
                        -0.012603967262037833, 0.0322231006040427])
SYM4_DEC_HI = np.array([(-1) ** (k + 1) * SYM4_DEC_LO[::-1][k] for k in range(8)])  # QMF
SYM4_REC_LO = SYM4_DEC_LO[::-1]
SYM4_REC_HI = SYM4_DEC_HI[::-1]


def _ext_simetris(x, n):
    """Perpanjang sinyal dengan mencerminkan ujung (… x1 x0 | x0 x1 … xN | xN xN-1 …)."""
    while n > len(x):                         # sinyal sangat pendek: perpanjang bertahap
        x = np.concatenate([x[::-1], x, x[::-1]])
    return np.concatenate([x[:n][::-1], x, x[-n:][::-1]])


def dwt_1level(x, h_lo=SYM4_DEC_LO, h_hi=SYM4_DEC_HI):
    """Satu level DWT: konvolusi dengan filter low/high-pass lalu ambil tiap sampel ke-2."""
    L = len(h_lo)
    n_out = (len(x) + L - 1) // 2
    ext = _ext_simetris(x, L - 1)
    lo = np.convolve(ext, h_lo, mode='full')
    hi = np.convolve(ext, h_hi, mode='full')
    idx = L + 2 * np.arange(n_out)             # downsampling 2
    return lo[idx], hi[idx]


def idwt_1level(cA, cD, g_lo=SYM4_REC_LO, g_hi=SYM4_REC_HI):
    """Rekonstruksi satu level: sisipkan nol (upsampling 2) lalu konvolusi filter rekonstruksi."""
    L = len(g_lo)
    up_a = np.zeros(2 * len(cA)); up_a[::2] = cA
    up_d = np.zeros(2 * len(cD)); up_d[::2] = cD
    y = np.convolve(up_a, g_lo, mode='full') + np.convolve(up_d, g_hi, mode='full')
    n_out = 2 * len(cA) - L + 2
    return y[L - 2: L - 2 + n_out]


def wavedec(x, level):
    """Dekomposisi multi-level: [A_level, D_level, ..., D1]."""
    details, a = [], np.asarray(x, float)
    for _ in range(level):
        a, d = dwt_1level(a)
        details.append(d)
    return [a] + details[::-1]


def waverec(coeffs):
    """Rekonstruksi dari [A, D_level, ..., D1]."""
    a = coeffs[0]
    for d in coeffs[1:]:
        if len(a) == len(d) + 1:
            a = a[:-1]
        a = idwt_1level(a, d)
    return a


def frekuensi_level_dwt(fs, level):
    """Rentang frekuensi tiap koefisien DWT (pembagian dua tiap level)."""
    out = []
    for j in range(1, level + 1):
        out.append((f'D{j}', fs / 2 ** (j + 1), fs / 2 ** j))
    out.append((f'A{level}', 0.0, fs / 2 ** (level + 1)))
    return out


# =====================================================================
# 3. FFT & SPEKTRUM
# =====================================================================
def spektrum_fft(x, fs):
    """Magnitudo FFT satu sisi (dipakai pipeline DWT)."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mag = np.abs(np.fft.rfft(x - np.mean(x)))
    return freqs, mag


def psd_periodogram(x, fs, nfft=4096):
    """PSD satu segmen penuh (Welch 1 segmen) dengan jendela Hann periodik, satuan /Hz."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    N = max(nfft, n)
    X = np.fft.rfft(x * w, n=N)
    p = np.abs(X) ** 2 / (fs * np.sum(w ** 2))
    if N % 2 == 0:
        p[1:-1] *= 2.0        # satu sisi: gandakan kecuali DC & Nyquist
    else:
        p[1:] *= 2.0
    f = np.fft.rfftfreq(N, d=1.0 / fs)
    return f, p


def puncak_di_pita(f, p, band=(0.1, 0.4)):
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(p[m])])


# =====================================================================
# 4. SAVITZKY–GOLAY (manual)
# =====================================================================
def savgol(x, window=15, order=3):
    """Haluskan dengan mencocokkan polinom orde 'order' di tiap jendela (least squares)."""
    x = np.asarray(x, float)
    m = window // 2
    k = np.arange(-m, m + 1)
    A = np.vander(k, order + 1, increasing=True)        # kolom: 1, k, k², k³
    coef = np.linalg.pinv(A)[0]                         # bobot untuk nilai di titik tengah
    y = np.convolve(x, coef[::-1], mode='same')
    # ujung: cocokkan polinom ke jendela pertama/terakhir lalu evaluasi (mode 'interp')
    idx = np.arange(window)
    pk = np.polyfit(idx, x[:window], order);  y[:m] = np.polyval(pk, idx[:m])
    pk = np.polyfit(idx, x[-window:], order); y[-m:] = np.polyval(pk, idx[-m:])
    return y


# =====================================================================
# 5. CUBIC SPLINE (manual, syarat batas not-a-knot)
# =====================================================================
def cubic_spline(tk, yk, t_eval):
    """
    Interpolasi cubic spline: cari turunan kedua M di tiap knot (sistem linear),
    lalu evaluasi polinom kubik per interval.
    """
    tk, yk = np.asarray(tk, float), np.asarray(yk, float)
    n = len(tk)
    h = np.diff(tk)
    A = np.zeros((n, n)); r = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((yk[i + 1] - yk[i]) / h[i] - (yk[i] - yk[i - 1]) / h[i - 1])
    if n >= 4:   # not-a-knot: turunan ketiga kontinu di knot ke-2 dan ke-(n-1)
        A[0, :3] = [h[1], -(h[0] + h[1]), h[0]]
        A[-1, -3:] = [h[-1], -(h[-2] + h[-1]), h[-2]]
    else:        # terlalu sedikit titik: natural spline (M = 0 di ujung)
        A[0, 0] = A[-1, -1] = 1.0
    M = np.linalg.solve(A, r)

    i = np.clip(np.searchsorted(tk, t_eval) - 1, 0, n - 2)
    hi, t0, t1 = h[i], tk[i], tk[i + 1]
    return (M[i] * (t1 - t_eval) ** 3 / (6 * hi) + M[i + 1] * (t_eval - t0) ** 3 / (6 * hi)
            + (yk[i] / hi - M[i] * hi / 6) * (t1 - t_eval)
            + (yk[i + 1] / hi - M[i + 1] * hi / 6) * (t_eval - t0))


# =====================================================================
# 6. HILBERT TRANSFORM (manual via FFT)
# =====================================================================
def sinyal_analitik(x):
    """x + j·H{x}: buang frekuensi negatif, gandakan frekuensi positif."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1; h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def frekuensi_sesaat(x, fs):
    fase = np.unwrap(np.angle(sinyal_analitik(x)))
    return np.diff(fase) / (2 * np.pi) * fs


# =====================================================================
# 7. EMD (manual, Step 1–5 sesuai slide)
# =====================================================================
def cari_ekstrem(x):
    """Step 1: maksimum & minimum lokal; plateau diwakili titik tengahnya."""
    dx = np.diff(x)
    nz = np.where(dx != 0)[0]
    if len(nz) < 2:
        return np.array([], int), np.array([], int)
    s = np.sign(dx[nz])
    maks, mins = [], []
    for k in range(1, len(s)):
        kiri, kanan = nz[k - 1] + 1, nz[k]
        if s[k - 1] > 0 and s[k] < 0:
            maks.append((kiri + kanan) // 2)
        elif s[k - 1] < 0 and s[k] > 0:
            mins.append((kiri + kanan) // 2)
    return np.array(maks, int), np.array(mins, int)


def envelope(x, idx):
    """Step 2: envelope cubic spline lewat titik ekstrem (ujung dicerminkan)."""
    n = len(x)
    tk = np.concatenate(([-idx[0]], idx, [2 * (n - 1) - idx[-1]]))
    yk = np.concatenate(([x[idx[0]]], x[idx], [x[idx[-1]]]))
    return cubic_spline(tk, yk, np.arange(n))


def sifting(x, sd_thresh=0.25, max_iter=20):
    """Step 3–5: kurangi rata-rata envelope sampai kriteria SD terpenuhi -> 1 IMF."""
    h = x.copy()
    sd = np.nan
    for it in range(1, max_iter + 1):
        maks, mins = cari_ekstrem(h)
        if len(maks) < 2 or len(mins) < 2:
            return h, it, sd
        e_mean = (envelope(h, maks) + envelope(h, mins)) / 2.0
        h_baru = h - e_mean
        sd = np.sum((h - h_baru) ** 2) / (np.sum(h ** 2) + 1e-12)
        h = h_baru
        if sd < sd_thresh:
            return h, it, sd
    return h, max_iter, sd


def emd(x, sd_thresh=0.25, max_iter=20, max_imf=10):
    residu = np.asarray(x, float).copy()
    imfs, info = [], []
    for _ in range(max_imf):
        maks, mins = cari_ekstrem(residu)
        if len(maks) < 2 or len(mins) < 2:      # residual monotonik -> berhenti
            break
        imf, n_it, sd = sifting(residu, sd_thresh, max_iter)
        imfs.append(imf); info.append({'iterasi': n_it, 'SD': sd})
        residu = residu - imf
    return np.array(imfs), residu, info


# =====================================================================
# 8. PIPELINE LENGKAP
# =====================================================================
BAND = (0.1, 0.4)


def pipeline_dwt(t, x, fs=28.0, level=5, f_bpf=BAND, orde_bpf=2):
    """Resampling -> BPF Butterworth (filtfilt) -> DWT sym4 (simpan A_level) -> FFT -> RR."""
    t_uni, x_uni = resample_linear(t, x, fs)
    b, a = butter_bandpass(orde_bpf, f_bpf[0], f_bpf[1], fs)
    x_filt = filtfilt(b, a, x_uni - np.mean(x_uni))
    coeffs = wavedec(x_filt, level)
    coeffs_resp = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    resp = waverec(coeffs_resp)[:len(t_uni)]
    # koreksi delay: geser hasil supaya paling berkorelasi dengan sinyal terfilter
    corr = np.correlate(x_filt, resp, mode='full')
    lag = int(np.arange(-len(resp) + 1, len(resp))[np.argmax(corr)])
    resp = np.roll(resp, lag)
    f, mag = spektrum_fft(resp, fs)
    f_peak = puncak_di_pita(f, mag)
    return dict(t=t_uni, x=x_uni, x_filt=x_filt, coeffs=coeffs, resp=resp, lag=lag,
                f=f, mag=mag, f_peak=f_peak, rr=f_peak * 60, b=b, a=a)


def pipeline_emd(t, x, fs=28.0, sg_win=15, sg_order=3, sd_thresh=0.25, max_iter=20):
    """Resampling -> Savitzky–Golay -> EMD -> pilih IMF dgn proporsi PSD pita napas terbesar -> RR."""
    t_uni, x_uni = resample_linear(t, x, fs)
    xs = savgol(x_uni, sg_win, sg_order)
    xs = xs - np.mean(xs)
    imfs, residu, info = emd(xs, sd_thresh, max_iter)
    tot_e = np.sum(imfs ** 2)
    tabel = []
    for i, c in enumerate(imfs):
        f, p = psd_periodogram(c, fs)
        m = (f >= BAND[0]) & (f <= BAND[1])
        prop = 100 * integral_trapesium(p[m], f[m]) / integral_trapesium(p, f)
        fp = puncak_di_pita(f, p)
        tabel.append({'IMF': i + 1, 'Frek. dominan (Hz)': float(f[np.argmax(p)]),
                      'Energi (%)': 100 * np.sum(c ** 2) / tot_e,
                      'Proporsi pita napas (%)': prop,
                      'Peak di pita (Hz)': fp, 'RR (napas/menit)': fp * 60,
                      'Iterasi sifting': info[i]['iterasi']})
    k = int(np.argmax([r['Proporsi pita napas (%)'] for r in tabel]))
    imf_resp = imfs[k]
    fi = frekuensi_sesaat(imf_resp, fs)
    pot = int(0.1 * len(fi))
    rr_hilbert = float(np.median(fi[pot:len(fi) - pot]) * 60)
    f, p = psd_periodogram(imf_resp, fs)
    return dict(t=t_uni, x=xs, imfs=imfs, residu=residu, tabel=tabel, k=k,
                imf_resp=imf_resp, f=f, p=p, f_peak=tabel[k]['Peak di pita (Hz)'],
                rr=tabel[k]['RR (napas/menit)'], rr_hilbert=rr_hilbert, f_inst=fi)


# =====================================================================
#                       TAMPILAN STREAMLIT
# =====================================================================
import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Respiratory Rate · DWT vs EMD", page_icon="🫁", layout="wide")

NAVY, TEAL, CORAL, BLUE, GOLD, GRAY = '#1D3557', '#2A9D8F', '#E76F51', '#457B9D', '#F4A261', '#8D99AE'
plt.rcParams.update({
    'figure.dpi': 110, 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.edgecolor': '#CBD5E1', 'axes.labelcolor': '#334155',
    'xtick.color': '#64748B', 'ytick.color': '#64748B', 'axes.grid': True, 'grid.color': '#E2E8F0',
    'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1D3557 0%, #264E70 55%, #2A9D8F 100%);
       border-radius: 18px; padding: 26px 32px; color: white; margin-bottom: 18px;}
.hero h1 {color: white; font-size: 2.0rem; margin: 0 0 6px 0; font-weight: 800;}
.hero p {color: #D8E6EE; margin: 0; font-size: 1.02rem;}
.chip {display:inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
       padding: 3px 12px; border-radius: 999px; font-size: .82rem; margin: 10px 6px 0 0; color: white;}
.card {background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: 16px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); height: 100%;}
.card .lbl {font-size: .8rem; color: #64748B; text-transform: uppercase; letter-spacing: .04em; font-weight: 600;}
.card .val {font-size: 2.0rem; font-weight: 800; line-height: 1.15; margin-top: 4px;}
.card .unit {font-size: .95rem; font-weight: 600; color: #64748B; margin-left: 4px;}
.card .sub {font-size: .82rem; color: #64748B; margin-top: 4px;}
.step {display:flex; gap:10px; align-items:stretch; flex-wrap: wrap; margin: 4px 0 14px 0;}
.step div {flex:1; min-width: 120px; background:#F1F5F9; border-radius: 12px; padding: 10px 12px;
           border: 1px solid #E2E8F0;}
.step b {color:#1D3557; display:block; font-size:.92rem;}
.step span {color:#475569; font-size:.8rem;}
.note {background:#FFF7ED; border:1px solid #FED7AA; border-radius:12px; padding:12px 16px;
       color:#7C2D12; font-size:.92rem; margin: 6px 0 12px 0;}
.good {background:#ECFDF5; border:1px solid #A7F3D0; border-radius:12px; padding:12px 16px;
       color:#065F46; font-size:.92rem; margin: 6px 0 12px 0;}
div[data-testid="stTabs"] button p {font-size: 1rem; font-weight: 600;}
section[data-testid="stSidebar"] {background: #F8FAFC;}
</style>""", unsafe_allow_html=True)


def kartu(label, nilai, unit, sub, warna):
    st.markdown(f"""<div class="card"><div class="lbl">{label}</div>
    <div class="val" style="color:{warna}">{nilai}<span class="unit">{unit}</span></div>
    <div class="sub">{sub}</div></div>""", unsafe_allow_html=True)


def langkah(items):
    st.markdown('<div class="step">' + ''.join(f'<div><b>{a}</b><span>{b}</span></div>' for a, b in items)
                + '</div>', unsafe_allow_html=True)


st.markdown("""<div class="hero"><h1>🫁 Respiratory Rate dari Sinyal rPPG</h1>
<p>Ekstraksi komponen napas dengan <b>Discrete Wavelet Transform</b> dan <b>Empirical Mode Decomposition</b>,
lalu RR = f<sub>peak</sub> × 60.</p>
<span class="chip">100% NumPy — tanpa SciPy / PyWavelets / PyEMD</span>
<span class="chip">Butterworth · DWT sym4 · Cubic spline · Savitzky–Golay · Hilbert</span></div>""",
            unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 📂 Data")
    up = st.file_uploader("Upload CSV rPPG", type="csv",
                          help="Butuh kolom 'timestamp' dan minimal satu kolom sinyal (mis. C_combined_rPPG)")
    st.markdown("### ⚙️ Parameter umum")
    fs = st.number_input("Fs resampling (Hz)", 10.0, 60.0, 28.0, 1.0)
    pakai_valid = st.toggle("Potong ke segmen valid saja", value=True,
                            help="Buang bagian akhir saat jarak antar frame > 0,2 s dan tetap jarang (ROI hilang)")
    with st.expander("🌊 Parameter DWT"):
        level = st.slider("Level DWT", 3, 6, 5)
        f_lo, f_hi = st.slider("Pita BPF (Hz)", 0.05, 1.0, (0.1, 0.4), 0.01)
    with st.expander("🧅 Parameter EMD"):
        sg_win = st.slider("Jendela Savitzky–Golay (sampel, ganjil)", 5, 31, 15, 2)
        sd_thr = st.slider("Ambang SD sifting", 0.05, 0.5, 0.25, 0.05)
        max_it = st.slider("Iterasi sifting maksimal", 5, 50, 20, 5)
    st.caption("Pita napas untuk pemilihan puncak: 0,1–0,4 Hz (6–24 napas/menit).")

if up is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        kartu("Langkah 1", "Upload", "", "File CSV dari aplikasi rPPG di sidebar kiri", NAVY)
    with c2:
        kartu("Langkah 2", "Atur", "", "Pilih ROI dan sesuaikan parameter DWT / EMD", TEAL)
    with c3:
        kartu("Langkah 3", "Bandingkan", "", "Lihat RR dari DWT, EMD, dan Hilbert berdampingan", CORAL)
    st.stop()


@st.cache_data(show_spinner=False)
def baca(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def proses(file_bytes, col, fs, pakai_valid, level, f_lo, f_hi, sg_win, sd_thr, max_it):
    df = baca(file_bytes)
    t = df['timestamp'].values.astype(float)
    t = t - t[0]
    cut = deteksi_segmen_valid(t) if pakai_valid else len(t)
    x = df[col].values.astype(float)
    d = pipeline_dwt(t[:cut], x[:cut], fs=fs, level=level, f_bpf=(f_lo, f_hi))
    e = pipeline_emd(t[:cut], x[:cut], fs=fs, sg_win=sg_win, sd_thresh=sd_thr, max_iter=max_it)
    return dict(t=t, cut=cut, dwt=d, emd=e)


fb = up.getvalue()
df = baca(fb)
if 'timestamp' not in df.columns:
    st.error("Kolom 'timestamp' tidak ditemukan di CSV.")
    st.stop()
kolom = [c for c in df.columns if 'rppg' in c.lower()] or \
        [c for c in df.select_dtypes('number').columns if c != 'timestamp']
nama_roi = {c: c.replace('_rPPG', '').split('_', 1)[-1].title() if '_' in c else c for c in kolom}
default = next((i for i, c in enumerate(kolom) if 'combined' in c.lower()), 0)
with st.sidebar:
    st.markdown("### 🎯 ROI")
    col = st.radio("Sinyal yang dianalisis", kolom, index=default, format_func=lambda c: nama_roi[c])

with st.spinner("Menghitung DWT & EMD..."):
    R = proses(fb, col, fs, pakai_valid, level, f_lo, f_hi, sg_win, sd_thr, max_it)
D, E, t_all, cut = R['dwt'], R['emd'], R['t'], R['cut']
T = t_all[cut - 1]

# ---------------- KARTU RINGKASAN ----------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    kartu("RR · DWT", f"{D['rr']:.1f}", "napas/menit", f"Peak {D['f_peak']:.3f} Hz · A{level} sym4", BLUE)
with c2:
    kartu("RR · EMD", f"{E['rr']:.1f}", "napas/menit", f"Peak {E['f_peak']:.3f} Hz · IMF {E['k']+1}", CORAL)
with c3:
    kartu("RR · EMD-Hilbert", f"{E['rr_hilbert']:.1f}", "napas/menit", "Median frekuensi sesaat (cek silang)", TEAL)
with c4:
    kartu("Durasi dianalisis", f"{T:.1f}", "detik", f"Resolusi ±{60/T:.1f} napas/menit", NAVY)

selisih = abs(D['rr'] - E['rr'])
if selisih <= 60 / T and abs(E['rr'] - E['rr_hilbert']) <= 60 / T:
    st.markdown(f'<div class="good">✅ DWT, EMD, dan Hilbert <b>saling konsisten</b> (selisih ≤ resolusi ±{60/T:.1f} '
                f'napas/menit). Estimasi RR ≈ <b>{np.mean([D["rr"], E["rr"], E["rr_hilbert"]]):.1f} napas/menit</b>.</div>',
                unsafe_allow_html=True)
else:
    st.markdown(f'<div class="note">⚠️ Hasil antar metode <b>belum konsisten</b> (DWT {D["rr"]:.1f}, EMD {E["rr"]:.1f}, '
                f'Hilbert {E["rr_hilbert"]:.1f}). Kemungkinan karena data pendek atau ada artefak gerak — '
                f'coba ROI lain atau rekam ulang lebih lama.</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🩺 Kualitas Data", "🌊 DWT", "🧅 EMD", "⚖️ Semua ROI", "📘 Cara Kerja"])

# ---------------- TAB 1: KUALITAS DATA ----------------
with tab1:
    dt = np.diff(t_all)
    a, b, c = st.columns(3)
    a.metric("Total rekaman", f"{t_all[-1]:.1f} s", f"{len(t_all)} sampel", delta_color="off")
    b.metric("Fs kamera (median)", f"{1/np.median(dt):.1f} Hz", delta_color="off")
    c.metric("Segmen dipakai", f"0 – {T:.1f} s", f"{cut} sampel", delta_color="off")
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True, constrained_layout=True)
    ax[0].plot(t_all[1:], dt, color=GRAY, lw=1.2, marker='.', ms=4)
    ax[0].axhline(0.2, color=CORAL, ls='--', lw=1.2, label='Batas gap 0,2 s')
    ax[0].set_ylabel('Δt antar frame (s)'); ax[0].set_title('Kualitas sampling kamera'); ax[0].legend()
    for cc, w in zip(kolom, [BLUE, CORAL, TEAL, GOLD]):
        ax[1].plot(t_all, df[cc], lw=1.6 if cc == col else 0.8, alpha=1 if cc == col else .45,
                   color=w, label=nama_roi[cc])
    if cut < len(t_all):
        ax[1].axvspan(T, t_all[-1], color=CORAL, alpha=.10, label='Tidak dipakai')
    ax[1].set_xlabel('Waktu (s)'); ax[1].set_ylabel('rPPG'); ax[1].legend(ncol=4, loc='lower left')
    ax[1].set_title('Sinyal rPPG mentah (ROI terpilih ditebalkan)')
    st.pyplot(fig)
    gap_dalam = [(t_all[i], dt[i]) for i in np.where(dt > 0.2)[0] if i < cut - 1]
    if gap_dalam:
        st.markdown('<div class="note">Celah di dalam segmen yang dipakai (diisi interpolasi linear): ' +
                    ', '.join(f't = {g:.1f} s ({d_:.1f} s)' for g, d_ in gap_dalam) + '</div>',
                    unsafe_allow_html=True)

# ---------------- TAB 2: DWT ----------------
with tab2:
    langkah([("1 · Resampling", f"Linear ke {fs:.0f} Hz"), ("2 · BPF", f"Butterworth orde 2, {f_lo}–{f_hi} Hz, filtfilt"),
             ("3 · DWT", f"sym4 level {level}"), ("4 · Ambil A" + str(level), "Nol-kan semua detail D"),
             ("5 · FFT", "Puncak di 0,1–0,4 Hz × 60")])
    kiri, kanan = st.columns([1, 2])
    with kiri:
        st.markdown("**Pita frekuensi tiap koefisien** — batasnya *tetap*, hanya tergantung Fs")
        pita = pd.DataFrame([{'Koefisien': n, 'Dari (Hz)': lo, 'Sampai (Hz)': hi,
                              'Dipakai': '✅ napas' if n.startswith('A') else '—'}
                             for n, lo, hi in frekuensi_level_dwt(fs, level)])
        st.dataframe(pita.style.format({'Dari (Hz)': '{:.4f}', 'Sampai (Hz)': '{:.4f}'}),
                     hide_index=True, width='stretch')
        st.caption(f"Koreksi delay: {D['lag']} sampel · koefisien filter dihitung manual (prototipe → LP-BP → bilinear).")
    with kanan:
        fig, ax = plt.subplots(figsize=(8, 3.3), constrained_layout=True)
        f_r = np.linspace(0, 1.5, 800)
        z = np.exp(1j * 2 * np.pi * f_r / fs)
        H = np.polyval(D['b'], z) / np.polyval(D['a'], z)
        ax.plot(f_r, 20 * np.log10(np.abs(H) + 1e-12), color=TEAL, lw=2)
        ax.axvspan(f_lo, f_hi, color=TEAL, alpha=.1)
        ax.set_ylim(-40, 3); ax.set_xlabel('Frekuensi (Hz)'); ax.set_ylabel('Gain (dB)')
        ax.set_title('Respon frekuensi filter Butterworth')
        st.pyplot(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={'width_ratios': [1.6, 1]}, constrained_layout=True)
    ax[0].plot(D['t'], D['x_filt'], color=GRAY, ls='--', lw=1.2, label='Setelah BPF')
    ax[0].plot(D['t'], D['resp'], color=BLUE, lw=2.2, label=f'A{level} (sinyal napas)')
    ax[0].set_xlabel('Waktu (s)'); ax[0].legend(loc='upper right'); ax[0].set_title('Sinyal napas hasil DWT')
    ax[1].plot(D['f'], D['mag'], color=NAVY, lw=1.8)
    ax[1].axvspan(0.1, 0.4, color=TEAL, alpha=.15, label='Pita napas')
    ax[1].axvline(D['f_peak'], color=CORAL, ls='--', lw=1.6, label=f"{D['f_peak']:.3f} Hz → {D['rr']:.1f}/menit")
    ax[1].set_xlim(0, 1); ax[1].set_xlabel('Frekuensi (Hz)'); ax[1].legend(); ax[1].set_title('Spektrum FFT')
    st.pyplot(fig)

# ---------------- TAB 3: EMD ----------------
with tab3:
    langkah([("1 · Ekstrem", "Cari puncak & lembah"), ("2 · Envelope", "Cubic spline atas & bawah"),
             ("3 · Rata-rata", "E_mean = (E_up + E_low)/2"), ("4 · Kurangi", "h = sinyal − E_mean"),
             ("5 · Cek SD", f"SD < {sd_thr} → 1 IMF, ulangi")])
    n = len(E['imfs'])
    warna = [CORAL, BLUE, TEAL, GOLD, NAVY, GRAY]
    fig, ax = plt.subplots(n + 2, 1, figsize=(13, 1.45 * (n + 2)), sharex=True, constrained_layout=True)
    ax[0].plot(E['t'], E['x'], color='#0F172A', lw=1); ax[0].set_ylabel('Sinyal')
    for i in range(n):
        pilih = i == E['k']
        ax[i + 1].plot(E['t'], E['imfs'][i], color=warna[i % 6], lw=2.2 if pilih else 1.1)
        ax[i + 1].set_ylabel(f'IMF {i+1}' + (' ★' if pilih else ''), fontweight='bold' if pilih else 'normal')
        if pilih:
            ax[i + 1].set_facecolor('#FFF7ED')
    ax[-1].plot(E['t'], E['residu'], color=GRAY, lw=1.4); ax[-1].set_ylabel('Residual'); ax[-1].set_xlabel('Waktu (s)')
    ax[0].set_title(f'Dekomposisi EMD — {nama_roi[col]}  (★ = IMF napas terpilih)')
    st.pyplot(fig)

    tb = pd.DataFrame(E['tabel'])
    st.markdown("**Pemilihan IMF** — IMF dengan *proporsi PSD di pita 0,1–0,4 Hz* terbesar dipilih")
    st.dataframe(tb.style.format({'Frek. dominan (Hz)': '{:.3f}', 'Energi (%)': '{:.1f}',
                                  'Proporsi pita napas (%)': '{:.1f}', 'Peak di pita (Hz)': '{:.3f}',
                                  'RR (napas/menit)': '{:.1f}'})
                 .highlight_max(subset=['Proporsi pita napas (%)'], color='#FDE7DF'),
                 hide_index=True, width='stretch')

    fig, ax = plt.subplots(1, n, figsize=(4.4 * n, 3.0), constrained_layout=True, squeeze=False)
    for i in range(n):
        f, p = psd_periodogram(E['imfs'][i], fs)
        a_ = ax[0, i]
        a_.semilogy(f, p + 1e-12, color=CORAL if i == E['k'] else NAVY, lw=1.4)
        a_.axvspan(0.1, 0.4, color=TEAL, alpha=.18)
        a_.set_xlim(0, 3); a_.set_xlabel('Frekuensi (Hz)')
        a_.set_title(f"IMF {i+1}: {E['tabel'][i]['Proporsi pita napas (%)']:.0f}% di pita napas")
    st.pyplot(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.4), constrained_layout=True)
    ax[0].plot(E['f'], E['p'], color=CORAL, lw=1.8)
    ax[0].axvspan(0.1, 0.4, color=TEAL, alpha=.15)
    ax[0].axvline(E['f_peak'], color=NAVY, ls='--', label=f"{E['f_peak']:.3f} Hz → {E['rr']:.1f}/menit")
    ax[0].set_xlim(0, 1); ax[0].legend(); ax[0].set_xlabel('Frekuensi (Hz)')
    ax[0].set_title(f"PSD IMF {E['k']+1} (terpilih)")
    tt = E['t'][1:]
    ax[1].plot(tt, E['f_inst'] * 60, color=TEAL, lw=1.2, alpha=.8)
    ax[1].axhline(E['rr_hilbert'], color=NAVY, ls='--', label=f"Median {E['rr_hilbert']:.1f}/menit")
    ax[1].set_ylim(0, 40); ax[1].set_xlabel('Waktu (s)'); ax[1].set_ylabel('napas/menit'); ax[1].legend()
    ax[1].set_title('Frekuensi sesaat (Hilbert)')
    st.pyplot(fig)

# ---------------- TAB 4: SEMUA ROI ----------------
with tab4:
    rows = []
    for cc in kolom:
        r = proses(fb, cc, fs, pakai_valid, level, f_lo, f_hi, sg_win, sd_thr, max_it)
        rows.append({'ROI': nama_roi[cc], 'RR DWT': r['dwt']['rr'], 'IMF EMD': r['emd']['k'] + 1,
                     'RR EMD': r['emd']['rr'], 'RR EMD-Hilbert': r['emd']['rr_hilbert']})
    rk = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    xx, w = np.arange(len(rk)), 0.26
    for j, (k_, c_) in enumerate([('RR DWT', BLUE), ('RR EMD', CORAL), ('RR EMD-Hilbert', TEAL)]):
        bars = ax.bar(xx + (j - 1) * w, rk[k_], w, color=c_, label=k_.replace('RR ', ''))
        ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=2)
    ax.set_xticks(xx, rk['ROI']); ax.set_ylabel('napas/menit'); ax.legend(ncol=3, loc='upper left')
    ax.axhspan(12, 20, color=GOLD, alpha=.08)
    ax.set_title('Respiratory rate per ROI (area kuning: rentang normal dewasa istirahat 12–20)')
    st.pyplot(fig)
    st.dataframe(rk.style.format({'RR DWT': '{:.1f}', 'RR EMD': '{:.1f}', 'RR EMD-Hilbert': '{:.1f}'}),
                 hide_index=True, width='stretch')
    st.download_button("⬇️ Download hasil (CSV)", rk.to_csv(index=False).encode('utf-8'),
                       "hasil_respiratory_rate.csv", "text/csv")

# ---------------- TAB 5: CARA KERJA ----------------
with tab5:
    k1, k2 = st.columns(2)
    with k1:
        st.markdown(f"""#### 🌊 DWT — ayakan dengan lubang tetap
Sinyal dibagi dua berulang kali: setengah frekuensi atas jadi **detail (D)**, setengah bawah jadi **aproksimasi (A)**,
lalu A dibagi lagi. Dengan Fs {fs:.0f} Hz dan level {level}, A{level} pasti berisi
0 – {fs/2**(level+1):.3f} Hz, apa pun isi sinyalnya. Semua D dibuang, A{level} dianggap napas.

**Kelebihan:** stabil dan matematis. **Kekurangan:** pilihan wavelet & level menentukan hasil.""")
    with k2:
        st.markdown("""#### 🧅 EMD — mengupas bawang
Tidak ada pita yang ditentukan di awal. EMD menarik garis lewat semua puncak dan semua lembah,
mengambil garis tengahnya (bagian lambat), lalu mengurangkannya. Yang tersisa adalah gelombang
**paling cepat** = IMF 1. Sisanya dikupas lagi → IMF 2, IMF 3, … sampai tinggal tren.

**Kelebihan:** adaptif, cocok untuk sinyal biologis. **Kekurangan:** sensitif noise (*mode mixing*).""")
    st.markdown("""#### Dari komponen napas ke angka RR
Setelah komponen napas didapat, spektrumnya dihitung, lalu dicari **frekuensi puncak di 0,1–0,4 Hz**.
Frekuensi dalam Hz berarti *kali per detik*, jadi **RR = f<sub>peak</sub> × 60** (napas per menit).
Contoh: 0,164 Hz × 60 = 9,8 napas/menit.""", unsafe_allow_html=True)
