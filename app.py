"""BİLG5006 Proje 1 - Matematiksel Sinyal Oluşturucu ve Fourier Analizörü
Çalıştırma:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from signal_core import analiz, tepeler, guvenli_degerlendir

st.set_page_config(page_title="Sinyal ve Fourier Analizörü", layout="wide")
st.title("Matematiksel Sinyal Oluşturucu ve Fourier Analizörü")

# ---------------- Girdiler ----------------
with st.sidebar:
    st.header("Girdiler")
    ifade = st.text_input("x(t) =", "4 + 3*sin(2*pi*10*t) + 2*cos(2*pi*25*t)",
                          help="Kullanılabilir: sin, cos, tan, exp, sqrt, abs, log, pi, ^ veya **")
    fs = st.slider("Örnekleme frekansı fs (Hz)", 10, 2000, 200, step=5)
    T = st.number_input("Kayıt süresi T (s)", 0.1, 20.0, 1.0, step=0.1)
    esik = st.slider("Tepe eşiği (en büyük bileşenin %'si)", 1, 50, 5) / 100
    karsilastir = st.checkbox("İkinci bir fs ile karşılaştır")
    fs2 = st.slider("İkinci fs (Hz)", 10, 2000, 40, step=5) if karsilastir else None

try:
    s = analiz(ifade, fs, T)
    dc, tab = tepeler(s, esik)
    s2 = analiz(ifade, fs2, T) if karsilastir else None
except Exception as hata:
    st.error(f"Hata: {hata}")
    st.stop()

# ---------------- Bilgi satırı ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("N (örnek sayısı)", s["N"])
c2.metric("Nyquist = fs/2", f"{s['nyquist']:.1f} Hz")
c3.metric("Çözünürlük Δf = fs/N", f"{s['df']:.3f} Hz")
c4.metric("DC bileşeni", f"{dc:.3f}")

# ---------------- Zaman bölgesi ----------------
st.subheader("Zaman bölgesi")
t_yogun = np.linspace(0, T, int(min(max(2000, 20 * s["N"]), 50000)))
x_yogun = guvenli_degerlendir(ifade, t_yogun)
fig1, ax1 = plt.subplots(figsize=(10, 3.2))
ax1.plot(t_yogun, x_yogun, color="tab:blue", lw=1, label="Sürekli x(t)")
if s["N"] <= 600:
    ax1.stem(s["t"], s["x"], linefmt="tab:red", markerfmt="o", basefmt=" ",
             label=f"Örnekler x[n] (fs={fs} Hz)")
else:
    ax1.plot(s["t"], s["x"], ".", color="tab:red", ms=2, label="Örnekler x[n]")
ax1.set_xlabel("Zaman (s)"); ax1.set_ylabel("Genlik"); ax1.grid(alpha=.3)
ax1.legend(loc="upper right")
st.pyplot(fig1)

# ---------------- Frekans bölgesi ----------------
st.subheader("Tek taraflı genlik spektrumu")
fig2, ax2 = plt.subplots(figsize=(10, 3.5))
ax2.stem(s["f"], s["genlik"], linefmt="tab:green", markerfmt="o", basefmt=" ",
         label=f"fs = {fs} Hz")
if s2 is not None:
    ax2.stem(s2["f"], s2["genlik"], linefmt="tab:orange", markerfmt="s", basefmt=" ",
             label=f"fs = {fs2} Hz")
for sat in tab[:8]:
    ax2.annotate(f"{sat['frekans']:.1f} Hz", (sat["frekans"], sat["genlik"]),
                 textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
ax2.set_xlabel("Frekans (Hz)"); ax2.set_ylabel("|X[k]|·2/N"); ax2.grid(alpha=.3)
ax2.legend()
st.pyplot(fig2)

if fs / 2 < 1:
    st.warning("Nyquist frekansı çok düşük.")

# ---------------- Tablo ----------------
st.subheader("Baskın frekanslar ve DC bileşeni")
satirlar = [{"Bileşen": "DC", "Frekans (Hz)": 0.0, "Genlik": round(dc, 4),
             "Kosinüs kat.": round(dc, 4), "Sinüs kat.": 0.0, "Faz (rad)": 0.0}]
for sat in tab:
    satirlar.append({"Bileşen": "Tepe", "Frekans (Hz)": round(sat["frekans"], 3),
                     "Genlik": round(sat["genlik"], 4),
                     "Kosinüs kat.": round(sat["kosinus_kat"], 4),
                     "Sinüs kat.": round(sat["sinus_kat"], 4),
                     "Faz (rad)": round(sat["faz"], 3)})
st.dataframe(pd.DataFrame(satirlar), width="stretch", hide_index=True)
st.caption("x(t) = A·cos(2πft+φ) = a·cos(2πft) + b·sin(2πft); a = A·cosφ, b = −A·sinφ. "
           "Örnek: 3 sin(2π10t) için sinüs kat. ≈ 3, 2 cos(2π25t) için kosinüs kat. ≈ 2.")
