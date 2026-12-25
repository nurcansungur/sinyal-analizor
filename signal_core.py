"""Proje 1 - Çekirdek hesaplamalar (arayüzden bağımsız)."""
import ast
import numpy as np

IZINLI = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
          "sqrt": np.sqrt, "abs": np.abs, "log": np.log, "sign": np.sign,
          "pi": np.pi, "e": np.e}
IZINLI_DUGUM = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
                ast.Call, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div,
                ast.Pow, ast.USub, ast.UAdd, ast.Mod)


def guvenli_degerlendir(ifade, t):
    """x(t) ifadesini güvenli biçimde t dizisi üzerinde hesaplar."""
    ifade = ifade.replace("^", "**")
    agac = ast.parse(ifade, mode="eval")
    for dugum in ast.walk(agac):
        if not isinstance(dugum, IZINLI_DUGUM):
            raise ValueError(f"İzin verilmeyen ifade: {type(dugum).__name__}")
        if isinstance(dugum, ast.Name) and dugum.id not in IZINLI and dugum.id != "t":
            raise ValueError(f"Bilinmeyen isim: {dugum.id}")
        if isinstance(dugum, ast.Call) and not isinstance(dugum.func, ast.Name):
            raise ValueError("Yalnızca sin, cos, exp gibi fonksiyonlar kullanılabilir.")
    x = eval(compile(agac, "<x(t)>", "eval"), {"__builtins__": {}}, {**IZINLI, "t": t})
    return np.broadcast_to(np.asarray(x, dtype=float), t.shape).copy()


def analiz(ifade, fs, T):
    """Örnekler, FFT alır; tek taraflı genlik spektrumunu döndürür."""
    N = int(round(fs * T))
    if N < 4:
        raise ValueError("Çok az örnek var (N < 4). fs·T değerini artırın.")
    n = np.arange(N)
    t = n / fs                               # t_n = n / fs
    x = guvenli_degerlendir(ifade, t)        # x[n] = x(n/fs)

    X = np.fft.rfft(x)                       # tek taraflı DFT (k = 0..N/2)
    f = np.fft.rfftfreq(N, d=1 / fs)         # f_k = k·fs/N
    genlik = 2 * np.abs(X) / N               # 2/N: negatif frekans enerjisi eklenir
    genlik[0] /= 2                           # DC: tek başına, 1/N
    if N % 2 == 0:
        genlik[-1] /= 2                      # Nyquist bini de tek başına
    faz = np.angle(X)
    return dict(N=N, t=t, x=x, f=f, genlik=genlik, faz=faz,
                df=fs / N, nyquist=fs / 2)


def tepeler(sonuc, esik_oran=0.05):
    """DC bileşeni ve baskın frekansları (yerel tepeler) bulur."""
    f, a, faz = sonuc["f"], sonuc["genlik"], sonuc["faz"]
    dc = a[0]
    govde = a[1:]
    esik = esik_oran * (govde.max() if len(govde) else 0)
    satirlar = []
    for k in range(1, len(a) - 1):
        if a[k] > a[k - 1] and a[k] >= a[k + 1] and a[k] > max(esik, 1e-9):
            # x = A cos(2πft + φ) = a_k cos(.) + b_k sin(.)  -> a_k=A cosφ, b_k=-A sinφ
            satirlar.append(dict(frekans=f[k], genlik=a[k], faz=faz[k],
                                 kosinus_kat=a[k] * np.cos(faz[k]),
                                 sinus_kat=-a[k] * np.sin(faz[k])))
    satirlar.sort(key=lambda s: -s["genlik"])
    return dc, satirlar
