import pandas as pd
import matplotlib.pyplot as plt

def plot_ticker(ticker, threshold_pct=0.05):
    df = pd.read_csv(f"data/{ticker}.csv", index_col=0, skiprows=[1,2,3], parse_dates=True)
    close = pd.to_numeric(df["Close"], errors="coerce").sort_index().dropna()
    median_price = close.median()
    threshold = median_price * threshold_pct
    anomalos = close[close < threshold]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    ax1.plot(close.index, close.values, linewidth=0.9, color="steelblue")
    ax1.scatter(anomalos.index, anomalos.values, color="red", zorder=5, s=50,
                label=f"{len(anomalos)} valores anomalos")
    ax1.set_title(f"{ticker} - Preco de Fecho (linear) | mediana={median_price:.2f}")
    ax1.set_ylabel("Preco ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(close.index, close.values, linewidth=0.9, color="steelblue")
    ax2.scatter(anomalos.index, anomalos.values, color="red", zorder=5, s=50,
                label=f"{len(anomalos)} valores anomalos")
    ax2.set_yscale("log")
    ax2.set_title(f"{ticker} - Preco de Fecho (logaritmico)")
    ax2.set_ylabel("Preco ($) log")
    ax2.legend()
    ax2.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(f"{ticker}_anomalias.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"{ticker} guardado.")

plot_ticker("MEE")
plot_ticker("PBG")
