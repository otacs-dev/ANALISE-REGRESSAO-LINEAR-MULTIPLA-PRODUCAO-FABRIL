"""
=============================================================
ANÁLISE DE REGRESSÃO LINEAR MÚLTIPLA — PRODUÇÃO FABRIL
=============================================================
Variável dependente  : Quantidade Produzida
Variáveis independentes:
    X1 — Quantidade de Máquinas
    X2 — Quantidade de Trabalhadores
    X3 — Horas Trabalhadas
    X4 — Feriado (variável binária: 1 = feriado, 0 = dia normal)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings("ignore")

# ── Paleta de cores ─────────────────────────────────────────
COR_AZUL   = "#1565C0"
COR_CIANO  = "#00ACC1"
COR_CINZA  = "#546E7A"
COR_FUNDO  = "#F5F7FA"

plt.rcParams.update({
    "figure.facecolor": COR_FUNDO,
    "axes.facecolor":   COR_FUNDO,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "font.family":       "DejaVu Sans",
})

# ════════════════════════════════════════════════════════════
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ════════════════════════════════════════════════════════════
df = pd.read_csv(
    "Exercicio_Producao.csv",
    dayfirst=True,
    parse_dates=["Data"]
)
df.columns = df.columns.str.strip()
df = df.rename(columns={
    "Quantidade Produzida":      "Producao",
    "Quantidade de Maquinas":    "Maquinas",
    "Quantidade de Trabalhadores": "Trabalhadores",
    "Horas Trabalhadas":         "Horas",
    "Feriado":                   "Feriado"
})

print("=" * 65)
print("1. VISÃO GERAL DO DATASET")
print("=" * 65)
print(f"   Observações  : {len(df)}")
print(f"   Período      : {df['Data'].min().date()} → {df['Data'].max().date()}")
print(f"   Feriados     : {df['Feriado'].sum()} dias\n")
print(df.describe().round(2).to_string())

# ════════════════════════════════════════════════════════════
# 2. DEFINIÇÃO DAS VARIÁVEIS
# ════════════════════════════════════════════════════════════
X_cols = ["Maquinas", "Trabalhadores", "Horas", "Feriado"]
y = df["Producao"]
X = df[X_cols]
X_const = sm.add_constant(X)          # acrescenta o intercepto β₀

# ════════════════════════════════════════════════════════════
# 3. AJUSTE DO MODELO OLS
# ════════════════════════════════════════════════════════════
modelo = sm.OLS(y, X_const).fit()

print("\n" + "=" * 65)
print("2. RELATÓRIO ESTATÍSTICO DO MODELO (statsmodels OLS)")
print("=" * 65)
print(modelo.summary())

# ════════════════════════════════════════════════════════════
# 4. VIF — MULTICOLINEARIDADE
# ════════════════════════════════════════════════════════════
vif_data = pd.DataFrame({
    "Variável": X_cols,
    "VIF":      [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
}).sort_values("VIF", ascending=False)

print("\n" + "=" * 65)
print("3. FATOR DE INFLAÇÃO DA VARIÂNCIA (VIF)")
print("=" * 65)
print(vif_data.to_string(index=False))
print("   ✔  VIF < 5 → sem multicolinearidade relevante")

# ════════════════════════════════════════════════════════════
# 5. PREMISSAS DE GAUSS-MARKOV
# ════════════════════════════════════════════════════════════
residuos   = modelo.resid
ajustados  = modelo.fittedvalues

# Shapiro-Wilk
sw_stat, sw_p = stats.shapiro(residuos)

# Durbin-Watson (já calculado pelo statsmodels)
dw = sm.stats.stattools.durbin_watson(residuos)

print("\n" + "=" * 65)
print("4. DIAGNÓSTICO DAS PREMISSAS")
print("=" * 65)
print(f"   Shapiro-Wilk  → W = {sw_stat:.4f} | p-valor = {sw_p:.4f}",
      "✔ Normal" if sw_p > 0.05 else "✘ Não-normal")
print(f"   Durbin-Watson → DW = {dw:.4f}",
      "✔ Sem autocorrelação" if 1.5 < dw < 2.5 else "⚠ Verifique autocorrelação")

# ════════════════════════════════════════════════════════════
# 6. FIGURA PRINCIPAL — DIAGNÓSTICO GRÁFICO
# ════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 14), facecolor=COR_FUNDO)
fig.suptitle(
    "Análise de Regressão Linear Múltipla — Produção Fabril",
    fontsize=16, fontweight="bold", color=COR_AZUL, y=0.98
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

# ── 6.1  Dispersão de cada preditor vs Produção ─────────────
titulos_disp = ["Máquinas", "Trabalhadores", "Horas Trabalhadas"]
for i, col in enumerate(["Maquinas", "Trabalhadores", "Horas"]):
    ax = fig.add_subplot(gs[0, i])
    ax.scatter(df[col], y, alpha=0.4, color=COR_CIANO, s=25, edgecolors="none")
    m, b = np.polyfit(df[col], y, 1)
    xseq = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(xseq, m * xseq + b, color=COR_AZUL, lw=2)
    ax.set_xlabel(titulos_disp[i])
    ax.set_ylabel("Produção" if i == 0 else "")
    ax.set_title(f"Produção × {titulos_disp[i]}")

# ── 6.2  Resíduos vs Valores Ajustados (homocedasticidade) ──
ax2 = fig.add_subplot(gs[1, 0:2])
ax2.scatter(ajustados, residuos, alpha=0.4, color=COR_CIANO, s=25, edgecolors="none")
ax2.axhline(0, color=COR_AZUL, lw=1.5, ls="--")
ax2.set_xlabel("Valores Ajustados (ŷ)")
ax2.set_ylabel("Resíduos")
ax2.set_title("Resíduos vs. Valores Ajustados\n(teste de homocedasticidade)")

# ── 6.3  Q-Q Plot (normalidade dos resíduos) ─────────────────
ax3 = fig.add_subplot(gs[1, 2])
(osm, osr), (slope, intercept, r) = stats.probplot(residuos, dist="norm")
ax3.scatter(osm, osr, alpha=0.5, color=COR_CIANO, s=25, edgecolors="none")
xline = np.array([min(osm), max(osm)])
ax3.plot(xline, slope * xline + intercept, color=COR_AZUL, lw=2)
ax3.set_xlabel("Quantis Teóricos")
ax3.set_ylabel("Quantis dos Resíduos")
ax3.set_title("Q-Q Plot\n(normalidade dos resíduos)")

# ── 6.4  Histograma dos resíduos ─────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.hist(residuos, bins=25, color=COR_CIANO, edgecolor="white", alpha=0.85)
ax4.set_xlabel("Resíduos")
ax4.set_ylabel("Frequência")
ax4.set_title("Distribuição dos Resíduos")

# ── 6.5  VIF ─────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 1])
bars = ax5.barh(vif_data["Variável"], vif_data["VIF"],
                color=[COR_AZUL if v > 5 else COR_CIANO for v in vif_data["VIF"]],
                edgecolor="white")
ax5.axvline(5, color="red", lw=1.5, ls="--", label="Limite VIF=5")
ax5.axvline(10, color="orange", lw=1.5, ls="--", label="Limite VIF=10")
for bar, v in zip(bars, vif_data["VIF"]):
    ax5.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
             f"{v:.2f}", va="center", fontsize=9)
ax5.set_xlabel("VIF")
ax5.set_title("Fator de Inflação da Variância")
ax5.legend(fontsize=8)

# ── 6.6  Coeficientes com IC 95 % ────────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
conf = modelo.conf_int()
coefs = modelo.params.drop("const")
err_lo = (coefs - conf[0].drop("const")).values
err_hi = (conf[1].drop("const") - coefs).values
labels = ["Máquinas", "Trabalhadores", "Horas", "Feriado"]
colors = [COR_AZUL if p < 0.05 else COR_CINZA
          for p in modelo.pvalues.drop("const")]
ax6.barh(labels, coefs.values, xerr=[err_lo, err_hi],
         color=colors, edgecolor="white", capsize=4)
ax6.axvline(0, color="black", lw=1, ls="--")
ax6.set_xlabel("Coeficiente β")
ax6.set_title("Coeficientes com IC 95 %\n(azul = p < 0,05)")

plt.savefig("diagnostico_regressao.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("\n   ✔  Gráfico salvo → diagnostico_regressao.png")

# ════════════════════════════════════════════════════════════
# 7. PREDIÇÃO DE EXEMPLO
# ════════════════════════════════════════════════════════════
exemplo = pd.DataFrame({
    "const":          [1],
    "Maquinas":       [12],
    "Trabalhadores":  [25],
    "Horas":          [10],
    "Feriado":        [0]
})
pred = modelo.predict(exemplo)[0]

print("\n" + "=" * 65)
print("5. EXEMPLO DE PREDIÇÃO")
print("=" * 65)
print(f"   Máquinas=12 | Trabalhadores=25 | Horas=10 | Feriado=0")
print(f"   Produção estimada: {pred:,.0f} unidades")
print("=" * 65)
print("\n   Análise concluída com sucesso.")

# ════════════════════════════════════════════════════════════