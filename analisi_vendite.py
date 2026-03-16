import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend non-interattivo (nessuna finestra richiesta)
import matplotlib.pyplot as plt

# ============================================================
# PARTE 1 – Il file vendite.csv è già stato creato a parte
# ============================================================

# ============================================================
# PARTE 2 – Importazione con Pandas
# ============================================================

print("=" * 60)
print("PARTE 2 – Importazione del dataset")
print("=" * 60)

df = pd.read_csv("vendite.csv", parse_dates=["Data"])

print("\nPrime 5 righe:")
print(df.head())

print(f"\nDimensioni (righe x colonne): {df.shape}")

print("\nInformazioni generali:")
df.info()

# ============================================================
# PARTE 3 – Elaborazioni con Pandas
# ============================================================

print("\n" + "=" * 60)
print("PARTE 3 – Elaborazioni con Pandas")
print("=" * 60)

# Colonna Incasso
df["Incasso"] = df["Quantità"] * df["Prezzo_unitario"]

print("\nIncasso totale della catena: €", round(df["Incasso"].sum(), 2))

print("\nIncasso medio per negozio:")
print(df.groupby("Negozio")["Incasso"].mean().round(2))

print("\nTop 3 prodotti più venduti (quantità totale):")
top3 = df.groupby("Prodotto")["Quantità"].sum().sort_values(ascending=False).head(3)
print(top3)

print("\nIncasso medio per Negozio e Prodotto:")
print(df.groupby(["Negozio", "Prodotto"])["Incasso"].mean().round(2))

# ============================================================
# PARTE 4 – Uso di NumPy
# ============================================================

print("\n" + "=" * 60)
print("PARTE 4 – Elaborazioni con NumPy")
print("=" * 60)

q = df["Quantità"].to_numpy()

media = np.mean(q)
minimo = np.min(q)
massimo = np.max(q)
std = np.std(q)

print(f"\nMedia quantità    : {media:.2f}")
print(f"Minimo quantità   : {minimo}")
print(f"Massimo quantità  : {massimo}")
print(f"Dev. standard     : {std:.2f}")

perc_sopra_media = np.sum(q > media) / len(q) * 100
print(f"Vendite sopra media: {perc_sopra_media:.1f}%")

# Array 2D Quantità + Prezzo_unitario → calcolo incasso per riga
arr_2d = np.column_stack([df["Quantità"].to_numpy(), df["Prezzo_unitario"].to_numpy()])
incasso_numpy = arr_2d[:, 0] * arr_2d[:, 1]

differenza_max = np.max(np.abs(incasso_numpy - df["Incasso"].to_numpy()))
print(f"\nVerifica incasso NumPy vs Pandas – differenza massima: {differenza_max:.6f}")
if differenza_max < 1e-6:
    print("I risultati coincidono perfettamente.")

# ============================================================
# PARTE 5 – Visualizzazioni con Matplotlib
# ============================================================

print("\n" + "=" * 60)
print("PARTE 5 – Grafici (salvati come file PNG)")
print("=" * 60)

# --- Grafico 1: incasso totale per negozio (barre) ---
fig1, ax1 = plt.subplots(figsize=(8, 5))
incasso_negozio = df.groupby("Negozio")["Incasso"].sum().sort_values(ascending=False)
incasso_negozio.plot(kind="bar", ax=ax1, color="steelblue", edgecolor="black")
ax1.set_title("Incasso totale per negozio")
ax1.set_xlabel("Negozio")
ax1.set_ylabel("Incasso (€)")
ax1.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig("grafico_barre_negozi.png", dpi=150)
plt.close()
print("Salvato: grafico_barre_negozi.png")

# --- Grafico 2: percentuale incassi per prodotto (torta) ---
fig2, ax2 = plt.subplots(figsize=(7, 7))
incasso_prodotto = df.groupby("Prodotto")["Incasso"].sum()
ax2.pie(
    incasso_prodotto,
    labels=incasso_prodotto.index,
    autopct="%1.1f%%",
    startangle=140,
)
ax2.set_title("Percentuale incassi per prodotto")
plt.tight_layout()
plt.savefig("grafico_torta_prodotti.png", dpi=150)
plt.close()
print("Salvato: grafico_torta_prodotti.png")

# --- Grafico 3: andamento giornaliero incassi (linee) ---
fig3, ax3 = plt.subplots(figsize=(10, 5))
incasso_giornaliero = df.groupby("Data")["Incasso"].sum().sort_index()
incasso_giornaliero.plot(kind="line", ax=ax3, marker="o", color="darkorange")
ax3.set_title("Andamento giornaliero degli incassi")
ax3.set_xlabel("Data")
ax3.set_ylabel("Incasso (€)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("grafico_linee_giornaliero.png", dpi=150)
plt.close()
print("Salvato: grafico_linee_giornaliero.png")

# ============================================================
# PARTE 6 – Analisi Avanzata
# ============================================================

print("\n" + "=" * 60)
print("PARTE 6 – Analisi Avanzata")
print("=" * 60)

# Mappa prodotto → categoria
categoria_map = {
    "Smartphone": "Informatica",
    "Laptop": "Informatica",
    "Tablet": "Informatica",
    "TV": "Elettrodomestici",
    "Cuffie": "Audio",
}
df["Categoria"] = df["Prodotto"].map(categoria_map)

print("\nIncasso totale per categoria:")
print(df.groupby("Categoria")["Incasso"].sum().round(2))

print("\nQuantità media venduta per categoria:")
print(df.groupby("Categoria")["Quantità"].mean().round(2))

df.to_csv("vendite_analizzate.csv", index=False)
print("\nFile 'vendite_analizzate.csv' salvato con successo.")

# ============================================================
# PARTE 7 – Estensioni
# ============================================================

print("\n" + "=" * 60)
print("PARTE 7 – Estensioni")
print("=" * 60)

# --- Grafico combinato: incasso medio per categoria + quantità media ---
fig4, ax4 = plt.subplots(figsize=(8, 5))
cat_incasso = df.groupby("Categoria")["Incasso"].mean()
cat_quantita = df.groupby("Categoria")["Quantità"].mean()

categorie = cat_incasso.index
x = range(len(categorie))

bars = ax4.bar(x, cat_incasso, color=["steelblue", "seagreen", "tomato"], edgecolor="black", label="Incasso medio (€)")
ax4.set_xticks(list(x))
ax4.set_xticklabels(categorie)
ax4.set_ylabel("Incasso medio (€)")
ax4.set_title("Incasso medio e Quantità media per categoria")

ax5 = ax4.twinx()
ax5.plot(list(x), cat_quantita.values, color="darkred", marker="D", linewidth=2, label="Quantità media")
ax5.set_ylabel("Quantità media")

lines1, labels1 = ax4.get_legend_handles_labels()
lines2, labels2 = ax5.get_legend_handles_labels()
ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

plt.tight_layout()
plt.savefig("grafico_combinato_categorie.png", dpi=150)
plt.close()
print("Salvato: grafico_combinato_categorie.png")


def top_n_prodotti(n: int) -> pd.Series:
    """Restituisce i n prodotti più venduti per incasso totale."""
    return (
        df.groupby("Prodotto")["Incasso"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
    )


print(f"\nTop 3 prodotti per incasso totale:")
print(top_n_prodotti(3))

print(f"\nTop 5 prodotti per incasso totale:")
print(top_n_prodotti(5))
