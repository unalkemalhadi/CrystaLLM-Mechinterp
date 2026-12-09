import numpy as np
import matplotlib.pyplot as plt

# Katman 5 ve 6 için elde ettiğin Recovery (%) değerleri
data = np.array([
    [-9.7, -15.6, 18.0, 15.0,  1.7, -4.5,  -5.2, 25.4],  # Katman 5
    [11.7,   5.8,  0.3, -3.1, -0.3,  6.0, -19.8,  5.7],  # Katman 6
])

katmanlar = ["Katman 5", "Katman 6"]
basliklar = [f"Head {i}" for i in range(8)]

fig, ax = plt.subplots(figsize=(10, 3.6), facecolor="white")

# 0 merkezli kırmızı-mavi renk haritası (Pozitif: Kırmızı, Negatif: Mavi, Nötr: Beyaz)
im = ax.imshow(data, cmap="RdBu_r", vmin=-26, vmax=26, aspect="auto")

# Eksen etiketleri
ax.set_xticks(np.arange(len(basliklar)))
ax.set_yticks(np.arange(len(katmanlar)))
ax.set_xticklabels(basliklar, fontsize=11, fontweight="bold")
ax.set_yticklabels(katmanlar, fontsize=11, fontweight="bold")

# Her kutunun içine yüzde değerini yaz
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        val = data[i, j]
        renk = "white" if abs(val) > 14 else "black"
        ax.text(j, i, f"{val:+.1f}%", ha="center", va="center",
                color=renk, fontsize=11, fontweight="bold")

# Renk skalası (colorbar)
cbar = plt.colorbar(im, ax=ax, pad=0.02)
cbar.set_label("Kazanılan Etki / Recovery (%)", fontsize=10)

ax.set_title("Activation Patching: Dikkat Başlıklarının Nedensel Etkisi (Na4Cl4 → NaCl)",
             fontsize=13, fontweight="bold", pad=12)

plt.tight_layout()
plt.savefig("activation_patching_heatmap.png", dpi=300, facecolor="white")
print("Grafik kaydedildi: activation_patching_heatmap.png")
