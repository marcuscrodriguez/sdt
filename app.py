import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ---------------------------
# Page Setup
# ---------------------------
st.set_page_config(layout="wide")
plt.rcParams.update({"font.size": 9})

st.title("Signal Detection Theory: Interactive Explorer")
st.markdown('by: Marcus C. Rodriguez — [www.marcusc.com](https://www.marcusc.com)')
# ---------------------------
# Sliders
# ---------------------------
col1, col2 = st.columns(2)

with col1:
    d_prime = st.slider("d′ (Sensitivity)", 0.0, 4.0, 1.0, 0.1)

with col2:
    criterion = st.slider("Criterion (c)", -2.0, 4.0, 0.5, 0.1)

# ---------------------------
# Distributions
# ---------------------------
sigma = 1  
min_x = min(0, d_prime) - 3 * sigma
max_x = max(0, d_prime) + 3 * sigma
x = np.linspace(min_x, max_x, 1000)

noise = norm.pdf(x, 0, 1)
signal = norm.pdf(x, d_prime, 1)

# ---------------------------
# Probabilities
# ---------------------------
hit = 1 - norm.cdf(criterion, d_prime, 1)
miss = norm.cdf(criterion, d_prime, 1)
fa = 1 - norm.cdf(criterion, 0, 1)
cr = norm.cdf(criterion, 0, 1)

# ---------------------------
# Layout for plots
# ---------------------------
col1, col2 = st.columns(2)

# ---------------------------
# Plot 1: Distributions
# ---------------------------
with col1:
    fig1, ax1 = plt.subplots(figsize=(5, 3), dpi=100)

    ax1.plot(x, noise, label="Noise", linewidth=2)
    ax1.plot(x, signal, label="Signal", linewidth=2)

    ax1.axvline(criterion, linestyle="--", label="Criterion")

    # Shaded regions
    ax1.fill_between(x, signal, where=(x > criterion), alpha=0.3)
    ax1.fill_between(x, signal, where=(x <= criterion), alpha=0.1)

    ax1.fill_between(x, noise, where=(x > criterion), alpha=0.3)
    ax1.fill_between(x, noise, where=(x <= criterion), alpha=0.1)

    ax1.set_title("Signal vs Noise Distributions")
    ax1.set_xlabel("Decision Variable (Evidence Axis)")
    ax1.set_ylabel("Probability Density")
    ax1.legend(fontsize=8)
    ax1.set_xlim(-3, 6)

    st.pyplot(fig1)

# ---------------------------
# Plot 2: Confusion Matrix
# ---------------------------
with col2:
    st.subheader("Confusion Matrix")

    matrix = np.array([
        [hit, miss],
        [fa, cr]
    ])

    labels = np.array([
        ["Hit", "Miss"],
        ["False Alarm", "Correct Rejection"]
    ])

    fig2, ax2 = plt.subplots(figsize=(3, 3), dpi=100)

    heatmap = ax2.imshow(matrix)

    for i in range(2):
        for j in range(2):
            ax2.text(
                j, i,
                f"{labels[i, j]}\n{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                fontweight='bold'
            )

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Respond YES", "Respond NO"])
    ax2.tick_params(axis='x', labelsize=6)

    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Signal Present", "Signal Absent"])
    ax2.tick_params(axis='y', labelsize=6)

    fig2.colorbar(heatmap, ax=ax2, fraction=0.035, pad=0.02)

    st.pyplot(fig2)

# ---------------------------
# ROC Curve
# ---------------------------
st.subheader("Receiver Operating Characteristic Curve")
st.text("The ROC curve shows the tradeoff between detecting signals and falsely detecting noise as the decision threshold changes.")
fig3, ax3 = plt.subplots(figsize=(3, 2), dpi=90)

criteria = np.linspace(-3, 5, 100)
hits = 1 - norm.cdf(criteria, d_prime, 1)
fas = 1 - norm.cdf(criteria, 0, 1)

ax3.plot(fas, hits, linewidth=1.5, label="ROC Curve")
ax3.scatter(fa, hit, s=20, label="Current Point")

ax3.set_xlabel("False Alarm Rate", fontsize=7)
ax3.set_ylabel("Hit Rate", fontsize=7)
ax3.set_title("ROC Space", fontsize=8)

ax3.tick_params(labelsize=7)
ax3.legend(fontsize=6)

ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)

# Constrain width
col1, col2, col3 = st.columns([1, 2,1])
with col2:
    st.pyplot(fig3)

# ---------------------------
# Metrics
# ---------------------------
st.subheader("Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Hit", f"{hit:.3f}")
col2.metric("Miss", f"{miss:.3f}")
col3.metric("False Alarm", f"{fa:.3f}")
col4.metric("Correct Rejection", f"{cr:.3f}")
