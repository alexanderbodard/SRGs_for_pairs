import numpy as np
from matplotlib import pyplot as plt

N = 256

ts = np.linspace(0, 1, N)
i1 = np.sin(2 * np.pi * ts)
i2 = np.cos(2 * np.pi * ts)

r = 10.

alpha_R = 110./111.
alpha_F = 10. / 11.

gamma = r

def transformed_resolvent_leaky_transistor(x, gamma):
    x1 = x[0, :]
    x2 = x[1, :]

    x1i1 = x1+gamma *i1
    x2i2 = x2+gamma *i2

    v1 = np.zeros_like(x1)
    v2 = np.zeros_like(x2)

    ### 4 cases

    # Case 1: 
    cst = 1. / (gamma / r / (1 - alpha_F * alpha_R) - gamma * alpha_F * gamma * alpha_R / r / (1 - alpha_R * alpha_F) / (gamma + r * (1 - alpha_F * alpha_R)) + 1.)

    v1_case_1 = cst * (x1i1 + gamma * alpha_F / (gamma + r * (1 - alpha_F * alpha_R)) * x2i2)
    v2_case_1 = cst * (x2i2 + gamma * alpha_R / (gamma + r * (1 - alpha_F * alpha_R)) * x1i1)

    case_1 = np.logical_and(v1_case_1 <= alpha_F * v2_case_1, v2_case_1 <= alpha_R * v1_case_1)
    v1[case_1] += v1_case_1[case_1]
    v2[case_1] += v2_case_1[case_1]

    # Case 2: adding zero doesn't matter

    # Case 3: 
    v2_case_3 = 1. / (np.square(alpha_F) + gamma / r + 1) * (x2i2 + alpha_F * x1i1)
    v1_case_3 = alpha_F * v2_case_3
    t1_case_3 = (x1i1 - v1_case_3) / gamma

    case_3 = np.logical_and(t1_case_3 >= 0., v2_case_3 <= alpha_R * v1_case_3, np.logical_not(case_1))
    v1[case_3] += v1_case_3[case_3]
    v2[case_3] += v2_case_3[case_3]

    # Case 4:
    v1_case_4 = 1. / (np.square(alpha_R) + gamma / r + 1) * (x1i1 + alpha_R * x2i2)
    v2_case_4 = alpha_R * v1_case_4

    case_4 = np.logical_and(np.logical_and(v1_case_4 <= alpha_F * v2_case_4, np.logical_not(case_1)), np.logical_not(case_3))
    v1[case_4] += v1_case_4[case_4]
    v2[case_4] += v2_case_4[case_4]

    return np.array([v1, v2])

def transformed_resolvent_algorithm(TR, gamma, x0, rel_error, maxits):
    for iter in range(maxits):
        xnext = TR(x0, gamma)
        print(np.linalg.norm(xnext), np.linalg.norm(xnext - x0, np.inf) / np.linalg.norm(x0))
        if np.linalg.norm(xnext - x0, np.inf) / np.linalg.norm(x0) < rel_error:
            print(f"Breaking in iter {iter}")
            break
        x0 = xnext

    # Apply B inverse
    vs = 1. / (1. - alpha_F * alpha_R) * np.matrix([[1, -alpha_F], [-alpha_R, 1]]) * xnext
    
    return vs

# vs = transformed_resolvent_algorithm(transformed_resolvent_leaky_transistor, gamma, np.array([i1.copy(), i2.copy()]), 1e-8, 10_000)
vs = transformed_resolvent_algorithm(transformed_resolvent_leaky_transistor, gamma, np.zeros_like(np.array([i1.copy(), i2.copy()])), 1e-8, 1000)

v1 = vs[0, :].T
v2 = vs[1, :].T

# --- Style setup for publication ---
plt.rcParams.update({
    "font.size": 18,
    "font.family": "serif",
    "text.usetex": True,
    "axes.titlesize": 10,
    "axes.labelsize": 22,
    "legend.fontsize": 24,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "lines.linewidth": 5,
    "lines.markersize": 8,
    "text.usetex": True
})

plt.figure(figsize=(7, 5))
plt.plot(ts, i1, label=r"$i_1$", color=(0.0,0.6056031611752245,0.9786801175696073), linestyle="solid")
plt.plot(ts, i2, label=r"$i_2$", color=(0.8888735002725198,0.43564919034818994,0.2781229361419438), linestyle="dashed")
plt.xlabel(r"$t$ [s]")
plt.ylabel(r"$i$ [A]")
plt.legend()
plt.savefig(f"figures/leaky_transistor_current.pdf", bbox_inches="tight", dpi=300)
plt.show()

plt.figure(figsize=(7, 5.1))
plt.plot(ts, v1, label=r"$v_1$", color=(0.0,0.6056031611752245,0.9786801175696073), linestyle="solid")
plt.plot(ts, v2, label=r"$v_2$", color=(0.8888735002725198,0.43564919034818994,0.2781229361419438), linestyle="dashed")
plt.xlabel(r"$t$ [s]")
plt.ylabel(r"$v$ [V]")
plt.legend()
plt.savefig(f"figures/leaky_transistor_voltage.pdf", bbox_inches="tight", dpi=300)
plt.show()