import numpy as np
from matplotlib import pyplot as plt

N = 512

ts = np.linspace(0, 2, N)
vin = np.cos(2 * np.pi * ts).reshape(-1, 1).T
vplus = 5.

r = np.inf

alpha_R = 110./111.
alpha_F = 10. / 11.

gamma = 0.001
tau = 100

rc = 300
re = 30

def transformed_resolvent_leaky_transistor(x, gamma):
    x = np.asarray(x)

    x1 = x[0, :]
    x2 = x[1, :]

    x1i1 = x1
    x2i2 = x2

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
    t1_case_4 = (x2i2 - v2_case_3) / gamma

    case_4 = np.logical_and(t1_case_4 >= 0., np.logical_and(v1_case_4 <= alpha_F * v2_case_4, np.logical_not(case_1)), np.logical_not(case_3))
    v1[case_4] += v1_case_4[case_4]
    v2[case_4] += v2_case_4[case_4]

    return np.array([v1, v2])

def resolvent_amplifier_term_1(x, gamma):
    A = np.matrix([[rc, 0], [0, re]])

    M = A + (1. / (1 - alpha_R * alpha_F) / gamma) * np.matrix([[1, alpha_R], [alpha_F, 1]])
    return np.linalg.solve(M, x)


def resolvent_amplifier_term_2(x, gamma):
    B = np.matrix([[1, alpha_F], [alpha_R, 1]])

    return np.linalg.inv(B) @ transformed_resolvent_leaky_transistor(x * gamma, gamma)

def chambolle_pock_algorithm(T1, T2, gamma, tau, v, i, sv, si, rel_error, maxits):
    R = np.matrix([[1, -alpha_R], [-alpha_F, 1]])
    Rinv = np.linalg.inv(R)
    A = np.matrix([[rc, 0], [0, re]])

    assert np.min(np.abs(np.linalg.eigvals(A.T @ Rinv + Rinv.T @ A))) >= 0.
    assert gamma * tau * np.square(np.linalg.norm(R)) < 1.

    for iter in range(maxits):
        i_prev = i
        v_prev = v
        i = Rinv @ T1(i / gamma - R.T @ v - sv, gamma)
        v = Rinv.T @ T2(R @ (2 * i - i_prev) + v / tau - si, tau * (1 - alpha_F * alpha_R))
        if np.linalg.norm(i - i_prev, np.inf) / np.linalg.norm(i_prev) < rel_error and np.linalg.norm(v - v_prev, np.inf) / np.linalg.norm(v_prev) < rel_error:
            print(f"Breaking in iter {iter}")
            break
    
    return R @ i, R.T @ v

sv = np.vstack([vplus - vin, -vin])
si = np.zeros_like(sv)

i0 = np.zeros_like(si)
v0 = np.zeros_like(sv)

iss, vs = chambolle_pock_algorithm(resolvent_amplifier_term_1, resolvent_amplifier_term_2, gamma, tau, v0, i0, sv, si, 1e-8, 10_000)

i1 = iss[0, :].T
i2 = iss[1, :].T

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
plt.ylim([-0.05, 0.05])
plt.legend(loc = 'lower left')
plt.savefig(f"figures/amplifier_current.pdf", bbox_inches="tight", dpi=300)
plt.show()

plt.figure(figsize=(7, 4.7))
plt.plot(ts, v1, label=r"$v_1$", color=(0.0,0.6056031611752245,0.9786801175696073), linestyle="solid")
plt.plot(ts, v2, label=r"$v_2$", color=(0.8888735002725198,0.43564919034818994,0.2781229361419438), linestyle="dashed")
plt.xlabel(r"$t$ [s]")
plt.ylabel(r"$v$ [V]")
plt.ylim([-8, 0.5])
plt.legend(loc = 'lower left')
plt.savefig(f"figures/amplifier_voltage.pdf", bbox_inches="tight", dpi=300)
plt.show()