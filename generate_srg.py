from matplotlib import pyplot as plt
import numpy as np

def getang(u, v, x, y):
    a = u - v
    b = x - y
    if np.linalg.norm(a) * np.linalg.norm(b) == 0.:
        ang = 0.
    else:
        ang = np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return ang

def generate_ideal_diode():
    ran = 1000
    a = (np.random.rand() - 1.) * ran
    b = np.random.rand() * ran
    ch = np.random.randint(0, 2)
    if ch == 1:
        a = 0
    else:
        b = 0
    return a, b

def generate_transistor(alpha_R = 110. / 111., alpha_F = 10. / 11., B = "identity"):
    A = np.matrix([[1, - alpha_R], [-alpha_F, 1]])

    if B == "identity":
        B = np.eye(2)
    elif B == "ours":
        B = np.matrix([[1, alpha_F], [alpha_R, 1]])
    elif B == "thera":
        alpha = np.min(np.abs(np.linalg.eigvals(A)))
        kappa = 0.45 * alpha
        B = A + 2 * kappa * np.eye(2)
    else:
        raise NotImplementedError("Provide valid option for B")

    [a, b] = generate_ideal_diode()
    [c, d] = generate_ideal_diode()

    x = np.array([a, c])
    y = A @ np.array([b, d])
    z = B @ x

    return z.T, y

def generate_ryu_fig_5(B = "identity"):
    A = np.matrix([[0.5, 2., 0.], [-0.5, 0.5, 0.], [0., 0., 2.]])

    if B == "identity":
        B = np.eye(3)
    elif B == "ours":
        B = 2 * np.linalg.inv(A.T)
    elif B == "thera":
        alpha = np.min(np.abs(np.linalg.eigvals(A)))
        kappa = 0.45 * alpha
        B = A + 2 * kappa * np.eye(3)
    else:
        raise NotImplementedError("Provide valid option for B")

    ran = 1000
    x = (np.random.rand(3) -0.5) * 2. * ran
    y = A @ x
    z = B @ x

    return z.T, y

def generate_aniso_example_1d():
    # f(x) = 0.25 x^4
    nabla_f = lambda z: np.power(z, 3)
    nabla_phi_star = lambda z : np.arcsinh(z)

    ran = 1000
    gamma = 0.1
    x = (np.random.rand() -0.5) * 2. * ran
    Ax = gamma * nabla_phi_star(nabla_f(x))
    Bx = x - gamma * nabla_phi_star(nabla_f(x))

    return Bx, Ax

def generate_aniso_example_2d(preconditioner = "identity"):
    # f(x) = 0.25 x^4
    nabla_f = lambda z: np.power(z, 3)

    if preconditioner == "identity":
        nabla_phi_star = lambda z : z
    elif preconditioner == "cosh":
        nabla_phi_star = lambda z : np.arcsinh(z)
    elif preconditioner == "clipping":
        nabla_phi_star = lambda z : np.minimum(1., np.maximum(-1., z))

    ran = 10
    gamma = 0.01
    x = (np.random.rand(2) -0.5) * 2. * ran
    Ax = gamma * nabla_phi_star(nabla_f(x))
    Bx = x - gamma * nabla_phi_star(nabla_f(x))

    return Bx.T, Ax

def plot_srg(gen_input_output, N, filename = None, xlim=[-1, 1], ylim=[-1, 1]):
    maxang = 0.
    pts = np.zeros((2 * N, 2))
    for i in range(N):
        x, u = gen_input_output()
        y, v = gen_input_output()

        outputdiff = np.linalg.norm(u - v)
        inputdiff = np.linalg.norm(x - y)
        if inputdiff == 0.:
            continue
        angle = getang(u, v, x, y)
        maxang = np.maximum(maxang, angle)
        c = outputdiff / inputdiff * np.exp(1j * angle)

        pts[2 * i, :] = np.array([np.real(c), np.imag(c)]).flatten()
        pts[2 * i + 1, :] = np.array([np.real(c), -np.imag(c)]).flatten()

    print(np.min(pts[:, 0]))

    if filename is not None:
        np.savetxt("data/" + filename + ".csv", pts, delimiter=",", header="x,y", comments="", fmt='%.3e')

    plt.scatter(pts[:, 0], pts[:, 1])
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.show()

if __name__ == "__main__":
    plot_srg(lambda : generate_transistor(B = "identity"), 1000, xlim = [-1, 1], ylim=[-1, 1], filename="srg_transistor_identity")
    plot_srg(lambda : generate_transistor(B = "thera"), 1000, xlim = [-1, 1], ylim=[-1, 1], filename="srg_transistor_thera")
    plot_srg(lambda : generate_transistor(B = "ours"), 1000, xlim = [-1, 1], ylim=[-1, 1], filename="srg_transistor_ours")

    plot_srg(lambda : generate_ryu_fig_5(B = "identity"), 1000, xlim=[-1.5, 3.5], ylim = [-2.5, 2.5], filename="srg_ryu_identity")
    plot_srg(lambda : generate_ryu_fig_5(B = "thera"), 1000, xlim=[-1.5, 3.5], ylim = [-2.5, 2.5], filename="srg_ryu_thera")
    plot_srg(lambda : generate_ryu_fig_5(B = "ours"), 1000, xlim=[-1.5, 3.5], ylim = [-2.5, 2.5], filename="srg_ryu_ours")

    plot_srg(lambda : generate_aniso_example_2d(preconditioner = "identity"), 1000, xlim=[-1.2, 1.2], ylim=[-1.2, 1.2], filename="srg_aniso_identity")
    plot_srg(lambda : generate_aniso_example_2d(preconditioner = "cosh"), 1000, xlim=[-0.05, 0.05], ylim=[-0.05, 0.05], filename="srg_aniso_cosh")
    plot_srg(lambda : generate_aniso_example_2d(preconditioner = "clipping"), 1000, xlim=[-0.05, 0.05], ylim=[-0.05, 0.05], filename="srg_aniso_clipping")