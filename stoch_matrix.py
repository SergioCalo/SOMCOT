
import numpy as np
import time
from utils import generate_replay_buffer

def discounted_transition_occupancy(initial_distribution, transition_kernel, gamma):
    n_states = len(initial_distribution)
    identity = np.eye(n_states)
    d = np.linalg.solve(identity - gamma * transition_kernel.T, (1-gamma) * initial_distribution)

    rho = np.zeros((n_states, n_states))
    for x in range(n_states):
        for x_prime in range(n_states):
            rho[x, x_prime] = d[x] * transition_kernel[x, x_prime]

    return rho/rho.sum()

def stationary_dist(m: np.array) -> np.ndarray:
  eigen_vals, eigen_vecs = np.linalg.eig(m.T)
  eigen_vec_1 = eigen_vecs[:, np.isclose(eigen_vals, 1)][:, 0]
  return (eigen_vec_1 / eigen_vec_1.sum()).real

def run_matrix(K, Px, Py, C, nu_x0, nu_y0,  eta_0, beta_0, gamma, decay_rate, batch_size, warmup=False):
    nu_0 = nu_x0[:, None] @ nu_y0[:, None].T

    # compute stationary transition distribution of X
    dimX = Px.shape[1]
    dimY = Py.shape[1]

    nu_x = np.tile(stationary_dist(Px)[:, None], (1, dimX)) * Px
    nu_x = nu_x.reshape(dimX * dimX)

    # define matrices Ex, Exp, Ey, Eyp
    Ex = np.repeat(np.eye(dimX), dimX, axis=0)
    Exp = np.tile(np.eye(dimX), (dimX, 1))
    Ey = np.repeat(np.eye(dimY), dimY, axis=0)
    Eyp = np.tile(np.eye(dimY), (dimY, 1))

    # precompute two matrices used frequently
    Dy = np.diag(Py.reshape(dimY * dimY))
    EED = Ey @ Ey.T @ Dy - np.eye(dimY * dimY)
    DEE = Dy @ Ey @ Ey.T - np.eye(dimY * dimY)

    # initialize primal variables (M, L) and dual variables (A, V, W)
    M = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    M_mean = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    L = np.ones((dimX, dimY)) / dimY
    A = np.zeros((dimX, dimY * dimY))
    V = np.zeros((dimX, dimY))
    W = np.zeros((dimX * dimX, dimY))

    rho = discounted_transition_occupancy(nu_x0,Px,gamma)
    samples = np.random.choice(dimX * dimX, 10000000, p=rho.flatten(), replace=True)
    costs = []

    for k in range(K):
        if k<K/5 and warmup:
            eta = eta_0  / (1 + decay_rate * (K-k))**0.5
            beta = beta_0  #/ (1 + decay_rate * 0.2 * (K-k))
        else:
            eta = eta_0 / (1 + decay_rate * k)**0.5
            beta = beta_0  # / (1 + decay_rate * 0.2 * k) ** 0.4

        # sample diagonal matrix from nu_xx
        vx = np.zeros(dimX * dimX)
        for i in range(batch_size):
            vx[samples[batch_size * k + i]] += 1
        Dx = np.diag(vx) / batch_size

        # perform SMD on M
        S = Ex @ (C - V) @ Ey.T + Ex @ A @ DEE + gamma * Exp @ V @ Eyp.T - W @ Ey.T
        Mn = M * np.exp(- eta * S)
        Mn = Mn / np.sum(Mn)
        M = Mn
        M_mean = M_mean + ((Mn - M_mean) / (k +1))

        # perform SMD on L
        Ln = L * np.exp(- eta * Ex.T @ Dx @ W)
        L = Ln / np.sum(Ln, 1)[:, None]

        # perform SGA on A
        A = A + beta * Ex.T @ M @ EED

        # perform SGA on V
        V = V + beta * (gamma * Exp.T @ M @ Eyp + (1 - gamma) * nu_0 - Ex.T @ M @ Ey)

        # perform SGA on W
        W = W + beta * (Dx @ Ex @ L - M @ Ey)

        if k%100==0:
            cost = np.sum(C * (Ex.T @ M_mean @ Ey))
            costs.append(cost)

    final_cost = np.sum(C * (Ex.T @ M @ Ey))
    print('final cost: ', np.sum(C * (Ex.T @ M @ Ey)))
    return final_cost, costs




def run_matrix_full(K, Px, Py, C, nu_x0, nu_y0,  eta_0, beta_0, gamma, decay_rate, batch_size, warmup=False):
    st = time.time()
    nu_0 = nu_x0[:, None] @ nu_y0[:, None].T

    # compute stationary transition distribution of X
    dimX = Px.shape[1]
    dimY = Py.shape[1]

    nu_x = np.tile(stationary_dist(Px)[:, None], (1, dimX)) * Px
    nu_x = nu_x.reshape(dimX * dimX)

    nu_y = np.tile(stationary_dist(Py)[:, None], (1, dimY)) * Py
    nu_y = nu_y.reshape(dimY * dimY)

    # define matrices Ex, Exp, Ey, Eyp
    Ex = np.repeat(np.eye(dimX), dimX, axis=0)
    Exp = np.tile(np.eye(dimX), (dimX, 1))
    Ey = np.repeat(np.eye(dimY), dimY, axis=0)
    Eyp = np.tile(np.eye(dimY), (dimY, 1))

    # precompute two matrices used frequently
    Dy = np.diag(Py.reshape(dimY * dimY))
    EED = Ey @ Ey.T @ Dy - np.eye(dimY * dimY)
    DEE = Dy @ Ey @ Ey.T - np.eye(dimY * dimY)

    # initialize primal variables (M, L) and dual variables (A, V, W)
    M = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    M_mean = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    L_mean = np.ones((dimX, dimY)) / dimY
    L = np.ones((dimX, dimY)) / dimY
    G = np.ones((dimX, dimY)) / dimX
    G_mean = np.ones((dimX, dimY)) / dimX
    A = np.zeros((dimX, dimY * dimY))
    V = np.zeros((dimX, dimY))
    W = np.zeros((dimX * dimX, dimY))

    rho_x = discounted_transition_occupancy(nu_x0,Px,gamma)
    rho_y = discounted_transition_occupancy(nu_y0,Py,gamma)

    samples_x = np.random.choice(dimX * dimX, 20000000, p=rho_x.flatten(), replace=True)
    samples_y = np.random.choice(dimY * dimY, 20000000, p=rho_y.flatten(), replace=True)

    print(samples_x)
    etas = []
    costs = []
    costs_last = []

    for k in range(K):
        #eta *= 0.9995
        if k<K/5 and warmup:
            eta = eta_0  / (1 + decay_rate * (K-k))**0.5
            beta = beta_0  #/ (1 + decay_rate * 0.2 * (K-k))
        else:
            eta = eta_0 / (1 + decay_rate * k)**0.5
            beta = beta_0  # / (1 + decay_rate * 0.2 * k) ** 0.4

        vx = np.zeros(dimX * dimX)
        for i in range(batch_size):
            vx[samples_x[batch_size * k + i]] += 1
        Dx = np.diag(vx) / batch_size

        # sample diagonal matrix from nu_yy
        vy = np.zeros(dimY * dimY)
        for i in range(batch_size):
            vy[samples_y[batch_size * k + i]] += 1
        Dy = np.diag(vy) / batch_size

        # perform SMD on M
        S = Ex @ (C - V) @ Ey.T + Ex @ A @ DEE + gamma * Exp @ V @ Eyp.T - W @ Ey.T
        Mn = M * np.exp(- eta * S)
        Mn = Mn / np.sum(Mn)

        M_mean = M_mean + ((Mn - M_mean) / (k +1))
        M = Mn

        # perform SMD on L
        Ln = L * np.exp(- eta * Ex.T @ Dx @ W)
        L = Ln / np.sum(Ln, 1)[:, None]
        L_mean = L_mean + ((L - L_mean) / (k +1))
        # perform SMD on G
        Gn = G * np.exp(- eta * A @ Dy @ Ey)
        G = Gn / np.sum(Gn, 1)[:, None]
        G_mean = G_mean + ((G - G_mean) / (k +1))

        # perform SGA on A
        A = A + beta * (G @ Ey.T @ Dy - Ex.T @ M)

        # perform SGA on V
        V = V + beta * (gamma * Exp.T @ M @ Eyp + (1 - gamma) * nu_0 - Ex.T @ M @ Ey)

        # perform SGA on W
        W = W + beta * (Dx @ Ex @ L - M @ Ey)
        if k%100==0:
            cost = np.sum(C * (Ex.T @ M_mean @ Ey))
            costs.append(cost)

            cost_last = np.sum(C * (Ex.T @ M @ Ey))
            costs_last.append(cost_last)

            etas.append(eta)

    et = time.time()
    elapsed_time = et - st
    print(f'[INFO] Total elapsed time: {elapsed_time}')

    # print the final cost
    final_cost = np.sum(C * (Ex.T @ M_mean @ Ey))
    print('final cost: ', final_cost)
    return final_cost, costs, costs_last

    # check constraints
    #print(Ex.T @ M @ EED)
    #print(gamma * Exp.T @ M @ Eyp + (1 - gamma) * nu_0 - Ex.T @ M @ Ey)
    #print(Dx @ Ex @ L - M @ Ey)

def run_matrix_alt(K, Px, Py, C, nu_x0, nu_y0,  eta_0, beta_0, gamma, decay_rate, batch_size):
    nu_0 = nu_x0[:, None] @ nu_y0[:, None].T

    dimX = Px.shape[1]
    dimY = Py.shape[1]
      # precompute two matrices used frequently

    # define matrices Ex, Exp, Ey, Eyp
    Ex = np.repeat(np.eye(dimX), dimX, axis=0)
    Exp = np.tile(np.eye(dimX), (dimX, 1))
    Ey = np.repeat(np.eye(dimY), dimY, axis=0)
    Eyp = np.tile(np.eye(dimY), (dimY, 1))

    EEx = Ex @ Ex.T
    EEy = Ey @ Ey.T

  # initialize primal variables (M, L) and dual variables (A, V, W)
    M = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    M_mean = np.ones((dimX * dimX, dimY * dimY)) / (dimX * dimX * dimY * dimY)
    A = np.zeros((dimX, dimY * dimY))
    V = np.zeros((dimX, dimY))
    W = np.zeros((dimX * dimX, dimY))


    rho_x = discounted_transition_occupancy(nu_x0, Px, gamma)
    rho_y = discounted_transition_occupancy(nu_y0, Py, gamma)

    samples_x = np.random.choice(dimX * dimX, 20000000, p=rho_x.flatten(), replace=True)
    samples_y = np.random.choice(dimY * dimY, 20000000, p=rho_y.flatten(), replace=True)

    print(samples_x)
    costs = []
    costs_last = []

    for k in range(K):
        eta = eta_0 / (1 + decay_rate * k)**0.5
        beta = beta_0
  
        # sample diagonal matrix from nu_x
        vx = np.zeros(dimX * dimX)
        for i in range(batch_size):
          vx[samples_x[batch_size * k + i]] += 1
        Dx = (EEx @ np.diag(vx) - np.diag(EEx @ vx)) / batch_size


        # sample diagonal matrix from nu_y
        vy = np.zeros(dimY * dimY)
        for i in range(batch_size):
          vy[samples_y[batch_size * k + i]] += 1
        Dy = (np.diag(vy) @ EEy - np.diag(EEy @ vy)) / batch_size

        # perform SMD on M
        S = Ex @ (C - V) @ Ey.T + Ex @ A @ Dy + gamma * Exp @ V @ Eyp.T + Dx @ W @ Ey.T
        Mn = M * np.exp(- eta * S)
        Mn = Mn / np.sum(Mn)

        M = Mn
        M_mean = M_mean + ((Mn - M_mean) / (k +1))


        # perform SGA on A
        A = A + beta * Ex.T @ M @ Dy


        # perform SGA on V
        V = V + beta * (gamma * Exp.T @ M @ Eyp + (1 - gamma) * nu_0 - Ex.T @ M @ Ey)

        # perform SGA on W
        W = W + beta * Dx @ M @ Ey

        if k%100==0:
            cost = np.sum(C * (Ex.T @ M_mean @ Ey))
            costs.append(cost)

            cost_last = np.sum(C * (Ex.T @ M @ Ey))
            costs_last.append(cost_last)
    # print the final cost
    final_cost = np.sum(C * (Ex.T @ M_mean @ Ey))
    print('final cost: ', final_cost)

    return final_cost, costs, costs_last
