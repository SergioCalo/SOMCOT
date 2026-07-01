import numpy as np
import matplotlib.pyplot as plt
from numpy import linalg as LA
import random

#utils
def compute_occupancy(P, nu_0, gamma):
  a = (np.eye(P.rows, dtype=int) - gamma * P.transpose())
  b = (1 - gamma) * nu_0
  return np.linalg.solve(a, b)

def stationary_dist(m: np.array) -> np.ndarray:
    eigen_vals, eigen_vecs = np.linalg.eig(m.T)
    eigen_vec_1 = eigen_vecs[:, np.isclose(eigen_vals, 1)][:, 0]
    return (eigen_vec_1 / eigen_vec_1.sum()).real

def normalize_matrix(m: np.array) -> np.array:
    row_sums = m.sum(axis=1)
    m /= row_sums[:, np.newaxis]
    return m

def sample(P, nu_0, X):
  dim = P.shape[0]
  if X==None:
    X = np.random.choice(dim, 1, p=nu_0).item()
  X_prime = np.random.choice(dim, 1, p=P[X]).item()
  return X, X_prime

def create_buffer(size, P, nu_0, gamma):
  occ = compute_occupancy(P, nu_0, gamma)
  return np.random.choice(P.shape[0], size, p=occ)

def sample_nu0(nu_0):
  X = np.random.choice(nu_0.shape[0], 1, p=nu_0).item()
  return X

def sample_one(Px):
  dimX = Px.shape[0]
  nu_x = stationary_dist(Px)
  X = np.random.choice(dimX, 1, p=nu_x).item()
  return X

def sample_from_lambda(lambda_,x):
  dimX = Px.shape[0]
  return np.random.choice(dimX, 1, p=lambda_[x]).item()

def sample_from_mu(mu,x, x_prime):
  flat_distribution = mu[x,x_prime].ravel()
  sampled_index = np.random.choice(np.arange(dimY * dimY), p=flat_distribution)
  y, y_prime = np.unravel_index(sampled_index, (dimY, dimY))
  return y, y_prime

def generate_replay_buffer(size, P, nu_0, gamma):
  buffer = []
  dim = P.shape[0]
  X_prime = None
  for _ in range(size):
    if random.random() <= (1 - gamma):  # restart trajectory
      X_prime = None
    X, X_prime = sample(P, nu_0, X_prime)
    buffer.append((X, X_prime))
  return buffer


#compute useful cuantities
def nu_xx(Px):
  nu_x = stationary_dist(Px)
  return nu_x.reshape(-1, 1) * Px

def joint_mu(Px, Py, mu_conditional):
  dimX = Px.shape[0]
  dimY = Py.shape[0]
  mu_conditional = mu_conditional.reshape((dimX*dimX,dimY*dimY))
  nu_xx_tile = np.tile(nu_xx(Px).flatten(), (dimY*dimY,1)).T
  return mu_conditional*nu_xx_tile

def compute_mu_0(Py, dimX):
  dimY = Py.shape[0]
  nu_y = stationary_dist(Py)
  mu_0 = Py * np.tile(nu_y, (dimY, 1)).T
  mu_0 = np.tile(mu_0.reshape(dimY*dimY), (dimX*dimX, 1))
  mu_0 = mu_0.reshape((dimX,dimX,dimY,dimY))
  return mu_0

def evaluate(mu, Px, Py, cost):
  dimX = Px.shape[0]
  dimY = Py.shape[0]
  mu_ = joint_mu(Px, Py, mu).reshape((dimX,dimX,dimY,dimY)).transpose((0,2,1,3))
  mu_= mu_.reshape((dimX*dimY, dimX*dimY))
  return (mu_ @ cost.flatten()).sum()


#Stoch algorithm
#Gradients dual variables:

def grad_w(x, x_prime, mu, lambda_, dimY):
  grad = lambda_[x] - mu[x,x_prime].sum(1)
  return grad

def grad_V(x, x_prime, mu, nu_0x, nu_0y, dimX,dimY, gamma):
  x_0 = sample_nu0(nu_0x)
  grad = np.zeros((dimX,dimY))
  grad[x_prime]+= gamma * mu[x, x_prime].sum(0)
  grad[x] -= mu[x, x_prime].sum(1)
  grad[x_0] += (1 - gamma) * nu_0y
  return grad

def grad_alpha(x, x_prime, mu, Py):
  dimY = Py.shape[0]
  grad = np.zeros((dimY, dimY))
  #y, y_prime = sample_from_mu(mu,x, x_prime)
  grad += Py * mu[x,x_prime].sum(1)[:, np.newaxis]
  grad -= mu[x,x_prime]
  return grad

def project_onto_l2_ball(x, radius):
  """Project x onto the L2 unit ball (||x||_2 <= 1)."""
  norm = np.linalg.norm(x)
  if norm > radius:
    return x / norm
  return x

#SMD updates on the primal variables:
def update_mu(mu, x, x_prime, A, w, eta, x_dim, y_dim):
  mu[x, x_prime] = mu[x, x_prime] * np.exp(-eta*(A[x, x_prime]-w[x, x_prime]))
  mu = mu.reshape((x_dim*x_dim, y_dim*y_dim))
  mu = normalize_matrix(mu)
  return mu.reshape((x_dim, x_dim, y_dim, y_dim))

def update_lambda(lambda_, x, x_prime, w, eta):
    lambda_[x] = lambda_[x] * np.exp(-eta * w[x,x_prime])
    return normalize_matrix(lambda_)

def Id(batch, dim):
  indicator_matrix = np.zeros((dim, dim))
  for x, y in batch:
    indicator_matrix[x, y] += 1
  return indicator_matrix

def update_lambda_batch(lambda_, batch, w, eta):
  I = Id(batch, lambda_.shape[0])
  gl = w * I[:, :, np.newaxis]
  lambda_ = lambda_ * np.exp(-eta * gl.sum(1))
  return normalize_matrix(lambda_)

def update_mu_batch(mu, batch, A, w, eta, x_dim, y_dim):
  I = Id(batch, mu.shape[0])
  gmu = (A - w[:, :, :, np.newaxis]) * I[:, :, np.newaxis, np.newaxis]
  mu = mu * np.exp(-eta*(gmu))
  mu = mu.reshape((x_dim*x_dim, y_dim*y_dim))
  mu = normalize_matrix(mu)
  return mu.reshape((x_dim, x_dim, y_dim, y_dim))

def update_A(X, X_prime, c, Py, alpha, V, gamma):
    return c[X] + (alpha[X].T @ Py).T - alpha[X] + (gamma*V[X_prime]) - V[X]

def alg(K, w, A, V, alpha, cost, mu, lambda_, nu_0x, nu_0y, eta, beta, gamma, Px, Py, dimX,dimY):
  X_prime = None
  V_radius = 2 * np.sqrt(dimX*dimY)
  alpha_radius = 4 * np.sqrt(dimX*dimX*dimY)
  w_radius = 4 * np.sqrt(dimX*dimY*dimY)
  for k in range(K):
    # sample
    if random.random() <= (1 - gamma):  # restart trajectory
      X_prime = None
    X, X_prime = sample(Px, nu_0x, X_prime)
    if k%100 == 0:
      beta = beta * 0.995
      eta = eta * 0.995

    #SGA on the duals
    w[X,X_prime] += beta * grad_w(X,X_prime, mu, lambda_, dimY)
    alpha[X] += beta * grad_alpha(X,X_prime, mu, Py)
    V += beta * grad_V(X,X_prime, mu, nu_0x, nu_0y, dimX,dimY, gamma)

    w = project_onto_l2_ball(w, w_radius)
    alpha = project_onto_l2_ball(alpha, alpha_radius)
    V = project_onto_l2_ball(V, V_radius)

    #SMD on the primal variables:
    lambda_ = update_lambda(lambda_, X, X_prime, w, eta)
    A[X,X_prime] = update_A(X, X_prime, cost, Py, alpha, V, gamma)
    mu = update_mu(mu, X, X_prime, A, w, eta, dimX, dimY)
  #print('lambda: ', lambda_)
  #print('alpha: ', alpha)
  return mu

def run_stoch(nu_0x, nu_0y, cost, Px, Py, eta, beta, gamma, K):

  dimX = Px.shape[0]
  dimY = Py.shape[0]
  #initialization
  A = np.ones((dimX, dimX,dimY,dimY))/(dimX* dimX * dimY * dimY)
  w = np.zeros((dimX, dimX,dimY))/(dimX* dimX * dimY )
  alpha = np.zeros((dimX,dimY,dimY))/( dimX * dimY * dimY)
  V = np.zeros((dimX,dimY))/(dimX * dimY )

  mu_0 = normalize_matrix(np.ones((dimX,dimX,dimY,dimY)))
  lambda_0 = normalize_matrix(np.ones((dimX,dimY)))
  mu = alg(int(K), w, A, V, alpha, cost, mu_0, lambda_0, nu_0x, nu_0y, eta, beta, gamma, Px, Py, dimX, dimY)
  return mu

def mini_batch_alg(K, batch_size, w, A, V, alpha, cost, mu, lambda_, nu_0x, nu_0y, eta, beta, gamma, Px, Py, dimX,dimY):

  V_radius = 2 * np.sqrt(dimX*dimY)
  alpha_radius = 4 * np.sqrt(dimX*dimX*dimY)
  w_radius = 4 * np.sqrt(dimX*dimY*dimY)

  buffer = generate_replay_buffer(100000, Px, nu_0x, gamma)

  for i in range(K):

    beta = beta * 0.995
    eta = eta * 0.995

    batch = random.sample(buffer, batch_size)
    batch_grad_w = np.zeros(w.shape)
    batch_grad_alpha = np.zeros(alpha.shape)
    batch_grad_V = np.zeros(V.shape)

    for X, X_prime in batch:
      batch_grad_w[X,X_prime] += grad_w(X, X_prime, mu, lambda_, dimY)
      batch_grad_alpha[X] += grad_alpha(X, X_prime, mu, Py)
      batch_grad_V += grad_V(X, X_prime, mu, nu_0x, nu_0y, dimX, dimY, gamma)

    #SGA on the duals
    w += beta * batch_grad_w
    alpha += beta * batch_grad_alpha
    V += beta * batch_grad_V

    w = project_onto_l2_ball(w, w_radius)
    alpha = project_onto_l2_ball(alpha, alpha_radius)
    V = project_onto_l2_ball(V, V_radius)

    for X, X_prime in batch:
      A[X, X_prime] = update_A(X, X_prime, cost, Py, alpha, V, gamma)

    #SMD on the primal variables:
    lambda_ = update_lambda_batch(lambda_, batch, w, eta)
    mu = update_mu_batch(mu, batch, A, w, eta, dimX,dimY)
  print(batch_grad_alpha.sum())
  print(batch_grad_w.sum())
  print(batch_grad_V.sum())
  return mu

def mini_batch_stoch(nu_0x, nu_0y, cost, Px, Py, eta, beta, gamma, K, batch_size):

  dimX = Px.shape[0]
  dimY = Py.shape[0]
  #initialization
  A = np.zeros((dimX, dimX,dimY,dimY))
  w = np.zeros((dimX, dimX,dimY))
  alpha = np.zeros((dimX,dimY,dimY))
  V = np.zeros((dimX,dimY))

  mu_0 = normalize_matrix(np.ones((dimX,dimX,dimY,dimY)))
  lambda_0 = normalize_matrix(np.ones((dimX,dimY)))

  mu = mini_batch_alg(int(K), batch_size, w, A, V, alpha, cost, mu_0, lambda_0, nu_0x, nu_0y, eta, beta, gamma, Px, Py, dimX, dimY)
  return mu



#Function to test the algorithm. K is the order of magintud of the number of episodes. (For instance K=5 means 100000 episodes)
def evaluate_alg(Px, Py, nu_0x, nu_0y, cost, gamma, eta, beta, K, dimX, dimY, distance):
  results = []
  #initialization
  A = np.zeros((dimX, dimX,dimY,dimY))
  w = np.zeros((dimX, dimX,dimY))
  alpha = np.zeros((dimX,dimY,dimY))
  V = np.zeros((dimX,dimY))

  nu_y = stationary_dist(Py)
  mu_0 = compute_mu_0(Py, dimX)
  lambda_0 = np.tile(nu_y, (dimX, 1))

  mu_0 = normalize_matrix(np.ones((dimX,dimX,dimY,dimY)))
  lambda_0 = normalize_matrix(np.ones((dimX,dimY)))

  samples = np.linspace(1,K,num=5)
  for K in samples:
    mu = alg(int(K), w, A, V, alpha, cost, mu_0, lambda_0, nu_0x, nu_0y, eta, beta, gamma, Px, Py, dimX, dimY)
    final_cost = evaluate(mu, Px, Py, cost)
    results.append(final_cost)
    print('Cost at ' + str(int(K)) + 'iterations: ' + str(final_cost))
  plt.plot(samples, results, label=f'$\eta$ = {eta}, beta = {beta}')

  plt.axhline(y=distance, color='red', linestyle='--', linewidth=2, label="True value")
  plt.title('Stoch alg')
  plt.xlabel('Number of Samples')
  plt.ylabel('Distance')
  plt.legend()
  plt.show()
  return mu

def evaluate_batch_alg(Px, Py, nu_0x, nu_0y, batch_size, cost, gamma, eta, beta, K, dimX, dimY, distance):
  results = []
  #initialization
  A = np.zeros((dimX, dimX,dimY,dimY))
  w = np.zeros((dimX, dimX,dimY))
  alpha = np.zeros((dimX,dimY,dimY))
  V = np.zeros((dimX,dimY))

  nu_y = stationary_dist(Py)
  mu_0 = compute_mu_0(Py, dimX)
  lambda_0 = np.tile(nu_y, (dimX, 1))

  mu_0 = normalize_matrix(np.ones((dimX,dimX,dimY,dimY)))
  lambda_0 = normalize_matrix(np.ones((dimX,dimY)))

  samples = np.linspace(1,K,num=5)
  for K in samples:
    mu = mini_batch_alg(int(K), batch_size, w, A, V, alpha, cost, mu_0, lambda_0, nu_0x, nu_0y, eta, beta, gamma, Px,
                        Py, dimX, dimY)
    final_cost=evaluate(mu, Px, Py, cost)
    results.append(final_cost)
    print('Cost at ' + str(int(K)) + 'iterations: ' + str(final_cost))
  plt.plot(samples, results, label=f'$\eta$ = {eta}, beta = {beta}')
  plt.axhline(y=distance, color='red', linestyle='--', linewidth=2, label="True value")
  plt.title('Stoch alg')
  plt.xlabel('Number of Samples')
  plt.ylabel('Distance')
  plt.legend()
  plt.show()
  return mu