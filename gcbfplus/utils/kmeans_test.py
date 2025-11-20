import numpy as np
from .kmeans_utils import kmeans

# import jax


# key = jax.random.PRNGKey(0)
# 
# Generate some random data of shape (N, 2)

states = np.random.randn(100, 2)
# states = jax.numpy.array(states)
cent, assign = kmeans(states, 5)