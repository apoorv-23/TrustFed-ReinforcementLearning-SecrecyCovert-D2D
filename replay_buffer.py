import numpy as np

class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_shape=(), action_dtype=np.int64):
        self.capacity = int(capacity)
        self.s = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.ns = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((self.capacity, *action_shape), dtype=action_dtype)
        self.r = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push_many(self, s, a, r, ns):
        idx = (self.ptr + np.arange(len(s))) % self.capacity
        self.s[idx], self.a[idx], self.r[idx], self.ns[idx] = s, a, r, ns
        self.ptr = (self.ptr + len(s)) % self.capacity
        self.size = min(self.size + len(s), self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx]

    def __len__(self):
        return self.size
