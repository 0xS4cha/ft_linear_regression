import numpy as np

def df(x):
    return 2*x + 4

def f(x):
    return x**2 + 4*x + 4

def gradient_descent(starting_point, learning_rate, iterations):
    x = starting_point
    for i in range(iterations):
        x = x - learning_rate * df(x)  # update step
        print(f"Iteration {i+1}: x = {x:.4f}, f(x) = {f(x):.4f}")
    return x

def train():
    