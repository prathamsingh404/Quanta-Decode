"""Deliberation Entropy Tracker"""
import torch
class DeliberationEntropyTracker:
    def __init__(self): self.step_token_count = 0; self.step_entropy_sum = 0.0

# Running variance and exponential moving average
