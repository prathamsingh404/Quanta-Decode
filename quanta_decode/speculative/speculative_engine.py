"""
Quanta-Decode: End-to-End Speculative Decoding Engine Simulator.

Simulates target-draft speculative decoding iterations across different temperatures
and compares standard rejection sampling against Quanta-Decode (EARS + ReSET).
"""

from typing import Dict, Any, List, Optional
import time
import math
import torch
import torch.nn.functional as F
from quanta_decode.speculative.ears_sampler import EARSSpeculativeSampler
from quanta_decode.controllers.reset_drift_controller import ReSETDriftController


class SpeculativeDecodingEngine:
    """
    Simulation and execution engine for Speculative Decoding.
    """
    def __init__(
        self,
        vocab_size: int = 32000,
        draft_length: int = 4,
        beta: float = 0.10,
        enable_ears: bool = True,
        enable_reset: bool = True,
        base_temperature: float = 0.8,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.vocab_size = vocab_size
        self.draft_length = draft_length
        self.device = device
        self.base_temperature = base_temperature

        self.sampler = EARSSpeculativeSampler(beta=beta, enable_ears=enable_ears)
        self.drift_controller = ReSETDriftController(base_temperature=base_temperature) if enable_reset else None

    def run_generation(
        self,
        num_target_steps: int = 50,
        batch_size: int = 1,
        temperature: Optional[float] = None,
        agreement_factor: float = 0.85
    ) -> Dict[str, Any]:
        """
        Run speculative decoding simulation.

        Args:
            num_target_steps: Number of target model forward passes.
            batch_size: Decode batch size.
            temperature: Sampling temperature (default: self.base_temperature).
            agreement_factor: Base correlation between draft and target logits.

        Returns:
            Dictionary containing throughput, acceptance rate, and token counts.
        """
        T = temperature if temperature is not None else self.base_temperature
        draft_len = self.draft_length
        V = self.vocab_size

        total_accepted_tokens = 0
        total_proposed_tokens = 0
        total_emitted_tokens = 0

        start_time = time.perf_counter()

        for step_idx in range(num_target_steps):
            # Check temperature modulation from ReSET
            current_temp = self.drift_controller.current_temperature if self.drift_controller else T
            current_temp = max(1e-4, current_temp)

            # Generate target logits: simulate vocabulary distribution
            base_logits = torch.randn(batch_size, draft_len, V, device=self.device)
            target_logits = base_logits / current_temp
            target_probs = F.softmax(target_logits, dim=-1) # [B, K, V]

            # Generate draft logits with correlation = agreement_factor
            noise = torch.randn_like(base_logits) * (1.0 - agreement_factor)
            draft_logits = (base_logits * agreement_factor + noise) / current_temp
            draft_probs_full = F.softmax(draft_logits, dim=-1) # [B, K, V]

            # Draft model proposes tokens
            draft_token_ids = torch.multinomial(
                draft_probs_full.view(-1, V), num_samples=1
            ).view(batch_size, draft_len) # [B, K]

            # Extract draft probabilities for the chosen tokens
            draft_probs = draft_probs_full.gather(
                dim=-1, index=draft_token_ids.unsqueeze(-1)
            ).squeeze(-1) # [B, K]

            # Verify with EARS or baseline
            verification = self.sampler.verify(
                target_probs=target_probs,
                draft_probs=draft_probs,
                draft_token_ids=draft_token_ids
            )

            num_acc = verification["num_accepted"] # [B]
            total_accepted_tokens += num_acc.sum().item()
            total_proposed_tokens += (batch_size * draft_len)

            # Total tokens emitted in this step = accepted tokens + 1 bonus/recovery token
            emitted_this_step = (num_acc + 1).sum().item()
            total_emitted_tokens += emitted_this_step

            # Step ReSET controller with the last verified token distribution
            if self.drift_controller is not None:
                last_step_probs = target_probs[:, 0, :] # [B, V]
                # Simulate occasional newline or reasoning delimiter every ~10 tokens
                token_str = "\n" if (step_idx % 8 == 0) else " token"
                self.drift_controller.step(
                    probs=last_step_probs[0],
                    token_str=token_str
                )

        elapsed = time.perf_counter() - start_time
        acceptance_rate = total_accepted_tokens / max(1, total_proposed_tokens)
        tokens_per_sec = total_emitted_tokens / max(1e-6, elapsed)
        # Theoretical speedup = tokens emitted / number of target model forward passes
        speculative_speedup = total_emitted_tokens / max(1, num_target_steps * batch_size)

        return {
            "total_emitted_tokens": total_emitted_tokens,
            "total_proposed_tokens": total_proposed_tokens,
            "total_accepted_tokens": total_accepted_tokens,
            "acceptance_rate": acceptance_rate,
            "tokens_per_second": tokens_per_sec,
            "speculative_speedup": speculative_speedup,
            "elapsed_seconds": elapsed,
            "final_temperature": self.drift_controller.current_temperature if self.drift_controller else T
        }

