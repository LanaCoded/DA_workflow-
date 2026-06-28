"""
AutoML Resilience Module — Circuit Breaker & Fallback Mechanisms
Protects the training orchestrator from cascading failures, resource exhaustion,
and repeating errors during grid search, cross-validation, or deep learning epochs.
"""

import time
import functools
import logging
from typing import Callable, Any, Optional, Dict, Type

logger = logging.getLogger('AutoML')


class CircuitBreakerError(Exception):
    """Exception raised when a service or function call is blocked by the circuit breaker."""
    pass


class CircuitBreaker:
    """
    A production-grade Circuit Breaker pattern implementation.
    
    Tracks consecutive failures of a wrapped operation. If the failure count exceeds
    the threshold, the circuit trips to 'OPEN', blocking subsequent calls and raising
    a CircuitBreakerError. After the recovery time passes, the circuit transitions to
    'HALF-OPEN', allowing a trial call to test if the service has recovered.
    """
    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_time_seconds: float = 30.0,
        exclude_exceptions: Optional[list] = None
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_time_seconds = recovery_time_seconds
        self.exclude_exceptions = exclude_exceptions or []
        
        self.failure_count = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF-OPEN
        self.last_state_change = time.time()
        self.last_failure_reason: Optional[str] = None
        
    def __call__(self, func: Callable) -> Callable:
        """Decorator interface for wrapping a function directly."""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return self.call(func, *args, **kwargs)
        return wrapper
        
    @property
    def current_state(self) -> str:
        """Dynamically check and update state based on temporal rules."""
        now = time.time()
        if self.state == "OPEN":
            # Check if recovery window has elapsed
            if now - self.last_state_change > self.recovery_time_seconds:
                self.state = "HALF-OPEN"
                self.last_state_change = now
                logger.info(f"  [RESILIENCE] Circuit [{self.name}] transitioned to HALF-OPEN. Recovery trial permitted.")
        return self.state

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute the function within the circuit breaker context."""
        state = self.current_state
        
        if state == "OPEN":
            wait_remaining = int(self.recovery_time_seconds - (time.time() - self.last_state_change))
            raise CircuitBreakerError(
                f"Circuit [{self.name}] is OPEN. Executions blocked. "
                f"Retry in {max(0, wait_remaining)}s. Last failure reason: {self.last_failure_reason}"
            )
            
        try:
            result = func(*args, **kwargs)
            
            # If a trial call succeeds in HALF-OPEN, close the circuit
            if self.state == "HALF-OPEN":
                self.state = "CLOSED"
                self.failure_count = 0
                self.last_failure_reason = None
                self.last_state_change = time.time()
                logger.info(f"  [RESILIENCE] Circuit [{self.name}] returned to CLOSED state after successful trial run.")
                
            return result
            
        except Exception as e:
            # Check if this exception type is excluded from triggering the breaker
            if any(isinstance(e, ex_type) for ex_type in self.exclude_exceptions):
                raise e
                
            self.failure_count += 1
            self.last_failure_reason = str(type(e).__name__) + ": " + str(e)
            self.last_state_change = time.time()
            
            logger.warning(
                f"  [RESILIENCE] Circuit [{self.name}] recorded failure {self.failure_count}/{self.failure_threshold} "
                f"for function '{func.__name__}': {e}"
            )
            
            if self.state == "HALF-OPEN":
                # Any failure in HALF-OPEN trips the circuit right back to OPEN
                self.state = "OPEN"
                logger.error(f"  [RESILIENCE] Trial execution failed in HALF-OPEN. Circuit [{self.name}] tripped to OPEN.")
            elif self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                logger.error(
                    f"  [RESILIENCE] Circuit [{self.name}] TRIPPED to OPEN state. "
                    f"Subsequent calls blocked for {self.recovery_time_seconds}s due to {self.failure_count} consecutive failures."
                )
                
            raise e


class ResilienceManager:
    """Registry to manage and reuse Circuit Breakers for different models or pipeline stages."""
    def __init__(self, default_threshold: int = 3, default_recovery: float = 30.0):
        self.default_threshold = default_threshold
        self.default_recovery = default_recovery
        self.breakers: Dict[str, CircuitBreaker] = {}
        
    def get_breaker(self, name: str, threshold: Optional[int] = None, recovery: Optional[float] = None) -> CircuitBreaker:
        """Retrieve or create a named CircuitBreaker instance."""
        if name not in self.breakers:
            self.breakers[name] = CircuitBreaker(
                name=name,
                failure_threshold=threshold or self.default_threshold,
                recovery_time_seconds=recovery or self.default_recovery
            )
        return self.breakers[name]


# Global Resilience Manager
resilience_registry = ResilienceManager()
