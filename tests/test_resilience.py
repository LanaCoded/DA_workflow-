import pytest
import time
from automl_resilience import CircuitBreaker, CircuitBreakerError

def test_circuit_breaker_closed_state():
    """Verify circuit breaker is closed initially and works for successful calls."""
    cb = CircuitBreaker("test_closed", failure_threshold=2, recovery_time_seconds=1.0)
    
    def success_func(x):
        return x * 2
        
    assert cb.state == "CLOSED"
    assert cb.call(success_func, 5) == 10
    assert cb.failure_count == 0

def test_circuit_breaker_trips():
    """Verify circuit breaker trips to OPEN after consecutive failures."""
    cb = CircuitBreaker("test_trips", failure_threshold=2, recovery_time_seconds=1.0)
    
    def fail_func():
        raise ValueError("Simulated error")
        
    # First failure
    with pytest.raises(ValueError):
        cb.call(fail_func)
    assert cb.state == "CLOSED"
    assert cb.failure_count == 1
    
    # Second failure - trips the circuit
    with pytest.raises(ValueError):
        cb.call(fail_func)
    assert cb.state == "OPEN"
    assert cb.failure_count == 2
    
    # Subsequent calls raise CircuitBreakerError immediately
    with pytest.raises(CircuitBreakerError):
        cb.call(fail_func)

def test_circuit_breaker_half_open_recovery():
    """Verify recovery and state transitions through HALF-OPEN."""
    cb = CircuitBreaker("test_recovery", failure_threshold=1, recovery_time_seconds=0.1)
    
    def fail_func():
        raise ValueError("Simulated error")
        
    def success_func():
        return "success"
        
    # Trip breaker
    with pytest.raises(ValueError):
        cb.call(fail_func)
    assert cb.state == "OPEN"
    
    # Sleep to trigger recovery window
    time.sleep(0.15)
    
    # Circuit transitions to HALF-OPEN, successful trial closes it
    assert cb.call(success_func) == "success"
    assert cb.state == "CLOSED"
    assert cb.failure_count == 0

def test_circuit_breaker_half_open_failure():
    """Verify failure in HALF-OPEN immediately trips the breaker back to OPEN."""
    cb = CircuitBreaker("test_half_open_fail", failure_threshold=1, recovery_time_seconds=0.1)
    
    def fail_func():
        raise ValueError("Simulated error")
        
    # Trip breaker
    with pytest.raises(ValueError):
        cb.call(fail_func)
    assert cb.state == "OPEN"
    
    # Sleep to trigger recovery window
    time.sleep(0.15)
    
    # Failure in HALF-OPEN trips it back to OPEN immediately
    with pytest.raises(ValueError):
        cb.call(fail_func)
    assert cb.state == "OPEN"
