"""
NEXUS AI - Performance Monitor
================================
Keeps NEXUS running smoothly on low-end devices.
Monitors memory, CPU, and adjusts behavior accordingly.
"""

import os
import time
import threading
from typing import Dict, Optional, Callable
from datetime import datetime

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class PerformanceMonitor:
    """
    Monitors system resources and NEXUS performance.
    Automatically throttles operations on low-end devices.
    """

    def __init__(self, max_memory_mb: int = 1024, max_cpu_percent: float = 50):
        self.max_memory_mb = max_memory_mb
        self.max_cpu_percent = max_cpu_percent
        self._metrics = {
            'queries_processed': 0,
            'avg_query_time_ms': 0,
            'total_query_time_ms': 0,
            'knowledge_operations': 0,
            'learning_cycles': 0,
            'start_time': datetime.now().isoformat(),
            'errors': 0
        }
        self._lock = threading.Lock()
        self._timers = {}

    def get_system_stats(self) -> Dict:
        """Get current system resource usage."""
        stats = {
            'timestamp': datetime.now().isoformat()
        }

        if HAS_PSUTIL:
            process = psutil.Process(os.getpid())

            # Memory
            mem_info = process.memory_info()
            stats['memory_mb'] = round(mem_info.rss / (1024 * 1024), 2)
            stats['memory_percent'] = round(process.memory_percent(), 2)
            stats['memory_limit_mb'] = self.max_memory_mb
            stats['memory_ok'] = stats['memory_mb'] < self.max_memory_mb

            # CPU
            stats['cpu_percent'] = round(process.cpu_percent(interval=0.1), 2)
            stats['cpu_ok'] = stats['cpu_percent'] < self.max_cpu_percent

            # System-wide
            stats['system_memory_percent'] = round(
                psutil.virtual_memory().percent, 2
            )
            stats['system_cpu_percent'] = round(
                psutil.cpu_percent(interval=0.1), 2
            )

            # Disk
            disk = psutil.disk_usage('/')
            stats['disk_free_gb'] = round(disk.free / (1024 ** 3), 2)

        else:
            stats['memory_mb'] = 0
            stats['cpu_percent'] = 0
            stats['memory_ok'] = True
            stats['cpu_ok'] = True
            stats['note'] = 'Install psutil for detailed monitoring'

        return stats

    def should_throttle(self) -> bool:
        """
        Check if operations should be throttled due to high resource usage.

        FIX: Added hysteresis — once throttling starts it only stops when
        resources drop below a lower 'resume' threshold (not the same threshold
        it started at). This prevents the rapid on/off cycling that caused
        constant 'Resources low' warnings every few minutes.

        Also raised the trigger threshold from 90% → 95% of the memory limit
        so a machine at 70% system memory doesn't permanently throttle.

        FIX v2: Added minimum throttle duration (60s) so we don't oscillate
        rapidly between throttle/no-throttle states even with hysteresis.
        """
        if not HAS_PSUTIL:
            return False

        try:
            process = psutil.Process(os.getpid())
            mem_mb = process.memory_info().rss / (1024 * 1024)

            # Process memory: throttle above 95% of limit, resume below 80%
            mem_high = mem_mb > self.max_memory_mb * 0.95
            mem_low  = mem_mb < self.max_memory_mb * 0.80

            # System RAM: throttle above 92%, resume below 85%
            sys_mem = psutil.virtual_memory().percent
            sys_high = sys_mem > 92
            sys_low  = sys_mem < 85

            now = time.time()

            if getattr(self, '_throttling', False):
                # Only stop throttling if BOTH metrics are low AND we've
                # been throttling for at least 60 seconds
                throttle_start = getattr(self, '_throttle_start', now)
                min_duration_met = (now - throttle_start) >= 60
                if mem_low and sys_low and min_duration_met:
                    self._throttling = False
                    self._throttle_start = None
            else:
                if mem_high or sys_high:
                    self._throttling = True
                    self._throttle_start = now

            return getattr(self, '_throttling', False)

        except Exception:
            return False

    def start_timer(self, operation: str):
        """Start timing an operation."""
        self._timers[operation] = time.time()

    def stop_timer(self, operation: str) -> float:
        """Stop timing and return elapsed milliseconds."""
        if operation in self._timers:
            elapsed_ms = (time.time() - self._timers[operation]) * 1000
            del self._timers[operation]

            # Track query times
            if 'query' in operation.lower():
                with self._lock:
                    self._metrics['queries_processed'] += 1
                    self._metrics['total_query_time_ms'] += elapsed_ms
                    self._metrics['avg_query_time_ms'] = (
                        self._metrics['total_query_time_ms'] /
                        self._metrics['queries_processed']
                    )

            return round(elapsed_ms, 2)
        return 0

    def record_operation(self, op_type: str):
        """Record an operation for metrics."""
        with self._lock:
            if op_type in self._metrics:
                self._metrics[op_type] += 1

    def record_error(self):
        """Record an error."""
        with self._lock:
            self._metrics['errors'] += 1

    def get_metrics(self) -> Dict:
        """Get all tracked metrics."""
        with self._lock:
            metrics = self._metrics.copy()

        # Add system stats
        metrics['system'] = self.get_system_stats()

        # Uptime
        start = datetime.fromisoformat(metrics['start_time'])
        uptime = datetime.now() - start
        metrics['uptime_seconds'] = int(uptime.total_seconds())
        metrics['uptime_human'] = str(uptime).split('.')[0]

        return metrics

    def get_recommended_batch_size(self) -> int:
        """
        Recommend batch size based on available resources.
        Lower on constrained systems.
        """
        if not HAS_PSUTIL:
            return 5  # Conservative default

        try:
            available_memory = psutil.virtual_memory().available / (1024 * 1024)

            if available_memory > 4000:     # >4GB available
                return 20
            elif available_memory > 2000:   # >2GB
                return 10
            elif available_memory > 1000:   # >1GB
                return 5
            else:                           # <1GB
                return 2
        except Exception:
            return 5

    def get_recommended_threads(self) -> int:
        """Recommend thread count based on system."""
        if not HAS_PSUTIL:
            return 2

        try:
            cpu_count = psutil.cpu_count(logical=True)
            # Use half the cores, minimum 1, maximum 4
            return max(1, min(4, cpu_count // 2))
        except Exception:
            return 2

    def __repr__(self):
        metrics = self.get_metrics()
        return (f"<PerfMon: {metrics['queries_processed']} queries, "
                f"{metrics['avg_query_time_ms']:.1f}ms avg, "
                f"mem={metrics['system'].get('memory_mb', '?')}MB>")