"""
NEXUS AI - Logging System
==========================
Centralized logging with rotation and formatting.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from datetime import datetime


class NexusLogger:
    """Professional logging system for NEXUS AI."""

    _instances = {}

    def __init__(self, name: str = "nexus", log_file: str = "data/nexus.log",
                 level: str = "INFO", max_size_mb: int = 50):
        self.name = name
        self.log_file = log_file
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.max_size = max_size_mb * 1024 * 1024

        # Ensure log directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        # Create logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.level)

        # Prevent duplicate handlers
        if not self.logger.handlers:
            self._setup_handlers()

    def _setup_handlers(self):
        """Configure console and file handlers."""
        # Formatter
        formatter = logging.Formatter(
            fmt='%(asctime)s │ %(levelname)-8s │ %(name)-15s │ %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Console handler with colors
        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.level)
        console_handler.setFormatter(ColorFormatter())
        self.logger.addHandler(console_handler)

        # File handler with rotation
        file_handler = RotatingFileHandler(
            self.log_file,
            maxBytes=self.max_size,
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(self.level)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def info(self, message: str):
        self.logger.info(message)

    def debug(self, message: str):
        self.logger.debug(message)

    def warning(self, message: str):
        self.logger.warning(message)

    def error(self, message: str):
        self.logger.error(message)

    def critical(self, message: str):
        self.logger.critical(message)

    def knowledge(self, message: str):
        """Log knowledge-related events."""
        self.logger.info(f"[KNOWLEDGE] {message}")

    def reasoning(self, message: str):
        """Log reasoning events."""
        self.logger.info(f"[REASONING] {message}")

    def learning(self, message: str):
        """Log learning events."""
        self.logger.info(f"[LEARNING] {message}")

    def query(self, message: str):
        """Log user queries."""
        self.logger.info(f"[QUERY] {message}")

    @classmethod
    def get_logger(cls, name: str = "nexus") -> 'NexusLogger':
        """Get or create a named logger instance."""
        if name not in cls._instances:
            cls._instances[name] = NexusLogger(name=name)
        return cls._instances[name]


class ColorFormatter(logging.Formatter):
    """Colored console output for better readability."""

    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[41m',   # Red background
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'

    def format(self, record):
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname:<8}{self.RESET}"
        record.name = f"{self.BOLD}{record.name:<15}{self.RESET}"
        record.msg = f"{record.msg}"

        formatter = logging.Formatter(
            fmt='%(asctime)s │ %(levelname)s │ %(name)s │ %(message)s',
            datefmt='%H:%M:%S'
        )
        return formatter.format(record)


# Quick access
def get_logger(name: str = "nexus") -> NexusLogger:
    """Quick access to get a logger."""
    return NexusLogger.get_logger(name)