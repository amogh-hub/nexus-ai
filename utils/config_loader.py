"""
NEXUS AI - Configuration Loader
=================================
Loads and manages configuration from YAML.
"""

import os
import yaml
from typing import Any, Dict, Optional


class Config:
    """Singleton configuration manager."""

    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._config is None:
            self.load()

    def load(self, config_path: str = "config.yaml"):
        """Load configuration from YAML file."""
        if not os.path.exists(config_path):
            print(f"[NEXUS] Config file not found at {config_path}, using defaults")
            self._config = self._defaults()
            return

        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)

        # Ensure all required directories exist
        self._ensure_directories()

    def _defaults(self) -> Dict:
        """Default configuration if no file found."""
        return {
            'nexus': {
                'name': 'NEXUS AI',
                'version': '1.0.0'
            },
            'knowledge_graph': {
                'max_nodes': 1000000,
                'storage_path': 'data/knowledge_base/',
                'backup_interval': 3600
            },
            'wikipedia': {
                'enabled': True,
                'fetch_interval': 30,
                'batch_size': 5,
                'languages': ['en'],
                'random_exploration_ratio': 0.3
            },
            'nlp': {
                'embedding_dimensions': 128,
                'vocabulary_size': 100000,
                'similarity_threshold': 0.65
            },
            'reasoning': {
                'max_inference_depth': 10,
                'confidence_threshold': 0.6,
                'timeout_seconds': 30
            },
            'learning': {
                'continuous': True,
                'background_threads': 2,
                'memory_limit_mb': 512
            },
            'storage': {
                'engine': 'sqlite',
                'data_directory': 'data/',
                'cache_size_mb': 256
            },
            'ui': {
                'host': '127.0.0.1',
                'port': 7777,
                'theme': 'dark'
            },
            'performance': {
                'max_memory_mb': 1024,
                'max_cpu_percent': 50,
                'lazy_loading': True
            },
            'logging': {
                'level': 'INFO',
                'file': 'data/nexus.log'
            }
        }

    def _ensure_directories(self):
        """Create necessary directories."""
        dirs = [
            self.get('storage.data_directory', 'data/'),
            self.get('knowledge_graph.storage_path', 'data/knowledge_base/'),
            'data/embeddings/',
            'data/models/',
            'data/knowledge_base/',
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get a config value using dot notation.
        Example: config.get('wikipedia.fetch_interval')
        """
        keys = key_path.split('.')
        value = self._config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def set(self, key_path: str, value: Any):
        """Set a config value using dot notation."""
        keys = key_path.split('.')
        config = self._config

        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]

        config[keys[-1]] = value

    def get_section(self, section: str) -> Dict:
        """Get an entire config section."""
        return self._config.get(section, {})

    def save(self, config_path: str = "config.yaml"):
        """Save current configuration to file."""
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, default_flow_style=False)

    @property
    def all(self) -> Dict:
        """Get entire configuration."""
        return self._config.copy()

    def __repr__(self):
        return f"<NexusConfig v{self.get('nexus.version', '?')}>"


# Quick access function
def get_config() -> Config:
    """Get the configuration singleton."""
    return Config()