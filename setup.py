"""NEXUS AI - Setup configuration."""

from setuptools import setup, find_packages

setup(
    name='nexus-ai',
    version='1.0.0',
    description='Self-learning knowledge reasoning engine',
    author='NEXUS AI Team',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'flask>=3.0.0',
        'wikipedia-api>=0.6.0',
        'requests>=2.31.0',
        'nltk>=3.8.1',
        'numpy>=1.24.0',
        'schedule>=1.2.1',
        'pyyaml>=6.0.1',
        'psutil>=5.9.6',
    ],
    entry_points={
        'console_scripts': [
            'nexus=ui.app:run_app',
        ],
    },
)