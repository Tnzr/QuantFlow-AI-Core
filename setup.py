from setuptools import setup, find_packages

setup(
    name="quantflow-ai-core",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "yfinance>=0.1.60",
        "transformers>=4.10.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.4.0",
        "streamlit>=1.0.0",
    ],
    author="Tnzr",
    description="ML training for financial forecasting and trading signals",
    url="https://github.com/Tnzr/QuantFlow-AI-Core",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)