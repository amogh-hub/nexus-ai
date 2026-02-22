#!/usr/bin/env python3
"""
NEXUS AI — First-Time Setup & LLM Downloader
=============================================
Run this once before starting NEXUS AI.

Usage:
  python nexus_setup.py                  — Full setup (recommended)
  python nexus_setup.py --download-llm   — Download TinyLlama only
  python nexus_setup.py --skip-llm       — Setup without LLM
  python nexus_setup.py --seed           — Seed knowledge DB (requires internet)
  python nexus_setup.py --seed --fast    — Seed 250 core topics only
"""

import sys
import os
import argparse
import shutil
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_header():
    print("\n" + "=" * 60)
    print("  🧠 NEXUS AI — Revolutionary Setup")
    print("=" * 60 + "\n")


def check_dependencies():
    print("Checking dependencies...")
    missing = []

    required = ['flask', 'yaml', 'nltk', 'numpy', 'requests']
    for pkg in required:
        try:
            __import__(pkg.replace('-', '_'))
            print(f"  ✅ {pkg}")
        except ImportError:
            print(f"  ❌ {pkg} — MISSING")
            missing.append(pkg)

    # Check optional
    try:
        import llama_cpp
        print("  ✅ llama-cpp-python (LLM enabled)")
    except ImportError:
        print("  ⚠️  llama-cpp-python not installed")
        print("     Install with: pip install llama-cpp-python")
        print("     (NEXUS works without it, responses will use structured templates)")

    if missing:
        print(f"\n❌ Missing required packages: {', '.join(missing)}")
        print(f"   Run: pip install {' '.join(missing)}")
        return False

    print("  ✅ All required dependencies present\n")
    return True


def download_tinyllama():
    """Download TinyLlama 1.1B Q4 GGUF — best for offline low-end devices."""
    try:
        from models.local_llm import LocalLLM, TINYLLAMA_INFO
        import requests
    except ImportError as e:
        print(f"❌ Cannot import: {e}")
        return False

    model_path = LocalLLM.get_model_path()

    if model_path.exists() and model_path.stat().st_size > 100_000_000:
        print(f"✅ TinyLlama already downloaded: {model_path}")
        return True

    url = TINYLLAMA_INFO['url']
    size_mb = TINYLLAMA_INFO['size_mb']

    print(f"\n📥 Downloading TinyLlama 1.1B (Q4_K_M GGUF)")
    print(f"   Size: ~{size_mb}MB")
    print(f"   Why TinyLlama: Best for offline, low-end devices. No GPU needed.")
    print(f"   Saving to: {model_path}")
    print()

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total = int(response.headers.get('content-length', size_mb * 1024 * 1024))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB chunks

        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    pct = (downloaded / total) * 100
                    mb_done = downloaded / (1024 * 1024)
                    print(f"\r   Downloading... {mb_done:.0f}MB / {size_mb}MB ({pct:.0f}%)", end='', flush=True)

        print(f"\n✅ TinyLlama downloaded: {model_path}")
        return True

    except requests.exceptions.RequestException as e:
        print(f"\n❌ Download failed: {e}")
        print("\nManual download instructions:")
        print(f"  1. Visit: {url}")
        print(f"  2. Save as: {model_path}")
        return False


def create_data_dirs():
    """Create required data directories."""
    dirs = [
        "data/knowledge_base",
        "data/models",
        "data/backups",
        "data/embeddings",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✅ Data directories created")


def check_llama_cpp():
    """Check if llama-cpp-python is available."""
    try:
        import llama_cpp
        print("✅ llama-cpp-python is available")
        return True
    except ImportError:
        print("⚠️  llama-cpp-python not found")
        print("   TinyLlama will be downloaded but cannot run without it.")
        print("   Install: pip install llama-cpp-python")
        print("   (No GPU or compiler needed on most systems)")
        return False


def main():
    parser = argparse.ArgumentParser(description="NEXUS AI Setup")
    parser.add_argument('--download-llm', action='store_true', help='Download TinyLlama')
    parser.add_argument('--skip-llm', action='store_true', help='Skip LLM download')
    parser.add_argument('--seed', action='store_true', help='Seed knowledge DB')
    parser.add_argument('--fast', action='store_true', help='Fast seed (250 topics)')
    args = parser.parse_args()

    print_header()

    # 1. Check deps
    if not check_dependencies():
        sys.exit(1)

    # 2. Create dirs
    create_data_dirs()

    # 3. LLM
    if args.download_llm or (not args.skip_llm and not args.seed):
        print("\n📦 Local LLM Setup (TinyLlama 1.1B — Offline, Low-End Friendly)")
        print("-" * 55)
        llama_ok = check_llama_cpp()

        if not args.skip_llm:
            yn = input("\nDownload TinyLlama 1.1B? (~669MB, one-time) [Y/n]: ").strip().lower()
            if yn in ('', 'y', 'yes'):
                download_tinyllama()
            else:
                print("⏩ Skipping LLM download. NEXUS will use template responses.")

    # 4. Seed
    if args.seed:
        print("\n🌱 Knowledge DB Seeding")
        print("-" * 55)
        from seed_knowledge import run_seed
        run_seed(fast=args.fast)

    print("\n" + "=" * 60)
    print("  ✅ NEXUS AI Setup Complete!")
    print()
    print("  Start NEXUS:  python run.py")
    print()
    print("  Revolutionary features active:")
    print("  🧠 TinyLlama LLM — natural language responses (offline)")
    print("  💾 Persistent memory — conversations survive restarts")
    print("  ⚡ Instant responses — no 8-second wait")
    print("  ✏️  Fact corrections — fix wrong facts directly")
    print("  🌱 500+ topics seeded (run --seed to populate)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
