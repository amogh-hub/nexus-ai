"""
NEXUS AI - Persistence Manager
================================
Handles saving/loading of all system state.
Ensures NEXUS remembers everything across restarts.
"""

import os
import json
import shutil
import time
import threading
from datetime import datetime
from typing import Dict, Any, Optional

from utils.logger import get_logger

logger = get_logger("persistence")


class PersistenceManager:
    """
    Manages all persistent state for NEXUS AI.
    
    Handles:
    - System state snapshots
    - Automatic backups
    - Recovery from crashes
    - Data integrity verification
    """

    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
        self.state_file = os.path.join(data_dir, "nexus_state.json")
        self.backup_dir = os.path.join(data_dir, "backups/")
        self._lock = threading.RLock()
        self._auto_save_interval = 300  # 5 minutes
        self._auto_save_thread = None
        self._running = False

        # Ensure directories exist
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "knowledge_base/"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "embeddings/"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "models/"), exist_ok=True)

    def save_state(self, state: Dict[str, Any]) -> bool:
        """Save system state to disk."""
        with self._lock:
            try:
                # Add metadata
                state['_meta'] = {
                    'saved_at': datetime.now().isoformat(),
                    'version': state.get('version', '1.0.0')
                }

                # Write to temp file first (atomic write)
                temp_file = self.state_file + '.tmp'
                with open(temp_file, 'w', encoding='utf-8') as f:
                    json.dump(state, f, indent=2, ensure_ascii=False)

                # Rename temp to actual (atomic on most OS)
                if os.path.exists(self.state_file):
                    os.replace(temp_file, self.state_file)
                else:
                    os.rename(temp_file, self.state_file)

                logger.info(f"State saved: {len(state)} keys")
                return True

            except Exception as e:
                logger.error(f"Failed to save state: {e}")
                return False

    def load_state(self) -> Optional[Dict[str, Any]]:
        """Load system state from disk."""
        with self._lock:
            try:
                if not os.path.exists(self.state_file):
                    logger.info("No previous state found, starting fresh")
                    return None

                with open(self.state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)

                meta = state.get('_meta', {})
                logger.info(
                    f"State loaded from {meta.get('saved_at', 'unknown')}"
                )
                return state

            except json.JSONDecodeError:
                logger.error("Corrupted state file, attempting recovery")
                return self._recover_state()

            except Exception as e:
                logger.error(f"Failed to load state: {e}")
                return None

    def create_backup(self, label: str = "") -> bool:
        """Create a backup of current state."""
        with self._lock:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                if label:
                    backup_name = f"backup_{label}_{timestamp}"
                else:
                    backup_name = f"backup_{timestamp}"

                backup_path = os.path.join(self.backup_dir, backup_name)
                os.makedirs(backup_path, exist_ok=True)

                # Backup state file
                if os.path.exists(self.state_file):
                    shutil.copy2(
                        self.state_file,
                        os.path.join(backup_path, "nexus_state.json")
                    )

                # Backup knowledge base
                kb_dir = os.path.join(self.data_dir, "knowledge_base/")
                if os.path.exists(kb_dir):
                    kb_backup = os.path.join(backup_path, "knowledge_base/")
                    shutil.copytree(kb_dir, kb_backup, dirs_exist_ok=True)

                # Clean old backups (keep last 5)
                self._cleanup_old_backups(keep=5)

                logger.info(f"Backup created: {backup_name}")
                return True

            except Exception as e:
                logger.error(f"Backup failed: {e}")
                return False

    def _recover_state(self) -> Optional[Dict]:
        """Attempt to recover state from backups."""
        try:
            backups = sorted(os.listdir(self.backup_dir), reverse=True)
            for backup_name in backups:
                backup_state = os.path.join(
                    self.backup_dir, backup_name, "nexus_state.json"
                )
                if os.path.exists(backup_state):
                    with open(backup_state, 'r', encoding='utf-8') as f:
                        state = json.load(f)
                    logger.info(f"State recovered from backup: {backup_name}")
                    return state
        except Exception as e:
            logger.error(f"Recovery failed: {e}")

        return None

    def _cleanup_old_backups(self, keep: int = 5):
        """Remove old backups, keeping only the most recent."""
        try:
            backups = sorted(os.listdir(self.backup_dir))
            while len(backups) > keep:
                old_backup = backups.pop(0)
                old_path = os.path.join(self.backup_dir, old_backup)
                shutil.rmtree(old_path, ignore_errors=True)
        except Exception:
            pass

    def start_auto_save(self, state_provider, interval: int = 300):
        """
        Start automatic periodic saving.
        state_provider: callable that returns current state dict.
        """
        self._running = True
        self._auto_save_interval = interval

        def _auto_save_loop():
            while self._running:
                time.sleep(self._auto_save_interval)
                if self._running:
                    try:
                        state = state_provider()
                        self.save_state(state)
                    except Exception as e:
                        logger.error(f"Auto-save failed: {e}")

        self._auto_save_thread = threading.Thread(
            target=_auto_save_loop,
            daemon=True,
            name="nexus-autosave"
        )
        self._auto_save_thread.start()
        logger.info(f"Auto-save started (every {interval}s)")

    def stop_auto_save(self):
        """Stop automatic saving."""
        self._running = False
        if self._auto_save_thread:
            self._auto_save_thread.join(timeout=5)
        logger.info("Auto-save stopped")

    def get_data_size(self) -> Dict[str, float]:
        """Get size of all data directories in MB."""
        sizes = {}
        for item in os.listdir(self.data_dir):
            item_path = os.path.join(self.data_dir, item)
            if os.path.isdir(item_path):
                total = 0
                for dirpath, dirnames, filenames in os.walk(item_path):
                    for f in filenames:
                        fp = os.path.join(dirpath, f)
                        total += os.path.getsize(fp)
                sizes[item] = round(total / (1024 * 1024), 2)
            elif os.path.isfile(item_path):
                sizes[item] = round(
                    os.path.getsize(item_path) / (1024 * 1024), 2
                )

        sizes['total'] = round(sum(sizes.values()), 2)
        return sizes

    def save_component(self, component_name: str, data: Any) -> bool:
        """Save a specific component's data."""
        try:
            filepath = os.path.join(
                self.data_dir, f"{component_name}.json"
            )
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            logger.error(f"Failed to save {component_name}: {e}")
            return False

    def load_component(self, component_name: str) -> Optional[Any]:
        """Load a specific component's data."""
        try:
            filepath = os.path.join(
                self.data_dir, f"{component_name}.json"
            )
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load {component_name}: {e}")
        return None

    def __repr__(self):
        sizes = self.get_data_size()
        return f"<Persistence: {sizes.get('total', 0)}MB total>"