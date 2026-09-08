import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
CACHE_DIR = BASE_DIR / ".cache" / "retrieval"


class LayeredTTLCache:
    def __init__(self, name: str, maxsize: int, memory_ttl: int, disk_ttl: int) -> None:
        self.name = name
        self.maxsize = maxsize
        self.memory_ttl = memory_ttl
        self.disk_ttl = disk_ttl
        self.memory: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.lock = Lock()
        self.hits = 0
        self.misses = 0
        self.disk_hits = 0
        self.sets = 0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_dir = CACHE_DIR / name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_disk(self, key: str) -> Any | None:
        path = self._cache_file(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            expires_at = float(payload.get("expires_at", 0))
            if expires_at <= time.time():
                path.unlink(missing_ok=True)
                return None
            self.disk_hits += 1
            return payload.get("value")
        except Exception:
            return None

    def _write_disk(self, key: str, value: Any) -> None:
        if self.disk_ttl <= 0:
            return
        payload = {
            "expires_at": time.time() + self.disk_ttl,
            "value": value,
        }
        try:
            self._cache_file(key).write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            return

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self.lock:
            if key in self.memory:
                expires_at, value = self.memory[key]
                if expires_at > now:
                    self.hits += 1
                    self.memory.move_to_end(key)
                    return value
                self.memory.pop(key, None)

            value = self._read_disk(key)
            if value is not None:
                self.hits += 1
                self.memory[key] = (now + self.memory_ttl, value)
                self.memory.move_to_end(key)
                while len(self.memory) > self.maxsize:
                    self.memory.popitem(last=False)
                return value

            self.misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        now = time.time()
        with self.lock:
            self.sets += 1
            self.memory[key] = (now + self.memory_ttl, value)
            self.memory.move_to_end(key)
            while len(self.memory) > self.maxsize:
                self.memory.popitem(last=False)
            self._write_disk(key, value)

    def clear(self) -> None:
        with self.lock:
            self.memory.clear()
            for item in self.cache_dir.glob("*.json"):
                item.unlink(missing_ok=True)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        hit_rate = round(self.hits / total, 4) if total else 0.0
        return {
            "name": self.name,
            "memory_items": len(self.memory),
            "hits": self.hits,
            "misses": self.misses,
            "disk_hits": self.disk_hits,
            "sets": self.sets,
            "hit_rate": hit_rate,
        }


def build_cache_key(*parts: Any) -> str:
    serialized = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


QUERY_REWRITE_CACHE = LayeredTTLCache("query_rewrite", maxsize=256, memory_ttl=600, disk_ttl=3600)
INTENT_CACHE = LayeredTTLCache("intent", maxsize=256, memory_ttl=600, disk_ttl=3600)
MULTI_QUERY_CACHE = LayeredTTLCache("multi_query", maxsize=256, memory_ttl=600, disk_ttl=3600)
HYDE_CACHE = LayeredTTLCache("hyde", maxsize=256, memory_ttl=600, disk_ttl=3600)
HYBRID_RESULT_CACHE = LayeredTTLCache("hybrid_result", maxsize=384, memory_ttl=420, disk_ttl=1800)


def clear_all_layered_caches() -> None:
    for cache in [
        QUERY_REWRITE_CACHE,
        INTENT_CACHE,
        MULTI_QUERY_CACHE,
        HYDE_CACHE,
        HYBRID_RESULT_CACHE,
    ]:
        cache.clear()


def get_retrieval_cache_stats() -> dict[str, Any]:
    return {
        "query_rewrite": QUERY_REWRITE_CACHE.stats(),
        "intent": INTENT_CACHE.stats(),
        "multi_query": MULTI_QUERY_CACHE.stats(),
        "hyde": HYDE_CACHE.stats(),
        "hybrid_result": HYBRID_RESULT_CACHE.stats(),
    }


def get_vectorstore_fingerprint() -> str:
    if not VECTORSTORE_DIR.exists():
        return "vectorstore-empty"
    files = sorted(
        [
            (str(path.relative_to(VECTORSTORE_DIR)), int(path.stat().st_mtime))
            for path in VECTORSTORE_DIR.rglob("*")
            if path.is_file()
        ]
    )
    return build_cache_key("vectorstore", files[:2000])
