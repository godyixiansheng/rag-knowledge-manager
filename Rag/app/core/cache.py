"""缓存管理模块"""
import time
import hashlib
import json
from typing import Any
from functools import wraps


class Cache:
    """简单内存缓存"""

    def __init__(self, ttl: int = 3600):
        self._cache: dict[str, tuple[Any, float]] = {}
        self._ttl = ttl

    def get(self, key: str) -> Any | None:
        """获取缓存"""
        if key in self._cache:
            value, expire_time = self._cache[key]
            if time.time() < expire_time:
                return value
            del self._cache[key]
        return None

    def set(self, key: str, value: Any, ttl: int | None = None):
        """设置缓存"""
        expire_time = time.time() + (ttl or self._ttl)
        self._cache[key] = (value, expire_time)

    def delete(self, key: str):
        """删除缓存"""
        self._cache.pop(key, None)

    def clear(self):
        """清空缓存"""
        self._cache.clear()

    @staticmethod
    def make_key(*args, **kwargs) -> str:
        """生成缓存键"""
        key_data = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True)
        return hashlib.md5(key_data.encode()).hexdigest()


class LayeredCache:
    """分层缓存管理器"""

    def __init__(self, llm_ttl: int = 3600, index_ttl: int = 86400):
        self.llm_response_cache = Cache(ttl=llm_ttl)
        self.index_cache = Cache(ttl=index_ttl)

    def cached_llm(self, ttl: int | None = None):
        """LLM 响应缓存装饰器"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                cache_key = Cache.make_key(func.__name__, *args, **kwargs)
                result = self.llm_response_cache.get(cache_key)
                if result is not None:
                    return result
                result = func(*args, **kwargs)
                self.llm_response_cache.set(cache_key, result, ttl)
                return result
            return wrapper
        return decorator

    def cached_index(self, ttl: int | None = None):
        """索引缓存装饰器"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                cache_key = Cache.make_key(func.__name__, *args, **kwargs)
                result = self.index_cache.get(cache_key)
                if result is not None:
                    return result
                result = func(*args, **kwargs)
                self.index_cache.set(cache_key, result, ttl)
                return result
            return wrapper
        return decorator


_global_cache: LayeredCache | None = None


def get_cache() -> LayeredCache:
    """获取全局缓存实例"""
    global _global_cache
    if _global_cache is None:
        _global_cache = LayeredCache()
    return _global_cache
