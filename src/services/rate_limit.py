"""حدّ معدّل الطلبات (rate limiting) بخوارزمية «النافذة المنزلقة».

لا يعتمد هذا الموديول على Streamlit أو الشبكة: يستقبل مفتاحًا نصيًّا (هوية العميل)
وساعة قابلة للحقن، لذا يمكن اختباره بالكامل بدون تشغيل التطبيق.
"""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    """نتيجة فحص الطلب: هل يُسمح به؟ وكم بقي؟ ومتى يُسمح التالي؟"""

    allowed: bool
    remaining: int
    retry_after: float  # ثوانٍ متبقية حتى يُسمح بطلب جديد (0 عند السماح)


class SlidingWindowRateLimiter:
    """يسمح بحدّ أقصى من الطلبات لكل مفتاح خلال نافذة زمنية متحرّكة.

    نخزّن أوقات الطلبات المقبولة لكل مفتاح، ونُسقط ما خرج من النافذة عند كل فحص.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        # Streamlit يخدم الجلسات على أكثر من خيط؛ القفل يمنع سباق القراءة/الكتابة.
        self._lock = threading.Lock()

    def check(self, key: str) -> RateLimitResult:
        """يسجّل محاولة للمفتاح ويخبر إن كانت مسموحة."""
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            cutoff = now - self._window_seconds
            while hits and hits[0] <= cutoff:
                hits.popleft()

            if len(hits) >= self._max_requests:
                retry_after = self._window_seconds - (now - hits[0])
                return RateLimitResult(allowed=False, remaining=0, retry_after=max(retry_after, 0.0))

            hits.append(now)
            return RateLimitResult(
                allowed=True,
                remaining=self._max_requests - len(hits),
                retry_after=0.0,
            )
