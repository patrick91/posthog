"""Evaluates PostHog feature flags from the gateway process.

Only one flag is evaluated today: the premium-model plan gate (see
``Settings.premium_model_gate_flag_key``). It's an ops kill-switch, not a
per-user rollout, so it's evaluated once against a synthetic distinct_id
rather than per-request-user.

Reuses the same posthoganalytics client configuration as
``observability.error_tracking`` (module-level ``posthoganalytics.api_key`` /
``posthoganalytics.host``) rather than standing up a second client config
path. The posthoganalytics SDK's ``feature_enabled`` call is synchronous
(it may do a blocking HTTP round-trip on local-eval cache miss), so it's run
in a worker thread via ``asyncio.to_thread`` to avoid blocking the event loop
— mirroring the pattern already used for other sync calls in this codebase
(e.g. ``bedrock.py``, ``api/anthropic.py``).
"""

from __future__ import annotations

import asyncio
import time
from typing import Final

import posthoganalytics
import structlog

from llm_gateway.config import get_settings
from llm_gateway.observability.error_tracking import _ensure_initialized

logger = structlog.get_logger(__name__)

# In-process cache window. Long enough that a hot completion path isn't paying
# for a flag evaluation (and its blocking-thread hop) on every request; short
# enough that flipping the flag in PostHog takes effect gateway-wide within
# half a minute, with no deploy.
_CACHE_TTL_SECONDS: Final[float] = 30.0

# Synthetic distinct_id for this ops kill-switch flag. Every gateway process
# evaluates the flag against this single id, so it is NOT a per-user rollout:
# a percentage-rollout release condition on this flag buckets once on
# "llm-gateway" and is therefore effectively all-or-nothing (0% or 100%), not
# a graduated rollout. Use a boolean/"released to everyone" release condition
# for this flag, not a percentage.
_FLAG_DISTINCT_ID: Final[str] = "llm-gateway"

_cached_value: bool | None = None
_cached_at: float = 0.0


def _reset_cache_for_testing() -> None:
    """Test-only hook to clear the in-process cache between test cases."""
    global _cached_value, _cached_at
    _cached_value = None
    _cached_at = 0.0


def _evaluate_flag_sync(flag_key: str) -> bool:
    return bool(
        posthoganalytics.feature_enabled(
            flag_key,
            distinct_id=_FLAG_DISTINCT_ID,
            send_feature_flag_events=False,
        )
    )


async def is_premium_model_gate_enabled() -> bool:
    """Whether the premium-model plan gate is currently active.

    Falls back to ``settings.premium_model_gate_default`` (and logs at
    debug/info, not warning, to avoid log spam) when the posthoganalytics
    client isn't configured or flag evaluation raises. The fallback result is
    cached the same as a successful evaluation, so a failing flag lookup is
    logged at most once per cache window rather than on every request.
    """
    settings = get_settings()

    global _cached_value, _cached_at
    now = time.monotonic()
    if _cached_value is not None and (now - _cached_at) < _CACHE_TTL_SECONDS:
        return _cached_value

    if not _ensure_initialized():
        logger.debug(
            "premium_model_gate_flag_client_unconfigured",
            default=settings.premium_model_gate_default,
        )
        value = settings.premium_model_gate_default
    else:
        try:
            value = await asyncio.to_thread(_evaluate_flag_sync, settings.premium_model_gate_flag_key)
        except Exception as exc:
            logger.info(
                "premium_model_gate_flag_evaluation_failed",
                error=str(exc),
                default=settings.premium_model_gate_default,
            )
            value = settings.premium_model_gate_default

    _cached_value = value
    _cached_at = now
    return value
