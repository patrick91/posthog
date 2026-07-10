from unittest.mock import MagicMock, patch

import pytest

import llm_gateway.services.feature_flags as feature_flags_module


@pytest.fixture(autouse=True)
def _reset_cache():
    feature_flags_module._reset_cache_for_testing()
    yield
    feature_flags_module._reset_cache_for_testing()


def _make_settings(
    *,
    flag_key: str = "posthog-code-premium-models-plan-gate",
    default: bool = False,
) -> MagicMock:
    settings = MagicMock()
    settings.premium_model_gate_flag_key = flag_key
    settings.premium_model_gate_default = default
    return settings


class TestIsPremiumModelGateEnabled:
    @pytest.mark.asyncio
    async def test_returns_true_when_flag_enabled(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings()),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled", return_value=True) as mock_enabled,
        ):
            assert await feature_flags_module.is_premium_model_gate_enabled() is True
            mock_enabled.assert_called_once()
            call_kwargs = mock_enabled.call_args
            assert call_kwargs.args[0] == "posthog-code-premium-models-plan-gate"
            assert call_kwargs.kwargs["distinct_id"] == "llm-gateway"

    @pytest.mark.asyncio
    async def test_returns_false_when_flag_disabled(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings()),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled", return_value=False),
        ):
            assert await feature_flags_module.is_premium_model_gate_enabled() is False

    @pytest.mark.asyncio
    async def test_falls_back_to_default_when_client_unconfigured(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings(default=False)),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=False),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled") as mock_enabled,
        ):
            assert await feature_flags_module.is_premium_model_gate_enabled() is False
            mock_enabled.assert_not_called()

    @pytest.mark.asyncio
    async def test_falls_back_to_default_on_evaluation_error(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings(default=False)),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled", side_effect=RuntimeError("boom")),
        ):
            assert await feature_flags_module.is_premium_model_gate_enabled() is False

    @pytest.mark.asyncio
    async def test_uses_configured_default_on_error(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings(default=True)),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled", side_effect=RuntimeError("boom")),
        ):
            assert await feature_flags_module.is_premium_model_gate_enabled() is True

    @pytest.mark.asyncio
    async def test_caches_result_within_window(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings()),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(feature_flags_module.posthoganalytics, "feature_enabled", return_value=True) as mock_enabled,
            patch.object(feature_flags_module, "time") as mock_time,
        ):
            mock_time.monotonic.side_effect = [0.0, 5.0]
            first = await feature_flags_module.is_premium_model_gate_enabled()
            second = await feature_flags_module.is_premium_model_gate_enabled()

            assert first is True
            assert second is True
            mock_enabled.assert_called_once()

    @pytest.mark.asyncio
    async def test_re_evaluates_after_cache_window_expires(self):
        with (
            patch.object(feature_flags_module, "get_settings", return_value=_make_settings()),
            patch.object(feature_flags_module, "_ensure_initialized", return_value=True),
            patch.object(
                feature_flags_module.posthoganalytics, "feature_enabled", side_effect=[True, False]
            ) as mock_enabled,
            patch.object(feature_flags_module, "time") as mock_time,
        ):
            mock_time.monotonic.side_effect = [0.0, 100.0]
            first = await feature_flags_module.is_premium_model_gate_enabled()
            second = await feature_flags_module.is_premium_model_gate_enabled()

            assert first is True
            assert second is False
            assert mock_enabled.call_count == 2
