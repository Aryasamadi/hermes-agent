"""Model-context warm-up inside the gateway boot warm-up (#105986).

The startup warm-up primed the import graph and tool schemas, but the default
route's context-window metadata was only resolved on the first inbound turn —
a blocking catalog HTTP probe (codex OAuth, OpenRouter metadata) inside AIAgent
construction, between the submit ACK and the inference request. The warm-up now
resolves the default route's model context up front with the same route /
credential rules as the turn itself, so the probe's caches are primed before
the inbound gate opens.
"""

import gateway.run as gateway_run


def _quiet_tool_side(monkeypatch, tool_count):
    from tools import schemas as tool_schemas

    monkeypatch.setattr(tool_schemas, "get_tool_definitions", lambda quiet_mode=False, **_kw: ["t"] * tool_count)
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"agent": {"environment_probe": False}})


def test_model_context_warmup_primes_default_route(monkeypatch):
    """Warm-up resolves the default gateway route's model context exactly once."""
    resolved: list = []

    def fake_resolve(model=None, route=None):
        resolved.append((model, route))
        return gateway_run._GatewayModelContext(
            model="m", provider="p", base_url="", context_length=128000, context_source="detected")

    monkeypatch.setattr(gateway_run, "_resolve_gateway_model_context", fake_resolve)
    _quiet_tool_side(monkeypatch, 3)

    assert gateway_run._warm_turn_machinery_sync() == 3
    assert resolved == [(None, None)]


def test_model_context_warmup_failure_is_non_fatal(monkeypatch):
    """A resolver failure degrades to lazy init — warm-up still returns the tool count."""

    def boom(model=None, route=None):
        raise RuntimeError("catalog unreachable")

    monkeypatch.setattr(gateway_run, "_resolve_gateway_model_context", boom)
    _quiet_tool_side(monkeypatch, 7)

    assert gateway_run._warm_turn_machinery_sync() == 7

def test_blank_profile_can_warm_gateway_without_a_default_model(monkeypatch):
    """A clean profile has no model route; that must not turn Gateway startup into setup gating."""
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {"model": "", "providers": {}})
    monkeypatch.setattr("hermes_cli.anon_auth.trial_model", lambda: "")
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {})
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *args, **kwargs: 262144,
    )
    _quiet_tool_side(monkeypatch, 5)

    assert gateway_run._resolve_gateway_model() == ""
    context = gateway_run._resolve_gateway_model_context()
    assert context.model == ""
    assert context.provider == ""
    assert gateway_run._warm_turn_machinery_sync() == 5
