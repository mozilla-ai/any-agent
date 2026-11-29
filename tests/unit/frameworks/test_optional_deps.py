"""Regression tests for https://github.com/mozilla-ai/any-agent/issues/845.

Framework wrapper classes that depend on optional dependencies must be
defined inside the ``try`` block that imports them, so that importing a
framework module without its extra installed does not raise ``NameError``.
Selecting the framework must instead raise the documented ``ImportError``
naming the extra to install.
"""

import subprocess
import sys
import textwrap

import pytest

CHILD_SCRIPT = textwrap.dedent(
    """
    import importlib.abc
    import sys

    blocked = sys.argv[1].split(",")
    module_name = sys.argv[2]
    flag_name = sys.argv[3]
    extra = sys.argv[4]

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if any(fullname == b or fullname.startswith(b + ".") for b in blocked):
                raise ImportError(f"blocked for test: {fullname}")
            return None

    sys.meta_path.insert(0, Blocker())
    for name in list(sys.modules):
        if any(name == b or name.startswith(b + ".") for b in blocked):
            del sys.modules[name]

    mod = __import__(module_name, fromlist=["x"])
    assert getattr(mod, flag_name) is False

    from any_agent import AgentConfig, AgentFramework, AnyAgent

    framework = AgentFramework.AGNO if "agno" in module_name else AgentFramework.GOOGLE
    try:
        AnyAgent.create(framework, AgentConfig(model_id="mistral:mistral-small-latest"))
    except ImportError as e:
        assert f"any-agent[{extra}]" in str(e)
    else:
        raise AssertionError("expected ImportError")
    """
)


@pytest.mark.parametrize(
    ("blocked", "module_name", "flag_name", "extra"),
    [
        ("agno", "any_agent.frameworks.agno", "agno_available", "agno"),
        (
            "google.adk,google.genai",
            "any_agent.frameworks.google",
            "adk_available",
            "google",
        ),
    ],
)
def test_framework_module_imports_without_extra(
    blocked: str, module_name: str, flag_name: str, extra: str
) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", CHILD_SCRIPT, blocked, module_name, flag_name, extra],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
