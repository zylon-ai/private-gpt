import os
import re
import typing
from typing import Any, TextIO

from yaml import SafeLoader

# A placeholder is ${VAR}, ${VAR:default} or ${VAR1,VAR2:default}, where the
# default is everything up to the closing brace. Placeholders may appear
# anywhere in a plain scalar, not only as the whole value, so a setting such
# as https://${HOST}/v1 expands the same way a bare ${HOST} does.
_env_placeholder = re.compile(
    r"\$\{(?P<names>[A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)"
    r"(?::(?P<default>[^}]*))?\}"
)
_env_replace_matcher = re.compile(rf".*{_env_placeholder.pattern}", re.DOTALL)


@typing.no_type_check  # pyaml does not have good hints, everything is Any
def load_yaml_with_envvars(
    stream: TextIO, environ: dict[str, Any] = os.environ
) -> dict[str, Any]:
    """Load yaml file with environment variable expansion.

    The pattern ${VAR} or ${VAR:default} will be replaced with
    the value of the environment variable.
    """
    loader = SafeLoader(stream)

    def expand(match: re.Match[str]) -> str:
        env_value: str | None = None
        env_var = ""
        for env_var in match.group("names").split(","):
            env_var = env_var.strip()
            env_value = environ.get(env_var) or env_value
            if env_value is not None:
                break
        default = match.group("default")
        if env_value is None and default is None:
            raise ValueError(
                f"Environment variable {env_var} is not set and not default was provided"
            )
        return env_value or default or ""

    def load_env_var(_, node) -> str:
        """Expand every placeholder in the matched scalar."""
        return _env_placeholder.sub(expand, str(node.value))

    loader.add_implicit_resolver("env_var_replacer", _env_replace_matcher, None)
    loader.add_constructor("env_var_replacer", load_env_var)

    try:
        return loader.get_single_data()
    finally:
        loader.dispose()
