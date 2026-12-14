from pathlib import Path
import pkgutil

__path__ = pkgutil.extend_path(__path__, __name__)
try:
    import vllm
except ModuleNotFoundError:
    vllm = None  # type: ignore[assignment]

if vllm is not None and getattr(vllm, "__file__", None) is not None:
    _vllm_tests = Path(vllm.__file__).resolve().parents[1] / "tests"
    if _vllm_tests.is_dir() and str(_vllm_tests) not in __path__:
        __path__.append(str(_vllm_tests))
