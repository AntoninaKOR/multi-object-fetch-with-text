"""Golden data: flatten probe output, store it, load it, compare against it."""
import fnmatch
import pathlib
from dataclasses import dataclass, field

import numpy as np

GOLDEN_DIR = pathlib.Path(__file__).resolve().parent.parent / "golden"
SEP = "/"


def flatten(obj, prefix=""):
    """Turn nested dicts into {"a/b/c": ndarray}. Leaves become numpy arrays."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str) or SEP in key:
                raise ValueError(f"bad key {key!r} under {prefix!r}")
            out.update(flatten(value, f"{prefix}{key}{SEP}"))
        return out
    key = prefix[:-1]
    if obj is None:
        return {key: np.array("<None>")}
    arr = np.asarray(obj)
    if arr.dtype == object:
        raise TypeError(f"{key}: probe returned a ragged or object value: {obj!r}")
    return {key: arr}


def pinned_name(physics, name):
    """Golden name of the port's own output for probe ``name`` in physics mode
    ``physics`` (pinned for regression tests)."""
    return f"port_{physics}/{name}"


def path_for(name):
    return GOLDEN_DIR / f"{name}.npz"


def save(name, data):
    path = path_for(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = flatten(data)
    np.savez_compressed(path, **flat)
    return flat


def exists(name):
    return path_for(name).exists()


def load(name):
    with np.load(path_for(name), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@dataclass(frozen=True)
class Tol:
    """Comparison tolerance. ``exact`` means bit-for-bit equality."""
    atol: float = 0.0
    rtol: float = 0.0
    exact: bool = False

    def describe(self):
        return "exact" if self.exact else f"atol={self.atol:g} rtol={self.rtol:g}"


EXACT = Tol(exact=True)


@dataclass
class Policy:
    """Default tolerance for a probe plus per-key overrides (glob patterns)."""
    default: Tol
    overrides: tuple = field(default_factory=tuple)  # ((pattern, Tol), ...)

    def for_key(self, key):
        for pattern, tol in self.overrides:
            if fnmatch.fnmatchcase(key, pattern):
                return tol
        return self.default


@dataclass
class KeyResult:
    key: str
    tol: Tol
    ok: bool
    max_abs: float = 0.0
    max_rel: float = 0.0
    message: str = ""


def compare_key(key, actual, golden, tol):
    if actual.shape != golden.shape:
        return KeyResult(key, tol, False, np.inf, np.inf,
                         f"shape {actual.shape} != golden {golden.shape}")
    numeric = np.issubdtype(golden.dtype, np.number) or golden.dtype == np.bool_
    if not numeric or not (np.issubdtype(actual.dtype, np.number) or actual.dtype == np.bool_):
        ok = actual.dtype.kind == golden.dtype.kind and np.array_equal(actual, golden)
        msg = "" if ok else f"value {_short(actual)} != golden {_short(golden)}"
        return KeyResult(key, tol, ok, 0.0 if ok else np.inf, 0.0 if ok else np.inf, msg)
    a = actual.astype(np.float64)
    g = golden.astype(np.float64)
    nan_mismatch = np.isnan(a) != np.isnan(g)
    if nan_mismatch.any():
        return KeyResult(key, tol, False, np.inf, np.inf, "NaN pattern differs")
    finite = ~np.isnan(g)
    diff = np.abs(np.where(finite, a - g, 0.0))
    diff = np.where(np.isinf(g) & (a == g), 0.0, diff)
    max_abs = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(g), 1e-12)
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    if tol.exact:
        ok = np.array_equal(a[finite], g[finite])
    else:
        ok = bool(np.all(diff <= tol.atol + tol.rtol * np.abs(np.where(finite, g, 0.0))))
    msg = ""
    if not ok:
        idx = np.unravel_index(int(np.argmax(diff)), diff.shape) if diff.size else ()
        msg = (f"max |diff|={max_abs:.3e} at {idx}: actual={a[idx] if diff.size else a} "
               f"golden={g[idx] if diff.size else g}")
    return KeyResult(key, tol, ok, max_abs, max_rel, msg)


def compare(actual_flat, golden_flat, policy):
    results = []
    missing = sorted(set(golden_flat) - set(actual_flat))
    extra = sorted(set(actual_flat) - set(golden_flat))
    for key in missing:
        results.append(KeyResult(key, policy.for_key(key), False, np.inf, np.inf, "missing in actual"))
    for key in extra:
        results.append(KeyResult(key, policy.for_key(key), False, np.inf, np.inf, "not in golden"))
    for key in sorted(set(actual_flat) & set(golden_flat)):
        results.append(compare_key(key, np.asarray(actual_flat[key]), golden_flat[key], policy.for_key(key)))
    return results


def _matching(flat, patterns, keep):
    return {key: value for key, value in flat.items()
            if any(fnmatch.fnmatchcase(key, p) for p in patterns) == keep}


def compare_without(*patterns):
    """A probe comparison that leaves out, on the port, the keys matching ``patterns``: what the port
    changes on purpose, and checks in its own tests. The reference still compares every key."""
    def compare_rest(actual_flat, golden_flat, policy):
        from mof_testlib import backend
        if not backend.IS_REFERENCE:
            actual_flat, golden_flat = (_matching(flat, patterns, False) for flat in (actual_flat, golden_flat))
        return compare(actual_flat, golden_flat, policy)
    return compare_rest


def compare_only(*patterns):
    """The other half of ``compare_without``: only the keys matching ``patterns`` (for ``compare_pinned``)."""
    def compare_part(actual_flat, golden_flat, policy):
        return compare(*(_matching(flat, patterns, True) for flat in (actual_flat, golden_flat)), policy)
    return compare_part


def compare_grown(prefixes=(), **tables):
    """A probe comparison for lists the port added to: everything 2.1 has must be there unchanged. The reference
    still compares every key as it is.

    ``prefixes``: arrays that grew at the end. ``tables``: index key -> its columns (keys of the same length); the
    index's values are unique, and only the rows with 2.1's index values are compared."""
    def compare_old_part(actual_flat, golden_flat, policy):
        from mof_testlib import backend
        if not backend.IS_REFERENCE:
            actual_flat = dict(actual_flat)
            for key in prefixes:
                actual_flat[key] = actual_flat[key][:len(golden_flat[key])]
            for index, columns in tables.items():
                row = {value: k for k, value in enumerate(actual_flat[index].tolist())}
                rows = [row[value] for value in golden_flat[index].tolist() if value in row]
                for key in (index, *columns):
                    actual_flat[key] = actual_flat[key][rows]
        return compare(actual_flat, golden_flat, policy)
    return compare_old_part


def failure_report(name, results, limit=25):
    bad = [r for r in results if not r.ok]
    lines = [f"{name}: {len(bad)} of {len(results)} keys differ from the golden"]
    for r in bad[:limit]:
        lines.append(f"  {r.key} [{r.tol.describe()}]: {r.message}")
    if len(bad) > limit:
        lines.append(f"  ... and {len(bad) - limit} more")
    return "\n".join(lines)


def _short(arr, n=120):
    text = np.array2string(np.asarray(arr), threshold=8)
    return text if len(text) <= n else text[:n] + "..."
