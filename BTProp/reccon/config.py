"""The settings every script reads: configs/reccon.yaml.

    args, cfg = config.setup(ap, "verify")

adds --config to the script's own parser, turns every key of the section into
a flag of the same name whose default is the configured value, parses the
command line, and configures the shared modules (LLM client, wiki_search,
thinking budgets). ${VAR:-default} in the file reads the environment.

The search backend of a set comes from search.default_backends (wiki unless
listed), or from SEARCH_BACKEND for every set. run_pipeline.sh asks for it with

    python -m reccon.config backend DS [--config C]     # e.g. "context_full"
    python -m reccon.config task DS [--config C]        # e.g. "grounded"
"""
import argparse, json, os, re

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(REPO, "configs", "reccon.yaml")
_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _resolve(x):
    if isinstance(x, dict):
        return {k: _resolve(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_resolve(v) for v in x]
    if isinstance(x, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), x)
    return x


def load(path=DEFAULT):
    with open(path) as f:
        return _resolve(yaml.safe_load(f))


def _flag_type(value):
    if isinstance(value, bool):
        return lambda s: s.lower() in ("1", "true", "yes", "on")
    if isinstance(value, (int, float, str)):
        return type(value)
    return json.loads          # lists and mappings are given as JSON


BACKENDS = ("wiki", "context_all", "context_own", "context_full")


def backend(cfg, ds, stage, run=None):
    """The search backend of set ds at a stage: "chains" (stage 1) or "verify"
    (stages 2-5). SEARCH_BACKEND (search.backend) wins over the set's default."""
    b = cfg["search"].get("backend") or ""
    if not b:
        d = (cfg["search"].get("default_backends") or {}).get(ds, "wiki")
        if isinstance(d, dict):
            if set(d) != {"chains", "verify"}:
                raise SystemExit(f"search.default_backends.{ds} needs exactly the keys chains and verify")
            d = d["chains" if stage == "chains" else "verify"]
        b = d
    if b not in BACKENDS:
        raise SystemExit(f"search backend {b!r} for {ds}: use one of {', '.join(BACKENDS)}")
    has = _has_contexts(ds, run)
    if b == "wiki" and has:
        hint = ("unset SEARCH_BACKEND for its default" if "default_backends" in cfg["search"]
                else "this config predates search.default_backends, so set SEARCH_BACKEND to the run's backend")
        raise SystemExit(f"{ds} gives each statement a context, so it is searched there, not on Wikipedia: "
                         f"{hint} (context_own, context_full or context_all)")
    if b != "wiki" and has is False:
        raise SystemExit(f"{ds} gives its statements no context: search backend {b} needs one, use wiki")
    return b


def backend_spec(cfg, ds, run=None):
    """One line for the run's record: the backend, or each stage's when they differ."""
    c, v = backend(cfg, ds, "chains", run), backend(cfg, ds, "verify", run)
    return c if c == v else f"chains={c} verify={v}"


def _has_contexts(ds, run=None):
    """Whether data/<ds>.json gives its statements a context (None: no such file)."""
    if run:
        path = os.path.join(run, ds, "statements.json")
        if os.path.exists(path):
            with open(path) as f:
                records = json.load(f)
            if records and all("context" in row for row in records):
                return True
    path = os.path.join(REPO, "data", f"{ds}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        recs = json.load(f)
    return any("context" in r or "context_id" in r for r in recs[:50])


def setup(ap, section, argv=None):
    """Parse the command line with the section's keys as flags; returns (args, cfg)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=DEFAULT)
    path = pre.parse_known_args(argv)[0].config
    cfg = load(path)
    ap.add_argument("--config", default=DEFAULT, help="settings file (default configs/reccon.yaml)")
    for key, value in ((cfg.get(section) or {}) if section else {}).items():
        ap.add_argument(f"--{key}", type=_flag_type(value), default=value,
                        help=f"default {json.dumps(value)} ({section}.{key})")
    args = ap.parse_args(argv)
    from reccon import format_retry, llm, think, wiki_search
    llm.configure(**cfg["llm"])
    format_retry.FORMAT_RETRIES = cfg["llm"]["format_retries"]
    think.configure(cfg["llm"]["think_escalate_tokens"], cfg["llm"]["think_off_tokens"])
    ds = getattr(args, "ds", None)
    ds = ds if isinstance(ds, str) else (ds[0] if ds and len(ds) == 1 else None)
    # a stage searches one set's corpus; the evaluation and the baselines search nothing
    searches = ds and section not in ("eval", "baselines")
    cfg["search"]["backend"] = backend(cfg, ds, section, getattr(args, "run", None)) if searches else (cfg["search"].get("backend") or "wiki")
    wiki_search.configure(**cfg["search"])
    from reccon import context_search
    if searches and context_search.active() and getattr(args, "run", None):
        context_search.attach(os.path.join(args.run, ds))
    return args, cfg


def task_of(cfg, ds):
    """factcheck or prediction, from the tasks mapping."""
    if ds not in cfg["tasks"]:
        raise SystemExit(f"{ds!r} has no task in the config's tasks mapping")
    return cfg["tasks"][ds]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="print a set's search backend or task")
    ap.add_argument("what", choices=("backend", "task"))
    ap.add_argument("ds")
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--run")
    a = ap.parse_args()
    c = load(a.config)
    print(backend_spec(c, a.ds, a.run) if a.what == "backend" else task_of(c, a.ds))
