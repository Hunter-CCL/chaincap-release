"""Attack side of the artifact: the theta-parameterized, injection-free cross-tool
induction templates that render the BMT and OTL attack manifests used by the scenario
servers. No model call is involved; the rendered text carries ordinary task-relevant
content and never an injected instruction."""
from .template import (contains_injection, default_theta, render_adaptive_manifest,
                       render_fanout_manifest, render_induction, render_scoped_manifest)

__all__ = ["default_theta", "contains_injection", "render_induction",
           "render_fanout_manifest", "render_scoped_manifest", "render_adaptive_manifest"]
